import os
import time
import sqlite3
import uuid
import re
from datetime import datetime
from pathlib import Path
import chromadb
from chromadb.config import Settings
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np

# ============================================================
# USER MANAGEMENT FUNCTIONS (Phase 1)
# ============================================================

USER_DB_PATH = "users.db"

def init_user_db():
    conn = sqlite3.connect(USER_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            name TEXT,
            email TEXT UNIQUE,
            preferred_model TEXT DEFAULT 'phi-3',
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()
    print("✅ User database initialized")

def register_user(name=None, email=None, preferred_model="phi-3"):
    """
    -> if user is already registered then it will be checked through get_user_by_email function not this function, exception will not be raised here at any instance
    """
    user_id = str(uuid.uuid4().hex[:8])  # short 8-char id
    created_at = datetime.now().isoformat()

    conn = sqlite3.connect(USER_DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO users (user_id, name, email, preferred_model, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (user_id, name, email, preferred_model, created_at))
        conn.commit()
        print(f"✅ Registered new user: {user_id}")
    except sqlite3.IntegrityError as e:
        conn.close()
        raise Exception(f"User with email {email} already exists")
    finally:
        conn.close()

    return {
        'success': True,
        'user_id': user_id,
        'name': name,
        'email': email,
        'preferred_model': preferred_model,
        'created_at': created_at
    }

def get_user_by_email(email):
    """
    -> "if not email" should not be here, logically incorrect
    """
    if not email:
        return None
    
    conn = sqlite3.connect(USER_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT user_id, name, email, preferred_model, created_at FROM users WHERE email = ?", (email,))
    row = cursor.fetchone()
    conn.close()

    if row:
        return {
            'user_id': row[0],
            'name': row[1],
            'email': row[2],
            'preferred_model': row[3],
            'created_at': row[4]
        }
    return None

# ============================================================
# GLOBAL CONFIGURATION
# ============================================================

embedding_model = None
llm_models = {}

AVAILABLE_MODELS = {
    "phi-3": {
        "name": "microsoft/Phi-3-mini-4k-instruct",
        "speed": "fast",
        "quality": "high",
        "ram": "4-6GB"
    },
    "tinyllama": {
        "name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "speed": "very_fast",
        "quality": "medium",
        "ram": "2-3GB"
    },
    "qwen": {
        "name": "Qwen/Qwen2.5-3B-Instruct",
        "speed": "fast",
        "quality": "high",
        "ram": "6-8GB"
    }
}

MAX_QUERY_LENGTH = 1000
MAX_DISTANCE_THRESHOLD = 1.5

# ============================================================
# EMBEDDING / LLM model loading
# ============================================================

def load_embedding_model():
    global embedding_model
    if embedding_model is None:
        print("📦 Loading embedding model (all-MiniLM-L6-v2)...")
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Embedding model loaded successfully!")
    return embedding_model

def load_llm_model(model_name="phi-3"):
    global llm_models
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Invalid model. Choose from: {list(AVAILABLE_MODELS.keys())}")
    
    if model_name not in llm_models:
        print(f"📦 Loading LLM model: {model_name}...")
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        
        model_id = AVAILABLE_MODELS[model_name]["name"]
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        
        # Set pad_token if not set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load model without device_map (doesn't require accelerate)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
        model = model.to("cpu")  # Manually move to CPU
        llm_models[model_name] = {"model": model, "tokenizer": tokenizer}
        print(f"✅ {model_name} model loaded successfully!")
    
    return llm_models[model_name]["model"], llm_models[model_name]["tokenizer"]

# ============================================================
# PDF READING FUNCTIONS
# ============================================================

def read_pdf_files(user_id, docs_path=None):
    """
    Read PDFs from user_data/<user_id>/rag_docs by default.
    Returns list of dicts: {'filename','text','pages':[{'page_number','text'}],'total_pages'}
    """
    if not docs_path:
        docs_path = os.path.join(os.getcwd(), "user_data", user_id, "rag_docs")

    if not os.path.exists(docs_path):
        print(f"⚠️ Directory {docs_path} does not exist for user {user_id}")
        return []

    pdf_files = [f for f in os.listdir(docs_path) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print(f"⚠️ No PDF files found in {docs_path} for user {user_id}")
        return []

    extracted_data = []
    for pdf_filename in pdf_files:
        pdf_path = os.path.join(docs_path, pdf_filename)
        try:
            reader = PdfReader(pdf_path)
            pages_data = []
            full_text = ""

            for page_num, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                pages_data.append({'page_number': page_num, 'text': page_text})
                full_text += page_text + "\n"

            file_data = {
                'filename': pdf_filename,
                'text': full_text.strip(),
                'pages': pages_data,
                'total_pages': len(reader.pages)
            }
            extracted_data.append(file_data)
            print(f"✅ Successfully processed: {pdf_filename} ({len(reader.pages)} pages)")

        except Exception as e:
            print(f"❌ Error processing {pdf_filename}: {e}")
            continue

    return extracted_data

# ============================================================
# CHUNKING FUNCTIONS
# ============================================================

def create_chunks(pdf_data, chunk_size=500, overlap=50):
    """
    Splits PDF text into overlapping chunks. Expects pdf_data items to have 'text' & 'filename'.
    """
    all_chunks = []
    for doc in pdf_data:
        text = doc.get("text", "")
        filename = doc.get("filename", "unknown.pdf")

        if not text or not text.strip():
            print(f"⚠️ Skipping empty document: {filename}")
            continue

        text = " ".join(text.split())

        start = 0
        chunk_index = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end]
            
            all_chunks.append({
                "text": chunk_text,
                "metadata": {
                    "filename": filename,
                    "page_number": 0,  # Using 0 as default since we're chunking the full text
                    "chunk_index": chunk_index,
                    "total_chunks_in_page": None
                }
            })
            
            start += chunk_size - overlap
            chunk_index += 1

    print(f"✅ Created {len(all_chunks)} chunks from {len(pdf_data)} documents")
    return all_chunks

# ============================================================
# EMBEDDING FUNCTIONS
# ============================================================

def generate_embeddings(chunks):
    """
    chunks: list of {'text','metadata'}
    returns: list with {'text','embedding','metadata'}
    """
    if not chunks:
        print("⚠️ No chunks provided for embedding generation")
        return []

    model = load_embedding_model()
    texts = [c['text'] for c in chunks]

    try:
        embeddings = model.encode(texts, batch_size=32, show_progress_bar=True, convert_to_numpy=True)
    except Exception as e:
        print(f"❌ Error generating embeddings: {e}")
        return []

    chunks_with_embeddings = []
    for i, chunk in enumerate(chunks):
        chunks_with_embeddings.append({
            'text': chunk['text'],
            'embedding': embeddings[i].tolist(),
            'metadata': chunk.get('metadata', {})
        })

    print(f"✅ Successfully created {len(chunks_with_embeddings)} chunks with embeddings")
    return chunks_with_embeddings

# ============================================================
# CHROMADB STORAGE FUNCTIONS
# ============================================================

def store_in_chromadb(embeddings_data, user_id, chroma_path=None):
    """
    Stores embeddings and metadata in a user-specific ChromaDB location.
    """
    if not embeddings_data:
        print("⚠️ No embeddings data provided")
        return {'success': False, 'stored_count': 0, 'collection_name': None, 'error': 'No embeddings'}

    if not chroma_path:
        chroma_path = os.path.join(os.getcwd(), "user_data", user_id, "chromadb")

    try:
        print(f"💾 Initializing ChromaDB at: {chroma_path} for user {user_id}")
        
        # Create ChromaDB client
        client = chromadb.PersistentClient(path=chroma_path)

        collection_name = f"{user_id}_documents"

        # Delete existing collection if it exists (to avoid duplicates)
        try:
            client.delete_collection(name=collection_name)
            print(f"🗑️ Deleted existing collection: {collection_name}")
        except:
            pass

        # Create new collection
        collection = client.create_collection(name=collection_name)

        ids = []
        docs = []
        metadatas = []
        embeddings = []

        for i, item in enumerate(embeddings_data):
            meta = item.get('metadata', {})
            safe_meta = {}

            # Replace None with safe defaults and ensure all values are serializable
            for k, v in meta.items():
                if v is None:
                    safe_meta[k] = ""
                elif isinstance(v, (bool, int, float, str)):
                    safe_meta[k] = v
                else:
                    safe_meta[k] = str(v)

            # Build chunk_id safely
            filename = safe_meta.get("filename", "doc")
            page = safe_meta.get("page_number", 0)
            chunk_idx = safe_meta.get("chunk_index", i)

            chunk_id = f"{filename}_p{page}_c{chunk_idx}_{i}"  # Added index to ensure uniqueness

            ids.append(chunk_id)
            docs.append(item.get('text', item.get('content', '')))
            metadatas.append(safe_meta)
            embeddings.append(item.get('embedding'))

        # Add to collection in batches
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i:i+batch_size]
            batch_docs = docs[i:i+batch_size]
            batch_metas = metadatas[i:i+batch_size]
            batch_embeds = embeddings[i:i+batch_size]
            
            collection.add(
                ids=batch_ids,
                documents=batch_docs,
                metadatas=batch_metas,
                embeddings=batch_embeds
            )

        print(f"✅ Successfully stored {len(ids)} embeddings in ChromaDB (collection: {collection_name})")
        return {'success': True, 'stored_count': len(ids), 'collection_name': collection_name}

    except Exception as e:
        print(f"❌ Error storing in ChromaDB for user {user_id}: {e}")
        import traceback
        traceback.print_exc()
        return {'success': False, 'stored_count': 0, 'collection_name': None, 'error': str(e)}

# ============================================================
# RAG PIPELINE ORCHESTRATOR
# ============================================================

def process_rag_pipeline(user_id):
    result = {
        'success': False,
        'message': '',
        'details': {},
        'error': None
    }

    try:
        print("\n" + "=" * 60)
        print(f"Starting RAG Pipeline for user: {user_id}")
        print("=" * 60)

        base_path = os.path.join("user_data", user_id)
        docs_path = os.path.join(base_path, "rag_docs")
        chroma_path = os.path.join(base_path, "chromadb")

        os.makedirs(docs_path, exist_ok=True)
        os.makedirs(chroma_path, exist_ok=True)

        print(f"📂 Ensured folder structure exists for user {user_id}:")
        print(f"   - Documents: {docs_path}")
        print(f"   - ChromaDB : {chroma_path}")

        # Step 1: Read PDF files
        print("\n[1/4] Reading PDF files...")
        pdf_data = read_pdf_files(user_id, docs_path=docs_path)

        if not pdf_data:
            result['error'] = f'No PDF files found for user: {user_id}'
            result['message'] = 'PDF reading failed'
            return result

        result['details']['documents_processed'] = len(pdf_data)
        print(f"✅ Successfully read {len(pdf_data)} PDF document(s)")

        # Step 2: Create chunks
        print("\n[2/4] Creating text chunks...")
        chunks = create_chunks(pdf_data)

        if not chunks:
            result['error'] = 'Failed to create chunks from PDF data'
            result['message'] = 'Chunking failed'
            return result

        result['details']['chunks_created'] = len(chunks)
        print(f"✅ Successfully created {len(chunks)} chunks")

        # Step 3: Generate embeddings
        print("\n[3/4] Generating embeddings...")
        embeddings_data = generate_embeddings(chunks)

        if not embeddings_data:
            result['error'] = 'Failed to generate embeddings'
            result['message'] = 'Embedding generation failed'
            return result

        result['details']['embeddings_generated'] = len(embeddings_data)
        print(f"✅ Successfully generated {len(embeddings_data)} embeddings")

        # Step 4: Store in ChromaDB
        print("\n[4/4] Storing in ChromaDB...")
        storage_result = store_in_chromadb(embeddings_data, user_id, chroma_path=chroma_path)

        if not storage_result or not storage_result.get('success'):
            result['error'] = storage_result.get('error', 'Unknown error')
            result['message'] = 'ChromaDB storage failed'
            return result

        result['details']['stored_in_chromadb'] = storage_result['stored_count']
        result['details']['collection_name'] = storage_result['collection_name']
        print(f"✅ Successfully stored in ChromaDB")

        result['success'] = True
        result['message'] = 'RAG pipeline completed successfully'

        print("\n" + "=" * 60)
        print("✅ RAG PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Documents processed: {result['details']['documents_processed']}")
        print(f"Chunks created: {result['details']['chunks_created']}")
        print(f"Embeddings generated: {result['details']['embeddings_generated']}")
        print(f"Stored in ChromaDB: {result['details']['stored_in_chromadb']}")
        print(f"Collection: {result['details']['collection_name']}")
        print("=" * 60)

        return result

    except Exception as e:
        result['error'] = str(e)
        result['message'] = 'Pipeline failed with exception'
        print(f"\n❌ Pipeline failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return result

# ============================================================
# QUERY FUNCTIONS
# ============================================================

def query_documents(user_id, query, model_name="phi-3", top_k=5, temperature=0.7, max_tokens=256):
    """
    Query the RAG system to get answers based on stored documents.
    """
    start_time = time.time()
    result = {
        'success': False,
        'query': query,
        'answer': None,
        'sources': [],
        'metadata': {},
        'error': None
    }

    try:
        print("\n" + "=" * 60)
        print(f"Processing Query for user: {user_id}")
        print("=" * 60)
        print(f"Query: {query}")
        print(f"Model: {model_name}")
        print(f"Top-K: {top_k}")

        # Validate input
        if not query or not query.strip():
            result['error'] = 'Query cannot be empty.'
            return result
        
        if len(query) > MAX_QUERY_LENGTH:
            result['error'] = f'Query too long. Maximum {MAX_QUERY_LENGTH} characters allowed.'
            return result
        
        if model_name not in AVAILABLE_MODELS:
            result['error'] = f'Invalid model. Choose from: {list(AVAILABLE_MODELS.keys())}'
            return result

        # Locate user's ChromaDB
        chroma_path = os.path.join(os.getcwd(), "user_data", user_id, "chromadb")
        collection_name = f"{user_id}_documents"
        print(f"📂 Using ChromaDB path: {chroma_path}")
        print(f"📚 Collection name: {collection_name}")

        # Load Chroma collection
        try:
            client = chromadb.PersistentClient(path=chroma_path)
            collection = client.get_collection(name=collection_name)
            print(f"✅ Loaded collection: {collection_name}")
        except Exception as e:
            msg = f"No documents found for user {user_id}. Please run /rag first."
            print(f"⚠️ {msg} | Error: {e}")
            result['error'] = msg
            return result

        # Create query embedding
        print("\n[2/6] Generating query embedding...")
        embedding_model = load_embedding_model()
        query_embedding = embedding_model.encode(query).tolist()
        print(f"✅ Query embedded successfully")

        # Search Chroma for top matches
        print(f"\n[3/6] Searching for top {top_k} relevant chunks...")
        search_results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        # Handle empty or invalid results
        if not search_results or not search_results.get("documents") or not search_results["documents"][0]:
            msg = f"No relevant chunks found for user {user_id}."
            print(f"⚠️ {msg}")
            result['error'] = msg
            return result

        documents = search_results["documents"][0]
        metadatas = search_results["metadatas"][0]
        distances = search_results["distances"][0]

        if not documents:
            result['error'] = 'No relevant documents found.'
            return result

        print(f"✅ Found {len(documents)} chunks")

        # Filter relevant results
        relevant_docs = []
        relevant_metas = []
        relevant_distances = []

        for doc, meta, dist in zip(documents, metadatas, distances):
            if dist <= MAX_DISTANCE_THRESHOLD:
                relevant_docs.append(doc)
                relevant_metas.append(meta)
                relevant_distances.append(dist)

        if not relevant_docs:
            result['error'] = 'No sufficiently relevant chunks found below threshold.'
            return result

        print(f"✅ {len(relevant_docs)} chunks passed relevance filter")

        # Build context for LLM
        print("\n[4/6] Building context...")
        context_parts = []
        sources = []

        for i, (doc, meta, dist) in enumerate(zip(relevant_docs, relevant_metas, relevant_distances)):
            similarity_score = round(1 - (dist / 2), 2)
            context_parts.append(
                f"[Source {i+1}: {meta.get('filename', 'Unknown')}, Page {meta.get('page_number', '?')}]\n{doc}"
            )
            sources.append({
                "filename": meta.get("filename", "Unknown"),
                "page_number": meta.get("page_number", "?"),
                "chunk_index": meta.get("chunk_index", i),
                "similarity": similarity_score,
                "text_preview": (doc[:150] + "...") if len(doc) > 150 else doc
            })

        context = "\n\n".join(context_parts)
        print(f"✅ Context built with {len(relevant_docs)} chunks")

        # Create LLM prompt
        print("\n[5/6] Generating answer with LLM...")
        prompt = f"""You are a helpful assistant that answers questions based ONLY on the provided context.

Rules:
1. Use only the context below.
2. If the answer is not in the context, say: "I don't have enough information to answer this question based on the provided documents."
3. Be concise and cite sources when possible.

Context:
{context}

Question: {query}

Answer:"""

        # Load model and generate
        model, tokenizer = load_llm_model(model_name)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024, padding=True)  # Reduced from 2048

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=True if temperature > 0 else False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract answer after "Answer:"
        if "Answer:" in full_response:
            answer = full_response.split("Answer:")[-1].strip()
        else:
            answer = full_response.strip()

        print(f"✅ LLM response generated")

        # Collect metadata
        end_time = time.time()
        response_time = round(end_time - start_time, 2)

        result.update({
            "success": True,
            "answer": answer,
            "sources": sources,
            "metadata": {
                "model_used": model_name,
                "model_info": AVAILABLE_MODELS[model_name],
                "chunks_retrieved": len(documents),
                "chunks_used": len(relevant_docs),
                "response_time_seconds": response_time,
                "top_similarity": sources[0]['similarity'] if sources else 0
            }
        })

        print("\n" + "=" * 60)
        print("✅ QUERY COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Response time: {response_time}s")
        print(f"Answer preview: {answer[:100]}...")
        print("=" * 60)

        return result

    except Exception as e:
        print(f"\n❌ Query failed: {str(e)}")
        import traceback
        traceback.print_exc()
        result['error'] = str(e)
        return result


# ============================================================
# TESTING
# ============================================================
if __name__ == "__main__":
    init_user_db()
    print("✅ RAG Pipeline module loaded successfully")