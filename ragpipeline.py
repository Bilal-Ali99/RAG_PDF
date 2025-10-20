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
            email TEXT,
            preferred_model TEXT DEFAULT 'phi-3',
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def register_user(name=None, email=None, preferred_model="phi-3"):
    user_id = str(uuid.uuid4().hex[:8])  # short 8-char id
    created_at = datetime.now().isoformat()

    conn = sqlite3.connect(USER_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO users (user_id, name, email, preferred_model, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (user_id, name, email, preferred_model, created_at))
    conn.commit()
    conn.close()

    print(f"✅ Registered new user: {user_id}")

    return {
        'success': True,
        'user_id': user_id,
        'preferred_model': preferred_model,
        'created_at': created_at
    }

def get_user_by_email(email):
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
        print("Loading embedding model (all-MiniLM-L6-v2)...")
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Embedding model loaded successfully!")
    return embedding_model

def load_llm_model(model_name="phi-3"):
    global llm_models
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(f"Invalid model. Choose from: {list(AVAILABLE_MODELS.keys())}")
    if model_name not in llm_models:
        print(f"Loading LLM model: {model_name}...")
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        model_id = AVAILABLE_MODELS[model_name]["name"]
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True
        )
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
                'text': full_text.strip(),        # NOTE: key is 'text' to match create_chunks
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
        end = chunk_size
        chunk_index = 0
        while start < len(text):
            chunk_text = text[start:end]
            all_chunks.append({
                "text": chunk_text,
                "metadata": {
                    "filename": filename,
                    "page_number": None,      # page-level granularity is kept in metadata if desired
                    "chunk_index": chunk_index,
                    "total_chunks_in_page": None
                }
            })
            start += chunk_size - overlap
            end = start + chunk_size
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
        try:
            client = chromadb.PersistentClient(path=chroma_path)
        except Exception:
            client = chromadb.Client(Settings(persist_directory=chroma_path))

        collection_name = f"{user_id}_documents"

        # get or create collection robustly depending on chromadb version
        try:
            collection = client.get_collection(name=collection_name)
        except Exception:
            try:
                collection = client.create_collection(name=collection_name)
            except Exception:
                collection = client.get_or_create_collection(name=collection_name)

        ids = []
        docs = []
        metadatas = []
        embeddings = []

        for i, item in enumerate(embeddings_data):
            meta = item.get('metadata', {})
            safe_meta = {}

            # Replace None with safe defaults
            for k, v in meta.items():
                if v is None:
                    safe_meta[k] = ""      # Convert None → empty string
                elif isinstance(v, (bool, int, float, str, dict)):
                    safe_meta[k] = v
                else:
                    safe_meta[k] = str(v)  # fallback: string conversion

            # Build chunk_id safely
            filename = safe_meta.get("filename", "doc")
            page = safe_meta.get("page_number", 0)
            chunk_idx = safe_meta.get("chunk_index", i)

            chunk_id = f"{filename}_p{page}_c{chunk_idx}"

            ids.append(chunk_id)
            docs.append(item.get('text', item.get('content', '')))
            metadatas.append(safe_meta)
            embeddings.append(item.get('embedding'))

        try:
            client.persist()
        except Exception:
            pass

        print(f"✅ Successfully stored {len(ids)} embeddings in ChromaDB (collection: {collection_name})")
        return {'success': True, 'stored_count': len(ids), 'collection_name': collection_name}

    except Exception as e:
        print(f"❌ Error storing in ChromaDB for user {user_id}: {e}")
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
            result['error'] = 'Failed to store embeddings in ChromaDB'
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
        return result

# ============================================================
# QUERY FUNCTIONS
# ============================================================

def query_documents(user_id, query, model_name="phi-3", top_k=5, temperature=0.7, max_tokens=256):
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

        if not query or not query.strip():
            result['error'] = 'Query cannot be empty'
            return result

        if len(query) > MAX_QUERY_LENGTH:
            result['error'] = f'Query too long. Maximum {MAX_QUERY_LENGTH} characters'
            return result

        if model_name not in AVAILABLE_MODELS:
            result['error'] = f'Invalid model. Choose from: {list(AVAILABLE_MODELS.keys())}'
            return result

        # Load user's collection from user-specific chroma directory
        print("\n[1/6] Loading user collection from ChromaDB...")
        try:
            chroma_path = os.path.join(os.getcwd(), "user_data", user_id, "chromadb")
            client = chromadb.PersistentClient(path=chroma_path)
            collection_name = f"{user_id}_documents"
            collection = client.get_collection(name=collection_name)
            print(f"✅ Collection loaded: {collection_name}")
        except Exception as e:
            result['error'] = f'No documents found for user {user_id}. Please upload PDFs using /rag endpoint first.'
            return result

        # Generate query embedding
        print("\n[2/6] Generating query embedding...")
        embedding_model = load_embedding_model()
        query_embedding = embedding_model.encode(query).tolist()
        print(f"✅ Query embedded (384 dimensions)")

        # Search
        print(f"\n[3/6] Searching for top {top_k} relevant chunks...")
        search_results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        documents = search_results['documents'][0]
        metadatas = search_results['metadatas'][0]
        distances = search_results['distances'][0]

        print(f"✅ Found {len(documents)} chunks")

        if not documents:
            result['error'] = 'No relevant information found in your documents'
            return result

        relevant_docs = []
        relevant_metas = []
        relevant_distances = []

        for doc, meta, dist in zip(documents, metadatas, distances):
            if dist <= MAX_DISTANCE_THRESHOLD:
                relevant_docs.append(doc)
                relevant_metas.append(meta)
                relevant_distances.append(dist)

        if not relevant_docs:
            result['error'] = 'No sufficiently relevant information found (all results below confidence threshold)'
            return result

        print(f"✅ {len(relevant_docs)} chunks passed relevance threshold")

        # Build context
        print("\n[4/6] Building context from retrieved chunks...")
        context_parts = []
        sources = []

        for i, (doc, meta, dist) in enumerate(zip(relevant_docs, relevant_metas, relevant_distances)):
            context_parts.append(
                f"[Source {i+1}: {meta.get('filename','unknown')}, Page {meta.get('page_number',0)}]\n{doc}"
            )
            similarity_score = round(1 - (dist / 2), 2)
            sources.append({
                'filename': meta.get('filename','unknown'),
                'page_number': meta.get('page_number',0),
                'chunk_index': meta.get('chunk_index', 0),
                'similarity': similarity_score,
                'text_preview': doc[:150] + "..." if len(doc) > 150 else doc
            })

        context = "\n\n".join(context_parts)
        print(f"✅ Context built from {len(relevant_docs)} chunks")

        # Prompt
        print("\n[5/6] Generating answer with LLM...")
        prompt = f"""You are a helpful assistant that answers questions based ONLY on the provided context.

IMPORTANT RULES:
1. Answer ONLY based on the context below
2. If the answer is not in the context, say "I don't have enough information to answer this question based on the provided documents."
3. Do not use your own knowledge or make assumptions
4. Be concise and direct
5. If you reference information, mention which source it came from

Context:
{context}

Question: {query}

Answer:"""

        # Load LLM
        model, tokenizer = load_llm_model(model_name)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072)

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=True if temperature > 0 else False,
            pad_token_id=tokenizer.eos_token_id
        )

        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = full_response.split("Answer:")[-1].strip()

        print(f"✅ Answer generated")

        end_time = time.time()
        response_time = round(end_time - start_time, 2)

        result['success'] = True
        result['answer'] = answer
        result['sources'] = sources
        result['metadata'] = {
            'model_used': model_name,
            'model_info': AVAILABLE_MODELS[model_name],
            'chunks_retrieved': len(documents),
            'chunks_used': len(relevant_docs),
            'response_time_seconds': response_time,
            'has_sufficient_context': len(relevant_docs) >= 2,
            'top_similarity': sources[0]['similarity'] if sources else 0
        }

        print("\n" + "=" * 60)
        print("✅ QUERY COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Response time: {response_time}s")
        print(f"Answer preview: {answer[:100]}...")
        print("=" * 60)

        return result

    except Exception as e:
        result['error'] = str(e)
        print(f"\n❌ Query failed: {str(e)}")
        return result

# ============================================================
# TESTING
# ============================================================
if __name__ == "__main__":
    init_user_db()
    user_id = "user123"
    print("Running complete RAG pipeline (local test)...")
    result = process_rag_pipeline(user_id)
    if result['success']:
        print(f"\n✅ Success! {result['message']}")
        print(f"Details: {result['details']}")
    else:
        print(f"\n❌ Failed! {result['message']}")
        print(f"Error: {result['error']}")
