import os
from pathlib import Path
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
import chromadb
from chromadb.config import Settings
import time
import sqlite3
import uuid
from datetime import datetime

# ============================================================
# USER MANAGEMENT FUNCTIONS (Phase 1)
# ============================================================


USER_DB_PATH = "users.db"

def init_user_db():
    """
    Initializes the user database if it doesn't exist.
    """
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
    """
    Registers a new user and stores it in the SQLite database.
    
    Args:
        name (str): Optional name of the user
        email (str): Optional email of the user
        preferred_model (str): Default model preference
    
    Returns:
        dict: {
            'success': True,
            'user_id': 'uuid',
            'preferred_model': 'phi-3',
            'created_at': 'timestamp'
        }
    """
    user_id = str(uuid.uuid4())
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
    """
    Fetches a user from the database by email (if exists).
    
    Args:
        email (str): Email address
    
    Returns:
        dict or None
    """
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

# Initialize the embedding model globally (loaded once, used multiple times)
embedding_model = None

# Initialize LLM models globally
llm_models = {}

# Available LLM models configuration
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

# Query configuration
MAX_QUERY_LENGTH = 1000  # Maximum characters in query
MAX_DISTANCE_THRESHOLD = 1.5  # Maximum distance for relevant results


# ============================================================
# EMBEDDING MODEL FUNCTIONS
# ============================================================

def load_embedding_model():
    """
    Loads the HuggingFace embedding model.
    Uses lazy loading - only loads when first called.
    
    Returns:
        SentenceTransformer: The loaded embedding model
    """
    global embedding_model
    
    if embedding_model is None:
        print("Loading embedding model (all-MiniLM-L6-v2)...")
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Embedding model loaded successfully!")
    
    return embedding_model


def load_llm_model(model_name="phi-3"):
    """
    Loads the specified LLM model for answering queries.
    Uses lazy loading and caching - only loads when first called.
    
    Args:
        model_name (str): Model identifier ("phi-3", "tinyllama", or "qwen")
        
    Returns:
        tuple: (model, tokenizer)
    """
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
            torch_dtype=torch.float32,  # Use float32 for CPU
            device_map="cpu",
            low_cpu_mem_usage=True
        )
        
        llm_models[model_name] = {
            "model": model,
            "tokenizer": tokenizer
        }
        
        print(f"✅ {model_name} model loaded successfully!")
    
    return llm_models[model_name]["model"], llm_models[model_name]["tokenizer"]


# ============================================================
# PDF READING FUNCTIONS
# ============================================================

def read_pdf_files(user_id, docs_path):
    """
    Reads all PDF files for a given user from their rag_docs directory.

    Args:
        user_id (str): User ID (for logging only)
        docs_path (str): Path to user's rag_docs directory

    Returns:
        list[dict]: List of { 'filename': str, 'text': str }
    """
    pdf_data = []

    print(f"📄 Searching for PDFs in: {docs_path}")

    if not os.path.exists(docs_path):
        print(f"⚠️ Directory not found for user {user_id}: {docs_path}")
        return []

    pdf_files = [f for f in os.listdir(docs_path) if f.endswith('.pdf')]

    if not pdf_files:
        print(f"⚠️ No PDF files found for user {user_id} in {docs_path}")
        return []

    for pdf_file in pdf_files:
        try:
            file_path = os.path.join(docs_path, pdf_file)
            reader = PdfReader(file_path)
            text = ""

            for page in reader.pages:
                text += page.extract_text() or ""

            pdf_data.append({
                "filename": pdf_file,
                "text": text.strip()
            })
            print(f"✅ Read {pdf_file} ({len(text)} characters)")
        except Exception as e:
            print(f"❌ Error reading {pdf_file}: {str(e)}")

    return pdf_data


# ============================================================
# CHUNKING FUNCTIONS
# ============================================================

def create_chunks(pdf_data, chunk_size=800, chunk_overlap=80):
    """
    Creates text chunks from extracted PDF data with metadata.
    
    Args:
        pdf_data (list): Output from read_pdf_files() function
        chunk_size (int): Maximum size of each chunk in characters (default: 800)
        chunk_overlap (int): Number of overlapping characters between chunks (default: 80)
        
    Returns:
        list: List of dictionaries containing chunks with metadata
              Format: [
                  {
                      'text': 'chunk text content',
                      'metadata': {
                          'filename': 'file.pdf',
                          'page_number': 1,
                          'chunk_index': 0
                      }
                  }
              ]
        None: If pdf_data is None or empty
    """
    # Validate input
    if not pdf_data:
        print("Error: No PDF data provided")
        return None
    
    # Initialize the text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    all_chunks = []
    
    # Process each PDF document
    for doc in pdf_data:
        filename = doc['filename']
        
        # Process each page separately to maintain page number metadata
        for page_data in doc['pages']:
            page_number = page_data['page_number']
            page_text = page_data['text']
            
            # Skip empty pages
            if not page_text.strip():
                continue
            
            # Split the page text into chunks
            chunks = text_splitter.split_text(page_text)
            
            # Add metadata to each chunk
            for chunk_index, chunk in enumerate(chunks):
                chunk_with_metadata = {
                    'text': chunk,
                    'metadata': {
                        'filename': filename,
                        'page_number': page_number,
                        'chunk_index': chunk_index,
                        'total_chunks_in_page': len(chunks)
                    }
                }
                all_chunks.append(chunk_with_metadata)
        
        print(f"Created chunks for: {filename}")
    
    print(f"\nTotal chunks created: {len(all_chunks)}")
    return all_chunks


# ============================================================
# EMBEDDING FUNCTIONS
# ============================================================

def generate_embeddings(chunks):
    """
    Generates embeddings for text chunks using HuggingFace model.
    
    Args:
        chunks (list): Output from create_chunks() function
                      List of dictionaries with 'text' and 'metadata' keys
        
    Returns:
        list: List of dictionaries containing chunks with embeddings
              Format: [
                  {
                      'text': 'chunk text content',
                      'embedding': [0.023, -0.145, ..., 0.089],  # 384 numbers
                      'metadata': {
                          'filename': 'file.pdf',
                          'page_number': 1,
                          'chunk_index': 0
                      }
                  }
              ]
        None: If chunks is None or empty
    """
    # Validate input
    if not chunks:
        print("Error: No chunks provided for embedding generation")
        return None
    
    print(f"\nGenerating embeddings for {len(chunks)} chunks...")
    
    # Load the embedding model
    model = load_embedding_model()
    
    # Extract just the text from chunks for batch processing
    texts = [chunk['text'] for chunk in chunks]
    
    # Generate embeddings in batch (much faster than one-by-one)
    try:
        embeddings = model.encode(
            texts,
            batch_size=32,  # Process 32 chunks at a time
            show_progress_bar=True,  # Show progress
            convert_to_numpy=True  # Return as numpy array
        )
        
        print(f"Embeddings generated successfully!")
        print(f"Embedding shape: {embeddings.shape}")  # Should be (num_chunks, 384)
        
    except Exception as e:
        print(f"Error generating embeddings: {str(e)}")
        return None
    
    # Attach embeddings to chunks
    chunks_with_embeddings = []
    
    for i, chunk in enumerate(chunks):
        chunk_with_embedding = {
            'text': chunk['text'],
            'embedding': embeddings[i].tolist(),  # Convert numpy array to list
            'metadata': chunk['metadata']
        }
        chunks_with_embeddings.append(chunk_with_embedding)
    
    print(f"Successfully created {len(chunks_with_embeddings)} chunks with embeddings")
    
    return chunks_with_embeddings


# ============================================================
# CHROMADB STORAGE FUNCTIONS
# ============================================================

def store_in_chromadb(embeddings_data, user_id, chroma_path):
    """
    Stores embedding data in a user-specific ChromaDB collection.

    Args:
        embeddings_data (list[dict]): Each dict contains {'text': str, 'embedding': list, 'metadata': dict}
        user_id (str): The user's ID
        chroma_path (str): Path to user's ChromaDB directory

    Returns:
        dict: {'success': bool, 'stored_count': int, 'collection_name': str}
    """
    try:
        print(f"💾 Initializing ChromaDB for user {user_id} at {chroma_path}")
        client = chromadb.PersistentClient(path=chroma_path)

        # Create or get user-specific collection
        collection_name = f"user_{user_id}_documents"
        collection = client.get_or_create_collection(collection_name)

        print(f"📚 Using collection: {collection_name}")

        # Prepare data
        documents = [item['text'] for item in embeddings_data]
        embeddings = [item['embedding'] for item in embeddings_data]
        metadatas = [item.get('metadata', {}) for item in embeddings_data]
        ids = [f"{user_id}_{i}" for i in range(len(embeddings_data))]

        # Insert data into Chroma
        collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )

        print(f"✅ Stored {len(embeddings_data)} embeddings in ChromaDB")

        return {
            'success': True,
            'stored_count': len(embeddings_data),
            'collection_name': collection_name
        }

    except Exception as e:
        print(f"❌ Error storing embeddings in ChromaDB: {str(e)}")
        return {
            'success': False,
            'stored_count': 0,
            'collection_name': f"user_{user_id}_documents",
            'error': str(e)
        }



# ============================================================
# RAG PIPELINE ORCHESTRATOR
# ============================================================

import os

def process_rag_pipeline(user_id):
    """
    Complete RAG pipeline orchestrator.
    Processes PDFs through all stages: Reading → Chunking → Embeddings → ChromaDB

    Automatically creates user-specific folders for isolated data management:
        user_data/user_<user_id>/rag_docs/
        user_data/user_<user_id>/chromadb/

    Args:
        user_id (str): User identifier

    Returns:
        dict: Result with status and detailed information
    """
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

        # ================================================================
        #  PHASE 2 ADDITION — USER-SPECIFIC FOLDER CREATION
        # ================================================================
        base_path = os.path.join("user_data", f"user_{user_id}")
        docs_path = os.path.join(base_path, "rag_docs")
        chroma_path = os.path.join(base_path, "chromadb")

        os.makedirs(docs_path, exist_ok=True)
        os.makedirs(chroma_path, exist_ok=True)

        print(f"📂 Ensured folder structure exists for user {user_id}:")
        print(f"   - Documents: {docs_path}")
        print(f"   - ChromaDB : {chroma_path}")
        # ================================================================

        # Step 1: Read PDF files
        print("\n[1/4] Reading PDF files...")
        # ⚠️ Ensure your read_pdf_files() uses docs_path, not a static path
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
        # ⚠️ Pass chroma_path so each user gets their own ChromaDB folder
        storage_result = store_in_chromadb(embeddings_data, user_id, chroma_path=chroma_path)

        if not storage_result or not storage_result.get('success'):
            result['error'] = 'Failed to store embeddings in ChromaDB'
            result['message'] = 'ChromaDB storage failed'
            return result

        result['details']['stored_in_chromadb'] = storage_result['stored_count']
        result['details']['collection_name'] = storage_result['collection_name']
        print(f"✅ Successfully stored in ChromaDB")

        # Pipeline completed successfully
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
    """
    Query the RAG system to get answers based on stored documents.
    
    Args:
        user_id (str): User identifier
        query (str): User's question
        model_name (str): LLM model to use ("phi-3", "tinyllama", or "qwen")
        top_k (int): Number of relevant chunks to retrieve (default: 5)
        temperature (float): Sampling temperature for generation (default: 0.7)
        max_tokens (int): Maximum tokens in response (default: 256)
        
    Returns:
        dict: Result containing answer, sources, and metadata
              Format: {
                  'success': True/False,
                  'query': 'user question',
                  'answer': 'generated answer',
                  'sources': [list of source documents],
                  'metadata': {model info, timing, etc},
                  'error': None or error message
              }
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
        print("\n" + "="*60)
        print(f"Processing Query for user: {user_id}")
        print("="*60)
        print(f"Query: {query}")
        print(f"Model: {model_name}")
        print(f"Top-K: {top_k}")
        
        # Step 1: Validate input
        if not query or not query.strip():
            result['error'] = 'Query cannot be empty'
            return result
        
        if len(query) > MAX_QUERY_LENGTH:
            result['error'] = f'Query too long. Maximum {MAX_QUERY_LENGTH} characters'
            return result
        
        if model_name not in AVAILABLE_MODELS:
            result['error'] = f'Invalid model. Choose from: {list(AVAILABLE_MODELS.keys())}'
            return result
        
        # Step 2: Load user's collection from ChromaDB
        print("\n[1/6] Loading user collection from ChromaDB...")
        try:
            client = chromadb.PersistentClient(path="./chroma_db")
            collection_name = f"user_{user_id}_documents"
            collection = client.get_collection(name=collection_name)
            print(f"✅ Collection loaded: {collection_name}")
        except Exception as e:
            result['error'] = f'No documents found for user {user_id}. Please upload PDFs using /rag endpoint first.'
            return result
        
        # Step 3: Generate query embedding
        print("\n[2/6] Generating query embedding...")
        embedding_model = load_embedding_model()
        query_embedding = embedding_model.encode(query).tolist()
        print(f"✅ Query embedded (384 dimensions)")
        
        # Step 4: Search ChromaDB for similar chunks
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
        
        # Step 5: Check relevance of results
        if not documents:
            result['error'] = 'No relevant information found in your documents'
            return result
        
        # Filter out very irrelevant results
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
        
        # Step 6: Build context from retrieved chunks
        print("\n[4/6] Building context from retrieved chunks...")
        context_parts = []
        sources = []
        
        for i, (doc, meta, dist) in enumerate(zip(relevant_docs, relevant_metas, relevant_distances)):
            # Add source reference
            context_parts.append(
                f"[Source {i+1}: {meta['filename']}, Page {meta['page_number']}]\n{doc}"
            )
            
            # Prepare source info for response
            similarity_score = round(1 - (dist / 2), 2)  # Convert distance to similarity (0-1)
            sources.append({
                'filename': meta['filename'],
                'page_number': meta['page_number'],
                'chunk_index': meta.get('chunk_index', 0),
                'similarity': similarity_score,
                'text_preview': doc[:150] + "..." if len(doc) > 150 else doc
            })
        
        context = "\n\n".join(context_parts)
        print(f"✅ Context built from {len(relevant_docs)} chunks")
        
        # Step 7: Create prompt for LLM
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
        
        # Step 8: Load LLM and generate answer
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
        
        # Extract only the answer part (remove the prompt)
        answer = full_response.split("Answer:")[-1].strip()
        
        print(f"✅ Answer generated")
        
        # Step 9: Calculate metrics
        end_time = time.time()
        response_time = round(end_time - start_time, 2)
        
        # Step 10: Build response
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
        
        print("\n" + "="*60)
        print("✅ QUERY COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Response time: {response_time}s")
        print(f"Answer preview: {answer[:100]}...")
        print("="*60)
        
        return result
        
    except Exception as e:
        result['error'] = str(e)
        print(f"\n❌ Query failed: {str(e)}")
        return result


# ============================================================
# TESTING
# ============================================================

if __name__ == "__main__":
    user_id = "user123"
    
    # Option 1: Run complete pipeline (RECOMMENDED)
    print("Running complete RAG pipeline...")
    result = process_rag_pipeline(user_id)
    
    if result['success']:
        print(f"\n✅ Success! {result['message']}")
        print(f"Details: {result['details']}")
    else:
        print(f"\n❌ Failed! {result['message']}")
        print(f"Error: {result['error']}")