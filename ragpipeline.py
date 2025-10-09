import os
from pathlib import Path
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
import chromadb
from chromadb.config import Settings


# Initialize the embedding model globally (loaded once, used multiple times)
embedding_model = None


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


def read_pdf_files(user_id):
    """
    Reads all PDF files from a user's rag_doc directory.
    
    Args:
        user_id (str): The user identifier
        
    Returns:
        list: List of dictionaries containing extracted text and metadata
              Format: [
                  {
                      'filename': 'file.pdf',
                      'content': 'extracted text',
                      'pages': [
                          {'page_number': 1, 'text': 'page 1 text'},
                          {'page_number': 2, 'text': 'page 2 text'}
                      ]
                  }
              ]
        None: If directory doesn't exist or no PDFs found
    """
    # Construct the directory path
    rag_dir = Path(f"{user_id}/rag_doc")
    
    # Check if directory exists
    if not rag_dir.exists():
        print(f"Error: Directory {rag_dir} does not exist")
        return None
    
    # Get all PDF files in the directory
    pdf_files = list(rag_dir.glob("*.pdf"))
    
    if not pdf_files:
        print(f"Warning: No PDF files found in {rag_dir}")
        return None
    
    extracted_data = []
    
    # Process each PDF file
    for pdf_path in pdf_files:
        try:
            reader = PdfReader(pdf_path)
            
            # Extract text from all pages
            pages_data = []
            full_content = ""
            
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text()
                pages_data.append({
                    'page_number': page_num,
                    'text': page_text
                })
                full_content += page_text + "\n"
            
            # Store file data with metadata
            file_data = {
                'filename': pdf_path.name,
                'content': full_content.strip(),
                'pages': pages_data,
                'total_pages': len(reader.pages)
            }
            
            extracted_data.append(file_data)
            print(f"Successfully processed: {pdf_path.name} ({len(reader.pages)} pages)")
            
        except Exception as e:
            print(f"Error processing {pdf_path.name}: {str(e)}")
            continue
    
    return extracted_data if extracted_data else None


# Example usage (for testing)
if __name__ == "__main__":
    user_id = "user123"
    result = read_pdf_files(user_id)
    
    if result:
        for doc in result:
            print(f"\nFilename: {doc['filename']}")
            print(f"Total Pages: {doc['total_pages']}")
            print(f"Content Preview: {doc['content'][:200]}...")
    else:
        print("No documents processed")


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


def store_in_chromadb(embeddings_data, user_id):
    """
    Stores embeddings and metadata in ChromaDB.
    
    Args:
        embeddings_data (list): Output from generate_embeddings() function
                               List of dicts with 'text', 'embedding', 'metadata'
        user_id (str): User identifier for collection naming
        
    Returns:
        dict: Result with success status and count
              Format: {'success': True, 'stored_count': 10}
        None: If storage fails
    """
    # Validate input
    if not embeddings_data:
        print("Error: No embeddings data provided")
        return None
    
    print(f"\nStoring {len(embeddings_data)} embeddings in ChromaDB...")
    
    try:
        # Initialize ChromaDB client (persistent storage)
        client = chromadb.PersistentClient(path="./chroma_db")
        
        # Create or get collection for this user
        collection_name = f"user_{user_id}_documents"
        
        # Delete collection if it exists (for fresh start)
        # Remove this in production if you want to append data
        try:
            client.delete_collection(name=collection_name)
            print(f"Deleted existing collection: {collection_name}")
        except:
            pass
        
        # Create new collection
        collection = client.create_collection(
            name=collection_name,
            metadata={"description": f"Document embeddings for user {user_id}"}
        )
        
        # Prepare data for ChromaDB
        ids = []
        embeddings = []
        documents = []
        metadatas = []
        
        for i, item in enumerate(embeddings_data):
            # Generate unique ID for each chunk
            chunk_id = f"{item['metadata']['filename']}_page{item['metadata']['page_number']}_chunk{item['metadata']['chunk_index']}"
            
            ids.append(chunk_id)
            embeddings.append(item['embedding'])
            documents.append(item['text'])
            metadatas.append(item['metadata'])
        
        # Add to ChromaDB in batch
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        
        print(f"✅ Successfully stored {len(embeddings_data)} embeddings in ChromaDB")
        print(f"Collection name: {collection_name}")
        
        return {
            'success': True,
            'stored_count': len(embeddings_data),
            'collection_name': collection_name
        }
        
    except Exception as e:
        print(f"Error storing in ChromaDB: {str(e)}")
        return None


def process_rag_pipeline(user_id):
    """
    Complete RAG pipeline orchestrator.
    Processes PDFs through all stages: Reading → Chunking → Embeddings → ChromaDB
    
    Args:
        user_id (str): User identifier
        
    Returns:
        dict: Result with status and detailed information
              Format: {
                  'success': True/False,
                  'message': 'Description',
                  'details': {
                      'documents_processed': 2,
                      'chunks_created': 45,
                      'embeddings_generated': 45,
                      'stored_in_chromadb': 45,
                      'collection_name': 'user_123_documents'
                  },
                  'error': None or 'error message'
              }
    """
    result = {
        'success': False,
        'message': '',
        'details': {},
        'error': None
    }
    
    try:
        print("\n" + "="*60)
        print(f"Starting RAG Pipeline for user: {user_id}")
        print("="*60)
        
        # Step 1: Read PDF files
        print("\n[1/4] Reading PDF files...")
        pdf_data = read_pdf_files(user_id)
        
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
        storage_result = store_in_chromadb(embeddings_data, user_id)
        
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
        
        print("\n" + "="*60)
        print("✅ RAG PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Documents processed: {result['details']['documents_processed']}")
        print(f"Chunks created: {result['details']['chunks_created']}")
        print(f"Embeddings generated: {result['details']['embeddings_generated']}")
        print(f"Stored in ChromaDB: {result['details']['stored_in_chromadb']}")
        print(f"Collection: {result['details']['collection_name']}")
        print("="*60)
        
        return result
        
    except Exception as e:
        result['error'] = str(e)
        result['message'] = 'Pipeline failed with exception'
        print(f"\n❌ Pipeline failed: {str(e)}")
        return result


# Example usage (for testing the complete pipeline)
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
    
    # Option 2: Run individual steps (for testing/debugging)
    # Uncomment below if you want to test individual functions
    """
    print("\n" + "="*60)
    print("Testing Individual Functions")
    print("="*60)
    
    # Step 1: Read PDFs
    pdf_data = read_pdf_files(user_id)
    if pdf_data:
        print(f"✅ Read {len(pdf_data)} PDF(s)")
    
    # Step 2: Create chunks
    chunks = create_chunks(pdf_data)
    if chunks:
        print(f"✅ Created {len(chunks)} chunks")
    
    # Step 3: Generate embeddings
    embeddings_data = generate_embeddings(chunks)
    if embeddings_data:
        print(f"✅ Generated {len(embeddings_data)} embeddings")
        print(f"First embedding dimensions: {len(embeddings_data[0]['embedding'])}")
    
    # Step 4: Store in ChromaDB
    storage_result = store_in_chromadb(embeddings_data, user_id)
    if storage_result:
        print(f"✅ Stored {storage_result['stored_count']} items in ChromaDB")
    """