import os
from pathlib import Path
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np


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


# Example usage (for testing)
if __name__ == "__main__":
    user_id = "user123"
    
    # Step 1: Read PDFs
    print("="*60)
    print("STEP 1: READING PDF FILES")
    print("="*60)
    pdf_data = read_pdf_files(user_id)
    
    if pdf_data:
        for doc in pdf_data:
            print(f"\nFilename: {doc['filename']}")
            print(f"Total Pages: {doc['total_pages']}")
            print(f"Content Preview: {doc['content'][:200]}...")
        
        # Step 2: Create chunks
        print("\n" + "="*60)
        print("STEP 2: CREATING CHUNKS")
        print("="*60)
        chunks = create_chunks(pdf_data)
        
        if chunks:
            # Display first 2 chunks as example
            print(f"\nShowing first 2 chunks:")
            for i, chunk in enumerate(chunks[:2]):
                print(f"\n--- Chunk {i+1} ---")
                print(f"Filename: {chunk['metadata']['filename']}")
                print(f"Page: {chunk['metadata']['page_number']}")
                print(f"Chunk Index: {chunk['metadata']['chunk_index']}")
                print(f"Text Preview: {chunk['text'][:150]}...")
            
            # Step 3: Generate embeddings
            print("\n" + "="*60)
            print("STEP 3: GENERATING EMBEDDINGS")
            print("="*60)
            embeddings_data = generate_embeddings(chunks)
            
            if embeddings_data:
                # Display first embedding as example
                print(f"\nShowing first chunk with embedding:")
                first_chunk = embeddings_data[0]
                print(f"Filename: {first_chunk['metadata']['filename']}")
                print(f"Page: {first_chunk['metadata']['page_number']}")
                print(f"Text Preview: {first_chunk['text'][:100]}...")
                print(f"Embedding dimensions: {len(first_chunk['embedding'])}")
                print(f"First 10 embedding values: {first_chunk['embedding'][:10]}")
                
                print("\n" + "="*60)
                print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
                print("="*60)
                print(f"Total documents processed: {len(pdf_data)}")
                print(f"Total chunks created: {len(chunks)}")
                print(f"Total embeddings generated: {len(embeddings_data)}")
    else:
        print("No documents processed")