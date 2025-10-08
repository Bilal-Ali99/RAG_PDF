from flask import Flask, request, jsonify
from ragpipeline import read_pdf_files, create_chunks, generate_embeddings

app = Flask(__name__)

@app.route('/rag', methods=['POST'])
def rag_endpoint():
    user_id = request.json.get('user_id')
    
    # Step 1: Read PDFs
    pdf_data = read_pdf_files(user_id)
    if not pdf_data:
        return jsonify({'error': 'No PDFs found'}), 404
    
    # Step 2: Create chunks
    chunks = create_chunks(pdf_data)
    if not chunks:
        return jsonify({'error': 'Chunking failed'}), 500
    
    # Step 3: Generate embeddings
    embeddings_data = generate_embeddings(chunks)
    if not embeddings_data:
        return jsonify({'error': 'Embedding generation failed'}), 500
    
    # TODO: Store in ChromaDB (next step)
    
    return jsonify({
        'status': 'success',
        'chunks_processed': len(embeddings_data)
    })