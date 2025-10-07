from flask import Flask, request, jsonify
from ragpipeline import read_pdf_files

app = Flask(__name__)

@app.route('/rag', methods=['POST'])
def rag_endpoint():
    user_id = request.json.get('user_id')
    
    pdf_data = read_pdf_files(user_id)
    
    if pdf_data:
        # Process the extracted data
        # (chunking, embeddings, etc.)
        return jsonify({'status': 'success', 'files_processed': len(pdf_data)})
    else:
        return jsonify({'status': 'error', 'message': 'No PDFs found'}), 404


if __name__ == '__main__':
    app.run(debug=True)