from flask import Flask, request, jsonify
from ragpipeline import process_rag_pipeline

app = Flask(__name__)


@app.route('/rag', methods=['POST'])
def rag_endpoint():
    """
    RAG Pipeline Endpoint
    
    Payload:
        {
            "user_id": "user123"
        }
    
    Response:
        {
            "success": true,
            "message": "RAG pipeline completed successfully",
            "details": {
                "documents_processed": 2,
                "chunks_created": 45,
                "embeddings_generated": 45,
                "stored_in_chromadb": 45,
                "collection_name": "user_user123_documents"
            }
        }
    """
    try:
        # Get user_id from request payload
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'message': 'No JSON payload provided',
                'error': 'Request body must be JSON'
            }), 400
        
        user_id = data.get('user_id')
        
        if not user_id:
            return jsonify({
                'success': False,
                'message': 'Missing user_id',
                'error': 'user_id is required in the request payload'
            }), 400
        
        # Run the complete RAG pipeline
        result = process_rag_pipeline(user_id)
        
        # Return appropriate response based on success
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 500
            
    except Exception as e:
        return jsonify({
            'success': False,
            'message': 'Internal server error',
            'error': str(e)
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'RAG API',
        'version': '1.0'
    }), 200

@app.route('/', methods=['GET'])
def home():
    """Home page with API documentation"""
    return jsonify({
        'message': 'RAG API Server',
        'version': '1.0',
        'endpoints': {
            'POST /rag': 'Ingest PDF documents',
            'GET /health': 'Health check'
        },
        'usage': {
            'ingest': {
                'method': 'POST',
                'url': '/rag',
                'payload': {'user_id': 'your_user_id'}
            }
        }
    }), 200


if __name__ == '__main__':
    print("="*60)
    print("Starting RAG API Server")
    print("="*60)
    print("Endpoint: POST /rag")
    print("Payload: {'user_id': 'your_user_id'}")
    print("Health Check: GET /health")
    print("="*60)
    app.run(debug=True, host='0.0.0.0', port=5000)