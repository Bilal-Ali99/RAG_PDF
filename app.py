from flask import Flask, request, jsonify
from ragpipeline import process_rag_pipeline, query_documents, init_user_db, register_user, get_user_by_email

app = Flask(__name__)
init_user_db()



@app.route('/rag', methods=['POST'])
def rag_endpoint():
    """
    RAG Pipeline Endpoint - Ingest PDF documents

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
                "collection_name": "user123"
            }
        }
    """
    # Step 1: Parse the incoming JSON
    data = request.get_json()
    user_id = data.get("user_id")

    # Step 2: Validate input
    if not user_id:
        return jsonify({
            "success": False,
            "error": "Missing 'user_id' in request payload."
        }), 400

    # Step 3: Run the RAG pipeline for this user
    print(f"🔄 Running RAG pipeline for user: {user_id}")
    try:
        result = process_rag_pipeline(user_id)
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Error running RAG pipeline: {str(e)}"
        }), 500

    # Step 4: Handle pipeline output
    if isinstance(result, dict) and result.get("success"):
        return jsonify({
            "success": True,
            "message": "RAG pipeline completed successfully!",
            "details": result.get("details", {})
        }), 200
    else:
        return jsonify({
            "success": False,
            "error": result.get("message", "Unknown error"),
            "details": result.get("error", {})
        }), 500


@app.route('/query', methods=['POST'])
def query_endpoint():
    """
    Query Endpoint - Ask questions based on stored documents
    
    Payload:
        {
            "user_id": "user123",
            "query": "What is machine learning?",
            "model": "phi-3",           // optional, default: "phi-3"
            "top_k": 5,                 // optional, default: 5
            "temperature": 0.7,         // optional, default: 0.7
            "max_tokens": 256           // optional, default: 256
        }
    
    Response:
        {
            "success": true,
            "query": "What is machine learning?",
            "answer": "Based on the documents, machine learning is...",
            "sources": [
                {
                    "filename": "ai_guide.pdf",
                    "page_number": 3,
                    "similarity": 0.89,
                    "text_preview": "..."
                }
            ],
            "metadata": {
                "model_used": "phi-3",
                "chunks_retrieved": 5,
                "chunks_used": 3,
                "response_time_seconds": 2.3
            }
        }
    """
    try:
        # Get parameters from request payload
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No JSON payload provided'
            }), 400
        
        user_id = data.get('user_id')
        query = data.get('query')
        
        if not user_id:
            return jsonify({
                'success': False,
                'error': 'user_id is required'
            }), 400
        
        if not query:
            return jsonify({
                'success': False,
                'error': 'query is required'
            }), 400
        
        # Optional parameters with defaults
        model_name = data.get('model', 'phi-3')
        top_k = data.get('top_k', 5)
        temperature = data.get('temperature', 0.7)
        max_tokens = data.get('max_tokens', 256)
        
        # Validate parameters
        if not isinstance(top_k, int) or top_k < 1 or top_k > 10:
            return jsonify({
                'success': False,
                'error': 'top_k must be an integer between 1 and 10'
            }), 400
        
        if not isinstance(temperature, (int, float)) or temperature < 0 or temperature > 1:
            return jsonify({
                'success': False,
                'error': 'temperature must be a number between 0 and 1'
            }), 400
        
        if not isinstance(max_tokens, int) or max_tokens < 50 or max_tokens > 1024:
            return jsonify({
                'success': False,
                'error': 'max_tokens must be an integer between 50 and 1024'
            }), 400
        
        # Query the documents
        result = query_documents(
            user_id=user_id,
            query=query,
            model_name=model_name,
            top_k=top_k,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # Return appropriate response based on success
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 404 if 'not found' in result.get('error', '').lower() else 500
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/models', methods=['GET'])
def models_endpoint():
    """
    Get available LLM models
    
    Response:
        {
            "models": {
                "phi-3": {...},
                "tinyllama": {...},
                "qwen": {...}
            }
        }
    """
    from ragpipeline import AVAILABLE_MODELS
    
    return jsonify({
        'models': AVAILABLE_MODELS,
        'default': 'phi-3'
    }), 200


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'RAG API',
        'version': '1.0',
        'endpoints': {
            'POST /rag': 'Ingest PDF documents',
            'POST /query': 'Query stored documents',
            'GET /models': 'List available models',
            'GET /health': 'Health check'
        }
    }), 200


@app.route("/register", methods=["POST"])
def register():
    """
    Registers a new user or fetches existing one (by email).
    Example request body:
    {
        "name": "Bilal",
        "email": "bilal@example.com",
        "preferred_model": "tinyllama"
    }
    """
    data = request.get_json()

    name = data.get("name")
    email = data.get("email")
    preferred_model = data.get("preferred_model", "phi-3")

    # If email is provided, check if user already exists
    if email:
        existing_user = get_user_by_email(email)
        if existing_user:
            return jsonify({
                "success": True,
                "message": "Existing user found",
                "user": existing_user
            })

    # Register a new user
    new_user = register_user(name=name, email=email, preferred_model=preferred_model)
    return jsonify({
        "success": True,
        "message": "User registered successfully",
        "user": new_user
    })


@app.route('/', methods=['GET'])
def home():
    """Home page with API documentation"""
    return jsonify({
        'message': 'RAG API Server',
        'version': '1.0',
        'endpoints': {
            'POST /rag': {
                'description': 'Ingest PDF documents',
                'payload': {
                    'user_id': 'string (required)'
                }
            },
            'POST /query': {
                'description': 'Query stored documents',
                'payload': {
                    'user_id': 'string (required)',
                    'query': 'string (required)',
                    'model': 'string (optional, default: phi-3)',
                    'top_k': 'integer (optional, default: 5)',
                    'temperature': 'float (optional, default: 0.7)',
                    'max_tokens': 'integer (optional, default: 256)'
                }
            },
            'GET /models': {
                'description': 'List available LLM models'
            },
            'GET /health': {
                'description': 'Health check'
            }
        },
        'available_models': ['phi-3', 'tinyllama', 'qwen']
    }), 200


if __name__ == '__main__':
    print("="*60)
    print("Starting RAG API Server")
    print("="*60)
    print("Endpoints:")
    print("  POST /rag     - Ingest PDF documents")
    print("  POST /query   - Query stored documents")
    print("  GET  /models  - List available models")
    print("  GET  /health  - Health check")
    print("  GET  /        - API documentation")
    print("="*60)
    print("Available Models: phi-3, tinyllama, qwen")
    print("="*60)
    app.run(debug=True, host='0.0.0.0', port=5000)