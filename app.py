# app.py
import os
"""
remove uuid from here
"""
import uuid
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from ragpipeline import (
    process_rag_pipeline,
    query_documents,
    init_user_db,
    register_user,
    get_user_by_email
)

app = Flask(__name__)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
ALLOWED_EXTENSIONS = {'pdf'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# =====================================================
# Initialize SQLite user database
# =====================================================
init_user_db()

# =====================================================
# Home Endpoint
# =====================================================
@app.route("/")
def home():
    return jsonify({
        "message": "Welcome to the RAG API!",
        "available_endpoints": {
            "/register": "POST - Register a new user",
            "/upload": "POST - Upload PDF (form-data with user_id and file)",
            "/rag": "POST - Process RAG pipeline",
            "/query": "POST - Query documents with chat"
        },
        "status": "running"
    }), 200


# =====================================================
# Register User Endpoint
# =====================================================
@app.route("/register", methods=["POST"])
def register_api():
    try:
        """
        -> why taking prefered_model in register, does not makes sense
        -> if someone does not gives email in the payload, what will happen? check logically
        -> if get_user_by_email is returning None it means, user is not registered, this case must be handeled 
        """
        data = request.get_json() or {}
        username = data.get("username", "")
        email = data.get("email")
        preferred_model = data.get("preferred_model", "phi-3")

        if not username:
            return jsonify({"error": "Username is required"}), 400

        # If user exists by email, return it
        if email:
            existing = get_user_by_email(email)
            if existing:
                return jsonify({
                    "success": True,
                    "message": "Existing user found",
                    "user": existing
                }), 200

        # Create new user
        user = register_user(name=username, email=email, preferred_model=preferred_model)
        user_id = user['user_id']

        # Create user folders
        user_base_path = os.path.join(os.getcwd(), "user_data", user_id)
        rag_docs_path = os.path.join(user_base_path, "rag_docs")
        chroma_path = os.path.join(user_base_path, "chromadb")
        os.makedirs(rag_docs_path, exist_ok=True)
        os.makedirs(chroma_path, exist_ok=True)

        return jsonify({
            "success": True,
            "message": "User registered successfully",
            "user_id": user_id,
            "paths": {
                "rag_docs_path": rag_docs_path,
                "chroma_path": chroma_path
            }
        }), 201

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# =====================================================
# Upload PDF Endpoint - FIXED
# =====================================================
@app.route("/upload", methods=["POST"])
def upload_file():
    """
    Upload a PDF to the user's rag_docs folder.
    
    Postman Setup:
    1. Method: POST
    2. Body: form-data (NOT raw JSON)
    3. Add key "user_id" with your user_id value
    4. Add key "file" and change type to "File", then select your PDF
    """
    try:
        # Check if the post request has the file part
        if 'file' not in request.files:
            return jsonify({
                "success": False,
                "error": "No file part in the request. Make sure you're using form-data in Postman."
            }), 400

        # Get user_id from form data
        user_id = request.form.get("user_id")
        if not user_id:
            return jsonify({
                "success": False,
                "error": "Missing 'user_id' in form data."
            }), 400

        file = request.files['file']

        # If user does not select file, browser submits empty part
        if file.filename == '':
            return jsonify({
                "success": False,
                "error": "No file selected for uploading."
            }), 400

        # Check file extension
        if not allowed_file(file.filename):
            return jsonify({
                "success": False,
                "error": "Only PDF files are allowed."
            }), 400

        # Secure the filename to prevent directory traversal attacks
        filename = secure_filename(file.filename)

        # Ensure user directory exists
        user_path = os.path.join(os.getcwd(), "user_data", user_id, "rag_docs")
        os.makedirs(user_path, exist_ok=True)

        # Save the uploaded file
        save_path = os.path.join(user_path, filename)
        file.save(save_path)

        print(f"✅ File uploaded for user {user_id}: {save_path}")

        return jsonify({
            "success": True,
            "message": "File uploaded successfully.",
            "user_id": user_id,
            "filename": filename,
            "file_saved_to": save_path
        }), 200

    except Exception as e:
        print(f"❌ File upload failed: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# =====================================================
# RAG Pipeline Endpoint
# =====================================================
@app.route('/rag', methods=['POST'])
def rag_endpoint():
    """
    Executes the RAG pipeline for a user.
    Payload (JSON):
        {
            "user_id": "abc123"
        }
    """
    try:
        data = request.get_json() or {}
        user_id = data.get("user_id")

        if not user_id:
            return jsonify({"error": "Missing user_id in request"}), 400

        # Ensure directories exist
        user_base_path = os.path.join(os.getcwd(), "user_data", user_id)
        rag_docs_path = os.path.join(user_base_path, "rag_docs")
        chroma_path = os.path.join(user_base_path, "chromadb")

        if not os.path.exists(rag_docs_path):
            return jsonify({
                "success": False,
                "error": f"User {user_id} not found. Please register first."
            }), 404

        # Check if PDFs exist
        pdf_files = [f for f in os.listdir(rag_docs_path) if f.lower().endswith('.pdf')]
        if not pdf_files:
            return jsonify({
                "success": False,
                "error": f"No PDF files found for user {user_id}. Please upload PDFs first."
            }), 404

        # Run the RAG pipeline
        result = process_rag_pipeline(user_id)

        if result['success']:
            result['paths'] = {
                "rag_docs_path": rag_docs_path,
                "chroma_path": chroma_path
            }
            return jsonify(result), 200
        else:
            return jsonify(result), 500

    except Exception as e:
        print(f"❌ RAG pipeline failed: {str(e)}")
        return jsonify({
            "success": False,
            "message": "Error running RAG pipeline",
            "error": str(e)
        }), 500


# =====================================================
# Query Endpoint
# =====================================================
@app.route("/query", methods=["POST"])
def query_endpoint():
    """
    Query the user's processed documents using the RAG pipeline.
    Example:
    {
        "user_id": "3973b790",
        "question": "What is machine learning?",
        "model_name": "phi-3",
        "top_k": 5
    }
    """
    try:
        data = request.get_json(force=True)

        user_id = data.get("user_id")
        question = data.get("question")
        model_name = data.get("model_name", "phi-3")
        top_k = int(data.get("top_k", 5))

        if not user_id or not question:
            return jsonify({
                "success": False,
                "error": "Both 'user_id' and 'question' are required."
            }), 400

        # Ensure user's chroma directory exists
        user_base_path = os.path.join(os.getcwd(), "user_data", user_id)
        chroma_path = os.path.join(user_base_path, "chromadb")

        if not os.path.exists(chroma_path):
            return jsonify({
                "success": False,
                "error": f"No ChromaDB found for user '{user_id}'. Please run /rag first."
            }), 404

        print(f"\n🔍 Running query for user '{user_id}' using model '{model_name}'...")
        result = query_documents(user_id, question, model_name=model_name, top_k=top_k)

        if not result.get("success"):
            return jsonify({
                "success": False,
                "message": result.get("message", "Query failed"),
                "error": result.get("error", "Unknown error")
            }), 500

        return jsonify({
            "success": True,
            "user_id": user_id,
            "query": question,
            "answer": result.get("answer"),
            "sources": result.get("sources", []),
            "metadata": result.get("metadata", {})
        }), 200

    except Exception as e:
        print(f"❌ Query endpoint failed: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e),
            "message": "Unexpected server error during query."
        }), 500


# =====================================================
# Run Flask App
# =====================================================
if __name__ == "__main__":
    print("🚀 Starting RAG API Server...")
    print("📝 Available endpoints:")
    print("   POST /register - Register new user")
    print("   POST /upload - Upload PDF (form-data)")
    print("   POST /rag - Process RAG pipeline")
    print("   POST /query - Query documents")
    app.run(debug=True, host='0.0.0.0', port=5000)