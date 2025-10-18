from flask import Flask, request, jsonify
from ragpipeline import process_rag_pipeline
import os
import uuid

app = Flask(__name__)

# -------------------------------
# HOME ENDPOINT
# -------------------------------
@app.route("/")
def home():
    return jsonify({
        "message": "Welcome to the RAG API!",
        "available_endpoints": ["/register", "/rag", "/query"],
        "status": "running"
    })


# -------------------------------
# REGISTER USER ENDPOINT
# -------------------------------
@app.route("/register", methods=["POST"])
def register_user():
    """
    Creates a new user and assigns a unique user_id.
    Example payload:
    {
        "username": "JohnDoe"
    }
    """
    data = request.get_json()
    username = data.get("username")

    if not username:
        return jsonify({"error": "Username is required"}), 400

    # Generate a unique user_id (UUID-based)
    user_id = str(uuid.uuid4())[:8]

    # Create user-specific directories
    base_path = os.path.join(os.getcwd(), "user_data")
    user_base_path = os.path.join(base_path, f"{user_id}")
    rag_docs_path = os.path.join(user_base_path, "rag_docs")
    chroma_path = os.path.join(user_base_path, "chromadb")

    os.makedirs(rag_docs_path, exist_ok=True)
    os.makedirs(chroma_path, exist_ok=True)

    return jsonify({
        "success": True,
        "message": f"User registered successfully!",
        "username": username,
        "user_id": user_id,
        "paths": {
            "rag_docs_path": rag_docs_path,
            "chroma_path": chroma_path
        }
    }), 201


# -------------------------------
# RAG PIPELINE ENDPOINT
# -------------------------------
@app.route('/rag', methods=['POST'])
def rag_endpoint():
    """
    RAG Pipeline Endpoint - Ingest PDF documents for a specific user.
    Example payload:
    {
        "user_id": "abc123"
    }
    """
    try:
        data = request.get_json()
        user_id = data.get("user_id")

        if not user_id:
            return jsonify({"error": "Missing user_id in request"}), 400

        # Base directory for all users
        base_path = os.path.join(os.getcwd(), "user_data")

        # Create user-specific directories
        user_base_path = os.path.join(base_path, f"user_{user_id}")
        rag_docs_path = os.path.join(user_base_path, "rag_docs")
        chroma_path = os.path.join(user_base_path, "chromadb")

        # Ensure directories exist
        os.makedirs(rag_docs_path, exist_ok=True)
        os.makedirs(chroma_path, exist_ok=True)

        # ✅ Run RAG pipeline for this user
        result = process_rag_pipeline(user_id)

        # Attach paths info in the response (for debugging)
        result['paths'] = {
            "rag_docs_path": rag_docs_path,
            "chroma_path": chroma_path
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({
            "success": False,
            "message": "Error running RAG pipeline",
            "error": str(e)
        }), 500


# -------------------------------
# QUERY ENDPOINT (placeholder for Phase 3)
# -------------------------------
@app.route("/query", methods=["POST"])
def query_endpoint():
    """
    Placeholder for querying user's stored documents.
    Example payload:
    {
        "user_id": "abc123",
        "question": "What is AI?"
    }
    """
    data = request.get_json()
    user_id = data.get("user_id")
    question = data.get("question")

    if not user_id or not question:
        return jsonify({
            "error": "Both user_id and question are required."
        }), 400

    # Placeholder logic
    return jsonify({
        "success": True,
        "message": f"Received query for user {user_id}",
        "question": question,
        "answer": "Query endpoint not yet implemented (Phase 3)."
    })


# -------------------------------
# MAIN ENTRY POINT
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
