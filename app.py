# app.py
import os
import uuid
from flask import Flask, request, jsonify
from ragpipeline import process_rag_pipeline, query_documents, init_user_db, register_user, get_user_by_email

app = Flask(__name__)

# ensure user db exists
init_user_db()

@app.route("/")
def home():
    return jsonify({
        "message": "Welcome to the RAG API!",
        "available_endpoints": ["/register", "/rag", "/query","/upload"],
        "status": "running"
    })

@app.route("/register", methods=["POST"])
def register_api():
    data = request.get_json() or {}
    username = data.get("username", "")
    email = data.get("email")
    preferred_model = data.get("preferred_model", "phi-3")

    if not username:
        return jsonify({"error": "Username is required"}), 400

    # If email provided and found, return existing user
    if email:
        existing = get_user_by_email(email)
        if existing:
            return jsonify({"success": True, "message": "Existing user found", "user": existing}), 200

    # create new user via register_user (which returns short hex id)
    user = register_user(name=username, email=email, preferred_model=preferred_model)
    user_id = user['user_id']

    # create user's folders (no 'user_' prefix)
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
    

@app.route("/upload", methods=["POST"])
def upload_pdf():
    """
    Upload one or more PDF files for a specific user.
    
    Form-Data Example (Postman):
        Key: user_id  | Value: <user_id>        (type: text)
        Key: files     | Value: <attach files>  (type: file, multiple allowed)
    
    Stores PDFs in: ./user_data/<user_id>/rag_docs/
    """
    try:
        user_id = request.form.get("user_id")
        if not user_id:
            return jsonify({"success": False, "error": "Missing 'user_id'"}), 400

        # Check uploaded files
        if "files" not in request.files:
            return jsonify({"success": False, "error": "No files part in the request"}), 400

        files = request.files.getlist("files")
        if not files or len(files) == 0:
            return jsonify({"success": False, "error": "No files uploaded"}), 400

        # Ensure user folder exists
        user_base_path = os.path.join(os.getcwd(), "user_data", user_id)
        rag_docs_path = os.path.join(user_base_path, "rag_docs")
        os.makedirs(rag_docs_path, exist_ok=True)

        saved_files = []
        for file in files:
            if file.filename.lower().endswith(".pdf"):
                save_path = os.path.join(rag_docs_path, file.filename)
                file.save(save_path)
                saved_files.append(file.filename)
            else:
                print(f"⚠️ Skipping non-PDF file: {file.filename}")

        if not saved_files:
            return jsonify({"success": False, "error": "No valid PDF files uploaded"}), 400

        return jsonify({
            "success": True,
            "message": f"Uploaded {len(saved_files)} PDF(s) successfully.",
            "user_id": user_id,
            "uploaded_files": saved_files,
            "storage_path": rag_docs_path
        }), 201

    except Exception as e:
        return jsonify({
            "success": False,
            "message": "Error uploading file(s)",
            "error": str(e)
        }), 500    


@app.route('/rag', methods=['POST'])
def rag_endpoint():
    """
    RAG Pipeline Endpoint - Ingest PDF documents for a specific user.
    Payload: {"user_id": "<id>"}
    """
    try:
        data = request.get_json() or {}
        user_id = data.get("user_id")
        if not user_id:
            return jsonify({"error": "Missing user_id in request"}), 400

        # ensure user directories exist (consistent with register)
        user_base_path = os.path.join(os.getcwd(), "user_data", user_id)
        rag_docs_path = os.path.join(user_base_path, "rag_docs")
        chroma_path = os.path.join(user_base_path, "chromadb")
        os.makedirs(rag_docs_path, exist_ok=True)
        os.makedirs(chroma_path, exist_ok=True)

        result = process_rag_pipeline(user_id)

        # Attach paths info in the response (for debugging)
        result['paths'] = {
            "rag_docs_path": rag_docs_path,
            "chroma_path": chroma_path
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({"success": False, "message": "Error running RAG pipeline", "error": str(e)}), 500

@app.route("/query", methods=["POST"])
def query_api():
    data = request.get_json() or {}
    user_id = data.get("user_id")
    question = data.get("question")
    model_name = data.get("model", "phi-3")
    top_k = data.get("top_k", 5)
    temperature = data.get("temperature", 0.7)
    max_tokens = data.get("max_tokens", 256)

    if not user_id or not question:
        return jsonify({"error": "Both user_id and question are required."}), 400

    result = query_documents(user_id=user_id, query=question, model_name=model_name,
                             top_k=top_k, temperature=temperature, max_tokens=max_tokens)
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)
