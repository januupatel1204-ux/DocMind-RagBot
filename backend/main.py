# =========================================================
# MODERN RAG APPLICATION USING GEMINI + FAISS + LANGCHAIN
# WITH DOCUMENT / PDF UPLOAD SUPPORT
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import os
import shutil
import uuid

from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional

# =========================
# SET GEMINI API KEY
# =========================

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# =========================
# UPLOAD DIRECTORY
# =========================

UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# =========================
# GLOBAL STATE
# =========================

# Stores one vector store per session_id
vector_stores: dict = {}

# =========================
# EMBEDDING MODEL (shared)
# =========================

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-2",
    google_api_key=GOOGLE_API_KEY
)

# =========================
# LLM MODEL (shared)
# =========================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3
)

# =========================
# PROMPT TEMPLATE
# =========================

template = """
You are an AI assistant for question-answering tasks.

Use the retrieved context below to answer the question.

If the answer is not present in the context,
just say you don't know.

Keep the answer concise and clear.

Question:
{question}

Context:
{context}

Answer:
"""

prompt = ChatPromptTemplate.from_template(template)
output_parser = StrOutputParser()

# =========================
# HELPER: LOAD & INDEX FILE
# =========================

def load_and_index(file_path: str, session_id: str):
    """
    Load a .txt or .pdf file, split into chunks,
    embed them, and store in a FAISS vector store
    keyed by session_id.
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}. Only .txt and .pdf are supported.")

    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No content could be extracted from the uploaded file.")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    vector_stores[session_id] = vector_store
    return len(chunks)


# =========================
# HELPER: BUILD RAG CHAIN
# =========================

def build_rag_chain(session_id: str):
    if session_id not in vector_stores:
        raise HTTPException(
            status_code=400,
            detail="No document uploaded for this session. Please upload a document first."
        )

    retriever = vector_stores[session_id].as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    rag_chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | output_parser
    )

    return rag_chain


# =========================
# FASTAPI APP
# =========================

app = FastAPI(
    title="RAG Chatbot API",
    description="Upload .txt or .pdf documents and ask questions about them.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# REQUEST / RESPONSE MODELS
# =========================

class ChatRequest(BaseModel):
    question: str
    session_id: str  # Each uploaded document gets a session_id


class ChatResponse(BaseModel):
    answer: str
    session_id: str


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    chunks_created: int
    message: str


# =========================
# ROUTES
# =========================

@app.get("/")
async def root():
    return {
        "message": "RAG Chatbot API is running.",
        "endpoints": {
            "upload": "POST /upload  — Upload a .txt or .pdf file",
            "chat":   "POST /chat   — Ask a question about the uploaded document",
            "clear":  "DELETE /clear/{session_id} — Remove a session"
        }
    }


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a .txt or .pdf document.
    Returns a session_id to use for subsequent /chat requests.
    """
    allowed_types = [".txt", ".pdf"]
    ext = os.path.splitext(file.filename)[1].lower()

    if ext not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Only .txt and .pdf files are allowed."
        )

    # Generate a unique session ID for this upload
    session_id = str(uuid.uuid4())

    # Save the uploaded file
    save_path = os.path.join(UPLOAD_DIR, f"{session_id}{ext}")
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Load, chunk, embed, and index
    try:
        num_chunks = load_and_index(save_path, session_id)
    except ValueError as e:
        os.remove(save_path)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        os.remove(save_path)
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")

    return UploadResponse(
        session_id=session_id,
        filename=file.filename,
        chunks_created=num_chunks,
        message="Document uploaded and indexed successfully. Use the session_id to chat."
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Ask a question about a previously uploaded document.
    Requires the session_id returned from /upload.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        rag_chain = build_rag_chain(request.session_id)
        answer = rag_chain.invoke(request.question)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")

    return ChatResponse(
        answer=answer,
        session_id=request.session_id
    )


@app.delete("/clear/{session_id}")
async def clear_session(session_id: str):
    """
    Remove a session's vector store and uploaded file to free memory/disk.
    """
    removed = []

    if session_id in vector_stores:
        del vector_stores[session_id]
        removed.append("vector store")

    # Remove any uploaded file with this session_id
    for ext in [".txt", ".pdf"]:
        file_path = os.path.join(UPLOAD_DIR, f"{session_id}{ext}")
        if os.path.exists(file_path):
            os.remove(file_path)
            removed.append(f"file ({ext})")

    if not removed:
        raise HTTPException(status_code=404, detail="Session not found.")

    return {"message": f"Session {session_id} cleared.", "removed": removed}


@app.get("/sessions")
async def list_sessions():
    """List all active session IDs (documents currently in memory)."""
    return {"active_sessions": list(vector_stores.keys())}


# =========================
# RUN SERVER
# =========================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)