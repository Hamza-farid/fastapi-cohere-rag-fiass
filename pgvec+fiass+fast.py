import os
import psycopg2
import numpy as np
import faiss
import cohere
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import List
from contextlib import asynccontextmanager
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# ========== Load ENV ==========
load_dotenv()
co = cohere.Client(os.getenv("COHERE_API_KEY"))

# ========== DB Setup ==========
DB_PARAMS = {
    "dbname": "postgres",
    "user": "postgres",
    "password": os.getenv("POSTGRES_PASSWORD"),
    "host": "localhost",
    "port": 5432
}
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    content TEXT,
    embedding VECTOR(1024)
);
"""
INSERT_SQL = "INSERT INTO documents (content, embedding) VALUES (%s, %s);"

# ========== FAISS Setup ==========
dimension = 1024
faiss_index = faiss.IndexFlatL2(dimension)
faiss_texts = []

# ========== Chat History ==========
chat_history = []

# ========== FastAPI Setup ==========
@asynccontextmanager
async def lifespan(app: FastAPI):
    create_table()
    docs = load_and_split_text("file.txt")
    vectors = embed_documents(docs)
    index_documents(docs, vectors)
    yield  # App is running
    # Cleanup if needed on shutdown

app = FastAPI(lifespan=lifespan)

class MessageInput(BaseModel):
    message: str

class MessageOutput(BaseModel):
    role: str
    message: str

# ========== DB Functions ==========
def connect_db():
    conn = psycopg2.connect(**DB_PARAMS)
    conn.autocommit = True
    return conn

def create_table():
    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(CREATE_TABLE_SQL)

def insert_into_pgvector(docs, vectors):
    with connect_db() as conn:
        with conn.cursor() as cur:
            for text, vec in zip(docs, vectors):
                cur.execute(INSERT_SQL, (text, vec))

def pgvector_fallback(query_vec):
    with connect_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT content FROM documents ORDER BY embedding <-> %s LIMIT 1;",
                (query_vec.tolist(),)
            )
            result = cur.fetchone()
            return result[0] if result else None

# ========== Text & Embedding ==========
def load_and_split_text(path, chunk_size=100, chunk_overlap=20):
    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read().strip()
    doc = [Document(page_content=raw_text)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(doc)
    return [c.page_content for c in chunks]

def embed_documents(docs):
    response = co.embed(
        texts=docs,
        model="embed-multilingual-v3.0",
        input_type="search_document"
    )
    return response.embeddings

def embed_query(text):
    response = co.embed(
        texts=[text],
        model="embed-multilingual-v3.0",
        input_type="search_query"
    )
    return np.array(response.embeddings[0], dtype='float32')

# ========== Indexing ==========
def index_documents(docs, vectors):
    global faiss_index, faiss_texts
    np_vectors = np.array(vectors).astype('float32')

    if np_vectors.ndim != 2 or np_vectors.shape[1] != dimension:
        raise ValueError(f"Embedding shape mismatch: Expected (?, {dimension}), got {np_vectors.shape}")

    faiss_index.add(np_vectors)
    faiss_texts.extend(docs)
    insert_into_pgvector(docs, vectors)

# ========== Retrieval ==========
def get_best_match(query_vec, k=1):
    query = np.array([query_vec], dtype='float32')
    try:
        D, I = faiss_index.search(query, k)
        matches = [faiss_texts[i] for i in I[0] if i != -1]
        return " ".join(matches) if matches else None
    except Exception as e:
        print("FAISS error:", e)
        return None

# ========== Response Generation ==========
def generate_response(user_input, context):
    global chat_history

    system_message = {"role": "SYSTEM", "message": "You are a helpful assistant."}
    if not chat_history or chat_history[0].get("role") != "SYSTEM":
        chat_history.insert(0, system_message)

    chat_history.append({"role": "USER", "message": user_input})
    response = co.chat(
        model="command-r",
        message=user_input,
        temperature=0.5,
        documents=[{"text": context}],
        chat_history=chat_history
    )
    reply = response.text.strip()
    chat_history.append({"role": "CHATBOT", "message": reply})
    return reply

# ========== API Endpoints ==========
@app.get("/messages", response_model=List[MessageOutput])
def get_messages():
    return chat_history

@app.post("/messages", response_model=MessageOutput)
def post_message(message_input: MessageInput):
    user_input = message_input.message
    if not user_input.strip():
        return {"role": "CHATBOT", "message": "Please enter a valid query."}

    query_vec = embed_query(user_input)
    best_chunk = get_best_match(query_vec, k=1)
    if not best_chunk:
        best_chunk = pgvector_fallback(query_vec)

    if best_chunk:
        reply = generate_response(user_input, best_chunk)
    else:
        reply = "Sorry, I couldn't find anything relevant."

    return {"role": "CHATBOT", "message": reply}
