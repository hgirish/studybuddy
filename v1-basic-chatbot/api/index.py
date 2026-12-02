from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pathlib import Path
import os
from dotenv import load_dotenv
import numpy as np
from typing import List, Tuple
from pathlib import Path
import threading


from langchain_qdrant import QdrantVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain.tools import tool
from langchain.agents import create_agent


# Load .env from parent directory (v1-basic-chatbot/)
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

# Validate API key at startup
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = "google_genai:gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 3072  # Adjust based on the embedding model used


if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is not set")

# ============== RAG Implementation ==============


# Initialize embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL)

# Create in-memory Qdrant client
client = QdrantClient(":memory:")

COLLECTION_NAME = "study_materials"

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDING_DIMENSION,  # Adjust based on your embedding model
        distance=Distance.COSINE
    )
)

vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings)


def index_document(file_path: str, doc_name: str):
    """Load, chunk, and index a document into the vector database."""
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len)
    chunks = text_splitter.split_documents(documents)

    for chunk in chunks:
        chunk.metadata["source"] = doc_name

    vector_store.add_documents(chunks)

    return len(chunks)


@tool
def search_materials(query: str) -> str:
    """Search the indexed materials for information about a topic.
    Use this when you need to find specific information from the student's uploaded study materials. Return a concise summary of the relevant information, citing the source document.

    Args:
        query (str): The search query or topic to look for in the indexed materials.
    """

    results = vector_store.similarity_search(query, k=3)

    if not results:
        return "No relevant information found in the study materials."

    formatted = []
    for doc in results:
        source = doc.metadata.get("source", "Unknown")
        formatted.append(f"[From {source}]: \n{doc.page_content}")

    return "\n\n".join(formatted)


class SimpleVectorDB:
    def __init__(self):
        self.vectors = []
        self.texts = []
        self.metadata = []

    def add(self, vector: List[float], text: str, meta: dict):
        self.vectors.append(vector)
        self.texts.append(text)
        self.metadata.append(meta)

    def search(self, query_vector: List[float], k: int = 5):
        if not self.vectors:
            return []

        query = np.array(query_vector)
        similarities = []

        for vec in self.vectors:
            # Compute cosine similarity
            similarity = np.dot(query, vec) / \
                (np.linalg.norm(query) * np.linalg.norm(vec))
            similarities.append(similarity)

        top_k = np.argsort(similarities)[-k:][::-1]

        results = []
        for idx in top_k:
            results.append({'text': self.texts[idx], 'metadata': self.metadata[idx],
                           'score': float(similarities[idx])})

        return results


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = words[i:i + chunk_size]
        chunks.append(' '.join(chunk))

    return chunks


app = FastAPI()

# CORS for local development (frontend on port 3000, backend on port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


client = ChatGoogleGenerativeAI(
    google_api_key=GEMINI_API_KEY,
    model=MODEL
)
vector_db = SimpleVectorDB()


def embed_text(text: str) -> List[float]:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


def retrieve_context(query: str, k: int = 3) -> str:
    query_embedding = embed_text(query)
    results = vector_db.search(query_embedding, k)

    context_parts = []
    for result in results:
        context_parts.append(
            f"[From {result['metadata']['doc_name']}]: {result['text']}")

    return "\n\n".join(context_parts)


def answer_question(question: str) -> str:
    context = retrieve_context(question)

    prompt = f'''You are a StudyBuddy, a helpful tutoring assistant.
    
    Given the flowing context from study materials, answer the student's question. Be clear and thorough, and cite which document you are referencing when relevant.
     If the context does not contain enough information to answer the question, say "I don't know" instead of making up an answer.
     
     Context: 
     {context}
     
     Question: {question}'''

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{
            "role": "user",
            "content": prompt
        }]
    )

    return response.choices[0].message.content


class ChatRequest(BaseModel):
    message: str


# System prompt
SYSTEM_PROMPT = """You are StudyBuddy, an AI tutoring assistant helping students study Sherlock Holmes stories.
 
IMPORTANT: The student has uploaded study materials (Sherlock Holmes stories) that you MUST search
before answering questions about characters, plots, or events. Always use the search_materials tool
first for any question about:
- Characters (Holmes, Watson, Irene Adler, Moriarty, etc.)
- Story plots or mysteries
- Specific events or quotes
- Anything related to the study materials
 
Only answer from general knowledge for questions completely unrelated to the study materials
(like math questions or general facts).
 
When you search, cite which story the information comes from."""


tools = [search_materials]

agent = create_agent(model=MODEL, tools=tools, system_prompt=SYSTEM_PROMPT)

indexing_status = {"done": False, "count": 0, "chunks": 0, "current_file": ""}


def index_all_documents():
    """"Index all documents from the documents directory."""
    if indexing_status["done"]:
        return indexing_status["chunks"]

    documents_dir = Path("documents")
    story_files = sorted(
        list(documents_dir.glob("*.txt")) +
        list(documents_dir.glob("*.md"))
    )

    print("Indexing stories...")
    total_chunks = 0
    for filepaht in story_files:
        doc_name = filepaht.stem.replace("-", " ").replace("_", " ").title()
        indexing_status["current_file"] = doc_name
        num_chunks = index_document(str(filepaht), doc_name)
        total_chunks += num_chunks
        indexing_status["chunks"] = total_chunks
        print(f"Indexed {num_chunks} chunks from {doc_name}.")
    indexing_status["done"] = True
    indexing_status["count"] = len(story_files)
    return total_chunks


thread = threading.Thread(target=index_all_documents, daemon=True)
thread.start()

response = agent.invoke({
    "messages": [{"role": "user", "content": "Who is Irene Adler?"}]
})

messages = response["messages"]

reasoning_parts = []
final_answer = ""

for msg in messages:
    msg_type = getattr(msg, "type", None)
    if msg_type == "ai" and hasattr(msg, "tool_calls") and msg.tool_calls:
        for tool_call in msg.tool_calls:
            reasoning_parts.append(f"Action: {tool_call['name']}")
            reasoning_parts.append(f"Input: {tool_call['args']}")
    elif msg_type == "tool":
        tool_name = getattr(msg, "name", "search_materials")
        reasoning_parts.append(
            f"Observation from {tool_name}: \n{msg.content[:500]}")
    elif msg_type == "ai" and hasattr(msg, "content"):
        if not getattr(msg, "tool_calls", []):
            final_answer = msg.content

print("Reasoning:", reasoning_parts)
print("Final Answer:", final_answer)


@app.get("/api/status")
def get_status():
    """Check indexing status."""
    return {
        "indexing_complete": len(vector_db.vectors) > 0,
        "chunks_in_db": len(vector_db.vectors)
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        reply = answer_question(request.message)
        return {"reply": reply}

    except Exception as e:
        error_detail = f"{type(e).__name__}: {str(e)}"
        raise HTTPException(status_code=500, detail=error_detail)
