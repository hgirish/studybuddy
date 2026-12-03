from fastapi import HTTPException
import asyncio
from fastapi import BackgroundTasks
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
import httpx

from langchain_qdrant import QdrantVectorStore
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
# from langchain_google_genai import ChatGoogleGenerativeAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_cloudflare import CloudflareWorkersAIEmbeddings


# Load .env from parent directory (v1-basic-chatbot/)
BASE_DIR = Path(__file__).resolve().parent.parent
env_path = BASE_DIR / ".env"
load_dotenv(env_path)

# Validate API key at startup
# GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
# MODEL = "google_genai:gemini-3.5-flash-lite"
MODEL = "groq:openai/gpt-oss-120b"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 384  # Adjust based on the embedding model used


# if not GEMINI_API_KEY:
#     raise ValueError("GEMINI_API_KEY environment variable is not set")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable is not set")


# def get_embedding(text: str) -> list[float]:
#     url = f"https://cloudflare.com{os.environ['CF_ACCOUNT_ID']}/ai/run/@cf/baai/bge-small-en-v1.5"
#     response = httpx.post(
#         url,
#         headers={"Authorization": f"Bearer {os.environ['CF_API_TOKEN']}"},
#         json={"text": [text]},
#     )
#     response.raise_for_status()
#     return response.json()["result"]["data"][0]

# embeddings = MistralAIEmbeddings(model="mistral-embed")
# embeddings = HuggingFaceEndpointEmbeddings(
#     model="BAAI/bge-small-en-v1.5",
#     huggingfacehub_api_token=os.environ["HF_TOKEN"],
# )

account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
api_token = os.environ.get("CLOUDFLARE_API_TOKEN")

if not account_id or not api_token:
    raise ValueError("Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN")

embeddings = CloudflareWorkersAIEmbeddings(
    account_id=account_id,
    api_token=api_token,
    model_name="@cf/baai/bge-small-en-v1.5",
)
# Note: Output vector size is 384 (update Qdrant's VectorParams size=384)


# ============== RAG Implementation ==============


# Initialize embeddings
# embeddings = GoogleGenerativeAIEmbeddings(
#     model=EMBEDDING_MODEL)

# Create in-memory Qdrant client
# qdrant_client = QdrantClient(":memory:")
qdrant_url = os.environ.get("QDRANT_URL")
qdrant_api_key = os.environ.get("QDRANT_API_KEY")
if not qdrant_url or not qdrant_api_key:
    raise ValueError("Missing QDRANT_URL or QDRANT_API_KEY")

qdrant_client = QdrantClient(
    url=qdrant_url,
    api_key=qdrant_api_key,
)
COLLECTION_NAME = "study_materials"
if not qdrant_client.collection_exists(collection_name=COLLECTION_NAME):
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIMENSION,  # Adjust based on your embedding model
            distance=Distance.COSINE
        )
    )

vector_store = QdrantVectorStore(
    client=qdrant_client,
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


# System prompt that defines the agent's behavior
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


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = words[i:i + chunk_size]
        chunks.append(' '.join(chunk))

    return chunks


tools = [search_materials]

agent = create_agent(model=MODEL, tools=tools, system_prompt=SYSTEM_PROMPT)

indexing_status = {"done": False, "count": 0, "chunks": 0, "current_file": ""}


def index_all_documents():
    if qdrant_client.count(collection_name=COLLECTION_NAME).count > 0:
        indexing_status["done"] = True
        return indexing_status["chunks"]

    """"Index all documents from the documents directory."""
    if indexing_status["done"]:
        return indexing_status["chunks"]

    documents_dir = BASE_DIR / "documents"
    print(f"Looking for documents in: {documents_dir.resolve()}")
    if not documents_dir.exists():
        raise FileNotFoundError(
            f"Documents directory not found: {documents_dir.resolve()}")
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

    print(
        f"\nTotal: {total_chunks} chunks indexed from {len(story_files)} stories")

    indexing_status["done"] = True
    indexing_status["count"] = len(story_files)
    indexing_status["current_file"] = ""
    return total_chunks


# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """Start background indexing on startup (runs once when server starts)."""
#     # Start indexing in a background thread so API is responsive immediately
#     thread = threading.Thread(target=index_all_documents, daemon=True)
#     thread.start()
#     print("Server started. Document indexing is running in the background...")
#     yield

app = FastAPI(title="StudyBuddy API", version="1.0.0")


# CORS for local development (frontend on port 3000, backend on port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


class ChatRequest(BaseModel):
    message: str


@app.get("/api/build_index")
async def build_index(background_tasks: BackgroundTasks):
    if indexing_status["done"]:
        return {"message": "Indexing already completed."}

    background_tasks.add_task(index_all_documents)
    return {"message": "Indexing started in background."}


@app.get("/api/status")
async def get_status():
    """Check indexing status directly from Qdrant + in-progress state."""
    try:
        # Check if collection exists and get live point count from Qdrant
        exists = await asyncio.to_thread(
            qdrant_client.collection_exists, collection_name=COLLECTION_NAME
        )
        qdrant_chunks = 0
        if exists:
            count_res = await asyncio.to_thread(
                qdrant_client.count, collection_name=COLLECTION_NAME, exact=True
            )
            qdrant_chunks = count_res.count

        # Sync local state if Qdrant already has persisted chunks from a prior run
        is_complete = indexing_status["done"] or (
            qdrant_chunks > 0 and not indexing_status["current_file"]
        )

        return {
            "indexing_complete": is_complete,
            "documents_indexed": indexing_status["count"],
            "chunks_in_db": qdrant_chunks or indexing_status["chunks"],
            "current_file": indexing_status["current_file"],
        }
    except Exception as e:
        raise HTTPException(
            status_code=503, detail=f"Qdrant status check failed: {e}")


@app.post("/api/chat")
def chat(request: ChatRequest):
    """Handle chat requests from the frontend."""

    try:
        # Ensure documents are indexed before processing the chat request
        if not indexing_status["done"]:
            index_all_documents()

        # Run the agent (it will decide whether to use the search tool)
        response = agent.invoke({
            "messages": [{"role": "user", "content": request.message}]
        })

        # Extract reasoning and final answer from the agent's response
        messages = response["messages"]
        reasoning_parts = []
        final_answer = ""

        for msg in messages:
            msg_type = getattr(msg, "type", None)

            # Skip the  user message
            if msg_type == "human":
                continue

            # Tool calls shown when the agent decides to use a tool (like search_materials)
            if msg_type == "ai" and hasattr(msg, "tool_calls") and msg.tool_calls:
                for tool_call in msg.tool_calls:
                    reasoning_parts.append(f"Action: {tool_call['name']}")
                    reasoning_parts.append(f"Input: {tool_call['args']}")

            # Tool responses show what the search found
            elif msg_type == "tool":
                tool_name = getattr(msg, "name", "search_materials")
                content = msg.content if msg.content else ''
                # Truncate long content for readability
                display_content = content[:800] + \
                    "..." if len(content) > 800 else content

                reasoning_parts.append(
                    f"Observation from {tool_name}: \n{display_content}")

            # the final AI message contains the answer to the user's question
            elif msg_type == "ai" and hasattr(msg, "content"):
                if not getattr(msg, "tool_calls", []):
                    final_answer = msg.content

        # combine reasoning steps (can be displayed in frontend to show agent's thought process)
        reasoning = "\n".join(reasoning_parts) if reasoning_parts else None

        return {"reply": final_answer, "reasoning": reasoning}
    except Exception as e:
        error_detail = f"{type(e).__name__}: {str(e)}"
        raise HTTPException(status_code=500, detail=error_detail)
