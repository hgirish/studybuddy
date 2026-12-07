import random
import re
from contextlib import asynccontextmanager
from fastapi import HTTPException
import asyncio
from fastapi import BackgroundTasks
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


from pathlib import Path
import os
from dotenv import load_dotenv
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path
import threading
import httpx

from langchain_qdrant import QdrantVectorStore
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_cloudflare import CloudflareWorkersAIEmbeddings
from langgraph.graph import StateGraph, END
from .state import StudyBuddyState
from .agents.tutor import create_tutor_agent, tutor_explain
from .agents.card_generator import create_card_generator_agent, generate_cards, generate_single_card
from .agents.quality_checker import create_quality_checker_agent, check_card_quality, check_cards_batch
from .agents.supervisor import create_supervisor_agent, route_request, should_generate_cards


# Load .env from parent directory (v1-basic-chatbot/)
BASE_DIR = Path(__file__).resolve().parent.parent
env_path = BASE_DIR / ".env"
load_dotenv(env_path)

# Check if running on Vercel
IS_VERCEL = os.environ.get("VERCEL") == "1"


# LangSmith setup
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "studybuddy-v5"


# Validate API key at startup
# GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
# MODEL = "google_genai:gemini-3.5-flash-lite"
MODEL = "qwen/qwen3.8-27b"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_MODEL = "@cf/qwen/qwen3-embedding-0.6b"
EMBEDDING_DIMENSION = 1024  # Adjust based on the embedding model used


# if not GEMINI_API_KEY:
#     raise ValueError("GEMINI_API_KEY environment variable is not set")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable is not set")

# Create the specialize agents
tutor_llm = create_tutor_agent(MODEL)
card_generator_llm = create_card_generator_agent(MODEL)
quality_checker_llm = create_quality_checker_agent(MODEL)
supervisor_llm = create_supervisor_agent(MODEL)


def supervisor_node(state: StudyBuddyState) -> dict:
    """Route the request to the appropriate agent."""
    query = state.get("query", "")

    context = {
        "current_mode": state.get("current_mode", "learning"),
        "pending_cards": state.get("pending_cards", []),
        "card_context": state.get("card_context"),
    }

    # Check if we just got an explanation (for auto card generation)
    if state.get("response") and should_generate_cards(state.get("response", "")):
        context["recent_explanation"] = True

    decision = route_request(supervisor_llm, query, context)

    return {"next_agent": decision.get("next_agent", "respond")}


def tutor_node(state: StudyBuddyState) -> dict:
    """Have the Tutor explain a concept."""
    query = state.get("query", "")

    card_context = state.get("card_context")

    # Search for relevant context
    context = search_materials(query)

    # Get the explanation
    explanation = tutor_explain(tutor_llm, query, context, card_context)

    return {"response": explanation, "current_topic": query[:50]}


def card_generator_node(state: StudyBuddyState) -> dict:
    """Generate flashcards."""
    topic = state.get("current_topic", "AI Engineering")
    explanation = state.get("response", "")

    # Search for additional context
    context = search_materials(topic)

    # Generate cards
    cards = generate_cards(card_generator_llm, topic, context, explanation)

    return {"pending_cards": cards}


def quality_checker_node(state: StudyBuddyState) -> dict:
    """Check quality of pending cards."""
    pending = state.get("pending_cards", [])

    if not pending:
        return {"pending_cards": [], "approved_cards": []}

    # Check each card
    approved = check_cards_batch(quality_checker_llm, pending)

    return {"pending_cards": [], "approved_cards": approved}


def respond_node(state: StudyBuddyState) -> dict:
    """Final response node - just passes through."""
    return {}


def route_after_supervisor(state: StudyBuddyState) -> str:
    """Route based on supervisor decision."""
    next_agent = state.get("next_agent", "respond")

    if next_agent in ["tutor", "card_generator", "quality_checker"]:
        return next_agent

    return "respond"


def route_after_tutor(state: StudyBuddyState) -> str:
    """After tutor, check if we should generate cards."""
    response = state.get("response", "")
    if should_generate_cards(response):
        return "card_generator"

    return "respond"


def route_after_card_generator(state: StudyBuddyState) -> str:
    """After generating cards, always check quality."""
    pending = state.get("pending_cards", [])

    if pending:
        return "quality_checker"

    return "respond"

# ============================== Build the Multi-Agent Graph =================== #


def build_studybuddy_graph():
    """Build the complete multi-agent graph."""
    graph = StateGraph(StudyBuddyState)

    # Add nodes
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("tutor", tutor_node)
    graph.add_node("card_generator", card_generator_node)
    graph.add_node("quality_checker", quality_checker_node)
    graph.add_node("respond", respond_node)

    # Entry point
    graph.set_entry_point("supervisor")

    # Supervisor routes to workers
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "tutor": "tutor",
            "card_generator": "card_generator",
            "quality_checker": "quality_checker",
            "respond": "respond"
        },
    )

    # Tutor can trigger card generation
    graph.add_conditional_edges(
        "tutor",
        route_after_tutor,
        {
            "card_generator": "card_generator",
            "respond": "respond"
        },
    )

    # Card generator always goes to quality checker
    graph.add_conditional_edges(
        "card_generator",
        route_after_card_generator,
        {
            "quality_checker": "quality_checker",
            "respond": "respond"
        },
    )

    # Quality checker goes to respond
    graph.add_edge("quality_checker", "respond")

    # Respond ends the graph
    graph.add_edge("respond", END)

    return graph.compile()


# Create the agent (will be initialized after indexing)
studybuddy = None
_initialized = False


def ensure_initialized():
    """Ensure documents are indexed and agent is ready. Thread-safe."""
    global studybuddy, _initialized
    if _initialized:
        return

    print("Initializing StudyBuddy v5...")
    index_reference_guides()
    studybuddy = build_studybuddy_graph()
    _initialized = True
    print("Multi-agent system ready")


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"lifespan: IS_VERCEL: {IS_VERCEL}")
    if not IS_VERCEL:
        # Local: use background thread for faster startup
        def init():
            ensure_initialized()

        thread = threading.Thread(target=init, daemon=True)
        thread.start()
        print("Server started. Document indexing  running in background...")
    yield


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
    model_name=EMBEDDING_MODEL,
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

COLLECTION_NAME = "ai_engineering_guides_v5"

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


def search_materials(query: str, k: int = 4) -> str:
    """Search the knowledge base for relevant content."""
    results = vector_store.similarity_search(query, k=k)

    if not results:
        return ""

    formatted = []
    for doc in results:
        source = doc.metadata.get("source", "Unknown")
        formatted.append(f"[{source}]:\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted)


# System prompt that defines the agent's behavior
# SYSTEM_PROMPT = """You are StudyBuddy, an AI tutoring assistant helping students study Sherlock Holmes stories.

# IMPORTANT: The student has uploaded study materials (Sherlock Holmes stories) that you MUST search
# before answering questions about characters, plots, or events. Always use the search_materials tool
# first for any question about:
# - Characters (Holmes, Watson, Irene Adler, Moriarty, etc.)
# - Story plots or mysteries
# - Specific events or quotes
# - Anything related to the study materials

# Only answer from general knowledge for questions completely unrelated to the study materials
# (like math questions or general facts).

# When you search, cite which story the information comes from."""


# def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
#     words = text.split()
#     chunks = []

#     for i in range(0, len(words), chunk_size - overlap):
#         chunk = words[i:i + chunk_size]
#         chunks.append(' '.join(chunk))

#     return chunks


# tools = [search_materials]

# agent = create_agent(model=MODEL, tools=tools, system_prompt=SYSTEM_PROMPT)

indexing_status = {"done": False, "count": 0, "chunks": 0, "current_file": ""}


def index_reference_guides():
    if qdrant_client.count(collection_name=COLLECTION_NAME).count > 0:
        indexing_status["done"] = True
        return indexing_status["chunks"]

    """"Index all documents from the documents directory."""
    if indexing_status["done"]:
        return indexing_status["chunks"]

    """Index all reference guides markdown files."""
    documents_dir = Path(__file__).parent.parent / "documents"
    if not documents_dir.exists():
        print(f"Documents directory not found: {documents_dir}")
        indexing_status["done"] = True
        return 0

    guide_files = sorted(documents_dir.glob("ref-*.md"))
    if not guide_files:
        print("No ref-*.md files found in documents directory")
        indexing_status["done"] = True
        return 0

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=100, length_function=len
    )

    print("Indexing reference guides...")
    total_chunks = 0
    for file_path in guide_files:
        doc_name = file_path.stem.replace("ref-", "").replace("-", " ").title()
        indexing_status["current_file"] = doc_name

        loader = TextLoader(str(file_path), encoding="utf-8")
        documents = loader.load()
        chunks = text_splitter.split_documents(documents)

        # Add source metadata
        for chunk in chunks:
            chunk.metadata["source"] = doc_name

        vector_store.add_documents(chunks)
        total_chunks += len(chunks)
        indexing_status["chunks"] = total_chunks
        print(f"Indexed {len(chunks)} chunks from {doc_name}")

    print(
        f"\nTotal: {total_chunks} chunks indexed from {len(guide_files)} guides")

    indexing_status["done"] = True
    indexing_status["count"] = len(guide_files)
    indexing_status["current_file"] = ""

    return total_chunks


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


_cached_chapters = None


def parse_topic_list() -> list[dict]:
    """Parse topic-list.md into structured chapter data. Cached after first call."""
    global _cached_chapters
    if _cached_chapters:
        return _cached_chapters

    topic_file = Path(__file__).parent.parent / "documents" / "topic-list.md"
    if not topic_file.exists():
        print(f"topic-list.md not found at {topic_file}")
        return []

    content = topic_file.read_text()
    chapters = []
    current_chapter = None
    current_section = None

    for line in content.split("\n"):
        line = line.rstrip()

        # Match chapter heading: # Chapter X: Title
        chapter_match = re.match(r"^# Chapter (\d+):\s*(.+)$", line)
        if chapter_match:
            if current_chapter:
                chapters.append(current_chapter)
            current_chapter = {
                "id": int(chapter_match.group(1)),
                "title": chapter_match.group(2).strip(),
                "sections": [],
            }
            current_section = None
            continue

        # Match section heading: ## Section Name
        section_match = re.match(r"^## (.+)$", line)
        if section_match and current_chapter:
            current_section = {"name": section_match.group(
                1).strip(), "subtopics": []}
            current_chapter["sections"].append(current_section)
            continue

        # Match subtopic - subtopic text
        subtopic_match = re.match(r"^- (.+)$", line)
        if subtopic_match and current_section:
            current_section["subtopics"].append(
                subtopic_match.group(1).strip())

    # Add the last chapter
    if current_chapter:
        chapters.append(current_chapter)

    _cached_chapters = chapters
    print(f"Parsed {len(chapters)} chapters from topic-list.md")
    return chapters


def get_topics_for_scope(chapter_id: int, scope: str) -> list[dict]:
    """ Get sections/topics for the given scope."""
    chapters = parse_topic_list()
    topics = []

    if scope == "cumulative":
        target_chapters = [c for c in chapters if c["id"] <= chapter_id]
    else:
        target_chapters = [c for c in chapters if c["id"] == chapter_id]

    for chapter in target_chapters:
        for section in chapter["sections"]:
            topics.append(
                {
                    "chapter_id": chapter["id"],
                    "chapter_title": chapter["title"],
                    "section_name": section["name"],
                    "subtopics": section["subtopics"]
                }
            )

    return topics

# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """Start background indexing on startup (runs once when server starts)."""
#     # Start indexing in a background thread so API is responsive immediately
#     thread = threading.Thread(target=index_all_documents, daemon=True)
#     thread.start()
#     print("Server started. Document indexing is running in the background...")
#     yield


app = FastAPI(title="StudyBuddy API", version="1.0.0", lifespan=lifespan)


# CORS for local development (frontend on port 3000, backend on port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


class ChatRequest(BaseModel):
    message: str
    chapter_id: Optional[int] = None
    scope: Optional[str] = None
    card_context: Optional[dict] = None


class ChatResponse(BaseModel):
    reply: str


class FlashCardRequest(BaseModel):
    chapter_id: int
    scope: str = "single"
    current_topic: Optional[str] = None
    previous_question: Optional[str] = None


class FlashCardResponse(BaseModel):
    question: str
    answer: str
    topic: str
    source: str


@app.get("/api/build_index")
async def build_index(background_tasks: BackgroundTasks):
    if indexing_status["done"]:
        return {"message": "Indexing already completed."}

    background_tasks.add_task(index_reference_guides)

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


@app.get("/api/chapters")
def get_chapters():
    """Get all chapters parsed from topic-list.md"""
    chapters = parse_topic_list()
    return {"chapters": chapters}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Handle chat requests through the multi-agent system."""

    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=500, detail="GROQ_API_KEY not configured")

    # On Vercel, initialize synchronously on first request
    if IS_VERCEL:
        ensure_initialized()
    elif studybuddy is None:
        raise HTTPException(
            status_code=503,
            detail="Agent still initializing. Please wait for indexing to complete.",
        )

    try:
        # Build the initial state
        initial_state = {
            "query": request.message,
            "messages": [],
            "current_mode": "learning",
            "pending_cards": [],
            "approved_cards": [],
            "current_topic": "",
            "card_context": request.card_context,
            "response": "",
            "next_agent": None,
        }

        result = studybuddy.invoke(initial_state)

        return ChatResponse(
            reply=result.get("response", "I couldn't generate a response."),
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"{type(e).__name__}: {str(e)}")


@app.post("/api/flashcard", response_model=FlashCardResponse)
def generate_flashcard(request: FlashCardRequest):
    """Generate a single flashcard scoped to selected chapters."""
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=500, detail="GROQ_API_KEY not configured")

        # On Vercel, initialize synchronously on first request
    if IS_VERCEL:
        ensure_initialized()
    elif studybuddy is None:
        raise HTTPException(
            status_code=503,
            detail="Agent still initializing. Please wait for indexing to complete.",
        )

    # Get topics for the requested scope
    topics = get_topics_for_scope(request.chapter_id, request.scope)
    if not topics:
        raise HTTPException(
            status_code=400, detail=f"No topics found for chapter {request.chapter_id}"
        )

    # Select topic (honor current_topic for "Study More", else random)
    if request.current_topic:
        matching = [t for t in topics if t["section_name"]
                    == request.current_topic]
        selected_topic = matching[0] if matching else random.choice(topics)
    else:
        selected_topic = random.choice(topics)

    topic_name = selected_topic["section_name"]
    subtopics = selected_topic["subtopics"]

    # Search for context
    context = search_materials(topic_name, k=4)

    card = generate_single_card(
        card_generator_llm, topic_name, subtopics, context, request.previous_question
    )

    if card is None:
        raise HTTPException(
            status_code=500, detail=f"Failed to generate flashcard")

    # Quality Check
    approved = check_cards_batch(quality_checker_llm, [card])
    if approved:
        card = approved[0]

    return FlashCardResponse(
        question=card.get("question", ""),
        answer=card.get("answer", ""),
        topic=topic_name,
        source="rag" if context else "llm",
    )


# Serve static files (local development only)
if not IS_VERCEL:
    frontend_path = Path(__file__).parent.parent / "frontend"
    if frontend_path.exists():
        app.mount(
            "/", StaticFiles(directory=frontend_path, html=True), name="frontend"
        )
