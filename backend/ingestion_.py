import os
import sys
import io
import httpx
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from logger.loggingUtil import get_logger

# ===============================
# UTF-8 Setup and Environment Init
# ===============================
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
os.environ["PYTHONUTF8"] = "1"

# # Optional: caching for tokenizer
# tiktoken_cache_dir = "D:\\chathancer_AI_Friday_Version\\backend\\token"
# os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

# Load environment variables from .env
load_dotenv()

logger = get_logger(__file__, log_file="main.log")

# Directory where Chroma will persist embeddings
CHROMA_DIR = "./chroma_index"


# ===============================
# Embedding + Ingestion Function
# ===============================
def ingest_docs(temp_file_path, chunk_size=1000, chunk_overlap=200):
    """
    Extract text from PDF, split into chunks, and store embeddings in local ChromaDB.
    """
    try:
        print("Using OpenAI API base: ", os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"))

        # --- OpenAI Embeddings ---
        embeddings = OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"),
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
            http_client=httpx.Client(verify=True)
        )

        # --- Load PDF documents ---
        loader = PyPDFLoader(temp_file_path)
        documents = loader.load()

        # --- Split text into chunks ---
        text_splitter = CharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap, separator="\n"
        )
        docs = text_splitter.split_documents(documents=documents)
        logger.info(f"Loaded {len(docs)} document chunks")

        # --- Persist embeddings in local Chroma DB ---
        logger.info("Storing embeddings in ChromaDB...")
        vectordb = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory=CHROMA_DIR
        )
        vectordb.persist()

        logger.info("Successfully stored documents in ChromaDB")
        return "Success"

    except Exception as e:
        logger.error(f"Error occurred while ingesting documents into ChromaDB :: {str(e)}")
        return "Error"


# ===============================
# Chat LLM Initialization
# ===============================
def get_chat_llm():
    """
    Initialize OpenAI GPT model for answering queries.
    """
    return ChatOpenAI(
        model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
        temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.1")),
        http_client=httpx.Client(verify=True)
    )
