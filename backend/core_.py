import os
import json
from dotenv import load_dotenv
from typing import Any, Dict, List

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.vectorstores import Chroma
# from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings
# from langchain.chains.combine_documents import create_stuff_documents_chain
# from langchain.chains.history_aware_retriever import create_history_aware_retriever
# from langchain.chains.retrieval import create_retrieval_chain
import httpx
import tiktoken
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from logger.loggingUtil import get_logger

# ======================================================
# Setup
# ======================================================
load_dotenv()
logger = get_logger(__file__, log_file="main.log")

# # Enable tiktoken cache directory
# tiktoken_cache_dir = os.getenv("TIKTOKEN_CACHE_DIR", "D:\\chathancer_AI_Friday_Version\\backend\\token")
# os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

# Global client (secure SSL)
client = httpx.Client(verify=True)

SOME_ERROR_OCCURRED_ = "Oops!! Some Error occurred!!"
FALLBACK_RESPONSE = (
    "⚠️ Sorry, I cannot answer this query because it is either too vague "
    "or not related to the industry context. "
    "Please ask something relevant to equipment manuals, troubleshooting, or maintenance.\n"
    "Supervisor Name: Mr. K Mohan\n"
    "Email: k.mohan@kpowers.com"
)

FEW_SHOTS_FILE = os.getenv("FEW_SHOTS_FILE", "./few_shots.json")

# ======================================================
# Few-Shot Loader
# ======================================================
def load_few_shots() -> str:
    """Load few-shot examples from JSON file and format as prompt text."""
    if not os.path.exists(FEW_SHOTS_FILE):
        logger.warning("⚠️ Few-shots file not found, skipping examples...")
        return ""

    try:
        with open(FEW_SHOTS_FILE, "r", encoding="utf-8") as f:
            examples = json.load(f)

        formatted = []
        for ex in examples:
            formatted.append(
                f"\n[User Query]: {ex.get('query')}\n[Assistant Answer]: {ex.get('answer')}"
            )

        return "\n\n--- Few-shot Examples ---\n" + "\n".join(formatted) + "\n\n"

    except Exception as e:
        logger.error(f"Error loading few-shots :: {e}")
        return ""


# ======================================================
# Core LLM Chain Runner
# ======================================================
def run_llm(query: str, chat_history: List[Dict[str, Any]] = []):
    """
    Executes a retrieval-augmented generation (RAG) pipeline:
    1. Load embeddings from Chroma
    2. Retrieve documents
    3. Generate final answer using OpenAI GPT model
    """

    try:
        # -----------------------------------------------------
        # OpenAI Embeddings
        # -----------------------------------------------------
        embeddings = OpenAIEmbeddings(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"),
            http_client=client,
        )

        # -----------------------------------------------------
        # Chroma Vector Store
        # -----------------------------------------------------
        persist_directory = os.getenv("CHROMA_DB_DIR", "./chroma_index")
        docsearch = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )

        # -----------------------------------------------------
        # OpenAI Chat LLM
        # -----------------------------------------------------
        chat = ChatOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
            model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.7")),
            http_client=client,
        )

        # -----------------------------------------------------
        # Few-shot Injection
        # -----------------------------------------------------
        few_shot_examples = load_few_shots()

        # Rephrase prompt — makes user query more precise
        rephrase_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that reformulates user questions "
                       "to be more clear and complete, considering the chat history."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])

        # Retrieval QA prompt with context + few-shot guidance
        retrieval_qa_chat_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a helpful AI assistant for the garment industry.\n"
             "Use the retrieved context below to answer questions accurately.\n"
             "If you don’t know the answer or lack context, just respond with: 'I don’t know.'\n"
             "Avoid guessing.\n\n"
             f"{few_shot_examples}"
             "Context:\n{context}"
             ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])

        # -----------------------------------------------------
        # Chain Setup
        # -----------------------------------------------------
        stuff_documents_chain = create_stuff_documents_chain(chat, retrieval_qa_chat_prompt)

        history_aware_retriever = create_history_aware_retriever(
            llm=chat,
            retriever=docsearch.as_retriever(),
            prompt=rephrase_prompt
        )

        qa_chain = create_retrieval_chain(
            retriever=history_aware_retriever,
            combine_docs_chain=stuff_documents_chain
        )

        logger.info("-->> QA INVOKING -->>>")

        # Run with query and chat history
        result = qa_chain.invoke({
            "input": query,
            "chat_history": chat_history
        })

        # -----------------------------------------------------
        # Guardrail Check
        # -----------------------------------------------------
        answer_text = result.get("answer", "").strip().lower()
        if (
            not answer_text
            or "i don’t know" in answer_text
            or "sorry" in answer_text
            or "not enough context" in answer_text
        ):
            logger.warning("⚠️ Guardrail triggered, returning fallback response.")
            return {"answer": FALLBACK_RESPONSE}

    except Exception as e:
        logger.error(f"Exception occurred:: {e}")
        return {"answer": SOME_ERROR_OCCURRED_}

    logger.info(f"Information Retrieved :: Result :: {result}")
    return result
