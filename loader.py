import logging
import os
from docx import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCX_PATH = os.path.join(os.path.dirname(__file__), "data", "Grandview_Pinnacle_Hotel_Guide.docx")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

_vector_store = None
logger = logging.getLogger(__name__)


def _extract_text_from_docx(path: str) -> str:
    doc = Document(path)
    parts = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    return "\n".join(parts)


def build_vector_store() -> FAISS:
    raw_text = _extract_text_from_docx(DOCX_PATH)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(raw_text)

    if not chunks:
        raise ValueError("No text chunks produced from the document. Check that the .docx file is not empty.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        api_key=GEMINI_API_KEY,
    )
    return FAISS.from_texts(chunks, embedding=embeddings)


def get_vector_store() -> FAISS:
    global _vector_store
    if _vector_store is None:
        if not os.path.exists(DOCX_PATH):
            logger.warning("Hotel guide not found at %s; starting without indexed context.", DOCX_PATH)
            return None

        try:
            _vector_store = build_vector_store()
        except Exception as exc:
            logger.exception("Failed to build vector store: %s", exc)
            return None
    return _vector_store


def retrieve(query: str, k: int = 4) -> list:
    store = get_vector_store()
    if store is None:
        return []

    results = store.similarity_search(query, k=k)
    return [doc.page_content for doc in results]
