"""
csv_utils.py

Utilities to load CSV files using LangChain's CSVLoader,
split into chunks, and create/query a FAISS vector store
with Google Generative AI embeddings.

To be used from main.py.
"""

import os
from typing import List
import tempfile

from langchain.document_loaders import CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document 


def _ensure_dir(path: str) -> None:
    """Make sure a directory exists."""
    os.makedirs(path, exist_ok=True)


def load_csv_documents(csv_files: List) -> List[Document]:
    """Load CSV files into LangChain Documents quickly (using temp files)."""
    documents: List[Document] = []

    for f in csv_files:
        if hasattr(f, "name"):  # Streamlit UploadedFile
            # Save to a temporary file (fast, auto-cleaned)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                tmp.write(f.getbuffer())
                tmp_path = tmp.name
            filename = f.name
        else:  # already a file path
            tmp_path = f
            filename = os.path.basename(f)

        loader = CSVLoader(file_path=tmp_path)
        docs = loader.load()

        # Attach filename metadata
        for d in docs:
            d.metadata = d.metadata or {}
            d.metadata["source"] = filename

        documents.extend(docs)

    return documents


def get_csv_text_chunks(csv_files: List, chunk_size: int = 1000, chunk_overlap: int = 0) -> List[Document]:
    """Load CSV files and split them into smaller chunks (Documents)."""
    documents = load_csv_documents(csv_files)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)
    return chunks


def create_csv_vector_store(chunks: List[Document], index_dir: str = "faiss_csv_index") -> None:
    """Create a FAISS vector store from CSV chunks and save locally."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    vector_store = FAISS.from_documents(chunks, embeddings)
    _ensure_dir(index_dir)
    vector_store.save_local(index_dir)


def build_csv_index_from_files(csv_files: List, index_dir: str = "faiss_csv_index",
                               chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
    """Pipeline: load CSVs, split into chunks, and build FAISS index."""
    chunks = get_csv_text_chunks(csv_files, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    create_csv_vector_store(chunks, index_dir=index_dir)


def load_csv_vector_store(index_dir: str = "faiss_csv_index") -> FAISS:
    """Load an existing FAISS index for CSVs."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)


def query_csv(question: str, index_dir: str = "faiss_csv_index", k: int = 4):
    """Quick query helper to fetch top-k chunks from CSV FAISS index."""
    db = load_csv_vector_store(index_dir)
    return db.similarity_search(question, k=k)
