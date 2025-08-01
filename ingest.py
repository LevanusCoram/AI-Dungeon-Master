from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.schema import Document
import os

def ingest_documents(source_path: str, persist_dir: str, chunk_size: int = 2000, chunk_overlap: int = 400):
    """
    Splits a text file into larger chunks and creates a Chroma vector store.

    :param source_path: Path to the source text file.
    :param persist_dir: Directory to persist the Chroma database.
    :param chunk_size: Maximum chunk size (in characters).
    :param chunk_overlap: Overlap between chunks (in characters).
    """
    if not os.path.exists(source_path):
        print(f"Source file '{source_path}' not found. Skipping ingestion for this file.")
        return

    with open(source_path, "r", encoding="utf-8") as f:
        text = f.read()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " "]
    )
    text_chunks = splitter.split_text(text)

    docs = [Document(page_content=chunk,
                      metadata={"source": source_path, "chunk_id": i})
            for i, chunk in enumerate(text_chunks)]

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    os.makedirs(persist_dir, exist_ok=True)

    vectordb = Chroma(
        embedding_function=embeddings,
        persist_directory=persist_dir
    )

    vectordb.add_documents(docs)

    vectordb.persist()
    print(f"Ingested {len(docs)} chunks from '{source_path}' into '{persist_dir}'")


if __name__ == "__main__":
    files = [
        {"source": "rulebook.txt", "persist": "./db_rules"},
        {"source": "lorebook_summary.txt", "persist": "./db_lore"},
        {"source": "lorebook.txt", "persist": "./db_lore"},
        {"source": "classes_summary.txt", "persist": "./db_rules"}
    ]

    for entry in files:
        ingest_documents(entry["source"], entry["persist"], chunk_size=2000, chunk_overlap=400)

    print("Ingestion process finished with larger chunks.")
