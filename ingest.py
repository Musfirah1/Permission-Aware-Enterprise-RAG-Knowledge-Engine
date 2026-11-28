import os
from pathlib import Path
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path("docs")
DB_DIR = Path("chroma_db")
COLLECTION_NAME = "enterprise_docs"

# Map filenames to the minimum or required role tag
ROLE_MAP = {
    "company_handbook.pdf": "intern",
    "engineering_runbook.md": "engineer",
    "hr_compensation_2027.pdf": "manager",
}
DEFAULT_ROLE = "intern"


def extract_pages(file_path: Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, text) tuples for supported files."""
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages

    if suffix in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8").strip()
        return [(1, text)] if text else []

    return []


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into overlapping character windows."""
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks = []
    start = 0
    step = chunk_size - overlap

    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += step

    return chunks


def main() -> None:
    DOCS_DIR.mkdir(exist_ok=True)
    files = sorted(
        p for p in DOCS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}
    )

    if not files:
        print(f"No .pdf, .txt, or .md files found in '{DOCS_DIR}/'. Add files and re-run.")
        return

    embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for file_path in files:
        role = ROLE_MAP.get(file_path.name, DEFAULT_ROLE)
        pages = extract_pages(file_path)

        for page_num, page_text in pages:
            chunks = chunk_text(page_text)
            for chunk_idx, chunk in enumerate(chunks):
                doc_id = f"{file_path.name}::p{page_num}::c{chunk_idx}"
                ids.append(doc_id)
                documents.append(chunk)
                metadatas.append(
                    {
                        "source": file_path.name,
                        "page": page_num,
                        "chunk": chunk_idx,
                        "role": role,
                    }
                )

    if not documents:
        print("Files were found, but no readable text could be extracted.")
        return

    embeddings = embedder.encode(documents, show_progress_bar=False).tolist()

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"Successfully indexed {len(documents)} chunks from {len(files)} file(s) into '{DB_DIR}/'.")


if __name__ == "__main__":
    main()