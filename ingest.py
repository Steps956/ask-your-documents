from pathlib import Path
from pypdf import PdfReader
import chromadb
import ollama   
import io

EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 800    # characters per chunk
OVERLAP = 150       # shared characters between neighboring chunks
BATCH = 10          # chunks stored per step (also the progress step)


db = chromadb.PersistentClient(path="chroma_db")
collection = db.get_or_create_collection(
    "docs", metadata={"hnsw:space": "cosine"}
)


def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks

def embed(texts):
    return ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"]


SUPPORTED = ["pdf", "docx", "pptx", "txt", "md"]
SECTION_SIZE = 3000  # characters per "section" for files without pages


def _get_bytes(file):
    if isinstance(file, (str, Path)):
        return Path(file).read_bytes()
    return file.getvalue() if hasattr(file, "getvalue") else file.read()


def _split_sections(text, size=SECTION_SIZE):
    """Group plain text into sections, breaking at paragraph ends."""
    sections, current = [], ""
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        if current and len(current) + len(para) > size:
            sections.append(current)
            current = ""
        current += para + "\n"
    if current.strip():
        sections.append(current)
    return sections


def extract_pages(file, name):
    """Returns (kind, [(number, text), ...]) for any supported file."""
    ext = Path(name).suffix.lower()

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(_get_bytes(file)))
        pages = [(i, p.extract_text() or "") for i, p in enumerate(reader.pages, 1)]
        return "page", pages

    if ext == ".docx":
        from docx import Document
        doc = Document(io.BytesIO(_get_bytes(file)))
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                lines.append(" | ".join(c.text.strip() for c in row.cells))
        return "section", list(enumerate(_split_sections("\n".join(lines)), 1))

    if ext == ".pptx":
        from pptx import Presentation
        prs = Presentation(io.BytesIO(_get_bytes(file)))
        slides = []
        for i, slide in enumerate(prs.slides, 1):
            parts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    parts.append(shape.text_frame.text)
                if shape.has_table:
                    for row in shape.table.rows:
                        parts.append(" | ".join(c.text for c in row.cells))
            if slide.has_notes_slide:
                notes = slide.notes_slide.notes_text_frame
                if notes:
                    parts.append(notes.text)
            slides.append((i, "\n".join(parts)))
        return "slide", slides

    if ext in (".txt", ".md"):
        text = _get_bytes(file).decode("utf-8", errors="ignore")
        return "section", list(enumerate(_split_sections(text), 1))

    raise ValueError(f"Unsupported file type: {ext or 'unknown'}")


def ingest_file(file, name, on_progress=None):
    """file: a path or an uploaded file. Returns the number of chunks stored."""
    kind, pages = extract_pages(file, name)
    ids, docs, metas = [], [], []
    for num, text in pages:
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{name}-{kind}{num}-c{i}")
            docs.append(chunk)
            metas.append({"source": name, "page": num, "kind": kind})

    total = len(docs)
    if total == 0:
        return 0
    for start in range(0, total, BATCH):
        end = start + BATCH
        collection.upsert(
            ids=ids[start:end],
            documents=docs[start:end],
            embeddings=embed(docs[start:end]),
            metadatas=metas[start:end],
        )
        if on_progress:
            on_progress(min(end, total) / total)
    return total


if __name__ == "__main__":
    files = [
        p for p in Path("docs").iterdir()
        if p.suffix.lower().lstrip(".") in SUPPORTED
    ]
    if not files:
        print("No supported files found in the docs folder.")
    for f in files:
        n = ingest_file(f, f.name)
        print(f"{f.name}: {n} chunks")
    print("Done. Total chunks stored:", collection.count())