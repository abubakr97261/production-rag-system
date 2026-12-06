"""Document loaders: turn files of various formats into `Document`s with metadata."""
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from rag.models import Document

SUPPORTED = {".pdf", ".md", ".txt", ".html", ".htm"}


def load_file(path: str | Path) -> list[Document]:
    path = Path(path)
    ext = path.suffix.lower()
    base = {"source": path.name, "path": str(path)}

    if ext == ".pdf":
        reader = PdfReader(str(path))
        # One Document per page so citations can point to a page number.
        return [
            Document(text=page.extract_text() or "", metadata={**base, "page": i + 1})
            for i, page in enumerate(reader.pages)
            if (page.extract_text() or "").strip()
        ]
    if ext in {".html", ".htm"}:
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return [Document(text=soup.get_text("\n"), metadata=base)]
    if ext in {".md", ".txt"}:
        return [Document(text=path.read_text(encoding="utf-8", errors="ignore"), metadata=base)]
    raise ValueError(f"Unsupported file type: {ext}")


def load_directory(directory: str | Path) -> list[Document]:
    docs: list[Document] = []
    for p in sorted(Path(directory).rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            docs.extend(load_file(p))
    return docs
