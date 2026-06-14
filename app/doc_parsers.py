from pathlib import Path
from typing import List


def parse_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def parse_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: List[str] = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return "\n\n".join(pages)


def parse_docx(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])


def parse_xlsx(path: Path) -> str:
    import pandas as pd

    xls = pd.ExcelFile(path)
    chunks: List[str] = []
    for sheet in xls.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet)
        chunks.append(f"[Sheet: {sheet}]\n" + df.fillna("").to_csv(index=False))
    return "\n\n".join(chunks)


def parse_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".txt":
        return parse_txt(path)
    if ext == ".pdf":
        return parse_pdf(path)
    if ext == ".docx":
        return parse_docx(path)
    if ext == ".xlsx":
        return parse_xlsx(path)
    raise ValueError(f"Unsupported file type: {ext}")
