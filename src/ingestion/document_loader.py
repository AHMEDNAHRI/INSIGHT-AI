from pathlib import Path

import pymupdf
from docx import Document
from docx.table import Table


def table_rows(rows, title):
    if len(rows) < 2:
        return []
    headers = rows[0]
    return [title + " | " + " | ".join(
        f"{key or 'Column ' + str(i)}: {value}" for i, (key, value)
        in enumerate(zip(headers, row), 1) if value) for row in rows[1:]]


def page_text(page):
    text = page.get_text("text").strip()
    if not page.get_drawings():
        return text
    try:
        tables = page.find_tables().tables
        for table in tables:
            # Reading cells geometrically avoids misplaced thousands separators.
            rows = [[(" ".join(page.get_textbox(cell).split()) if cell else "")
                     for cell in row.cells] for row in table.rows]
            if not rows or len(rows[0]) < 2:
                continue
            raw = "\n".join(value for row in rows for value in row if value)
            before, sep, after = text.partition(raw)
            title = before.splitlines()[-1] if sep and before.strip() else "Table"
            structured = "\n".join(table_rows(rows, title))
            if structured:
                text = before + structured + after if sep else text + "\n" + structured
    except (ValueError, RuntimeError, IndexError):
        pass  # Keep the original text layer for irregular grids.
    return text


def load_pdf(file_path):
    """Extract text from a PDF, preserving page numbers."""
    pages = []

    with pymupdf.open(file_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page_text(page)

            if text:
                pages.append({
                    "source": Path(file_path).name,
                    "page": page_number,
                    "text": text,
                })

    return pages


def load_docx(file_path):
    """Extract paragraphs from a Word document."""
    document = Document(file_path)

    parts = []
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            rows = [[cell.text.strip() for cell in row.cells] for row in block.rows]
            parts.extend(table_rows(rows, parts[-1] if parts else "Table"))
        elif block.text.strip():
            parts.append(block.text.strip())
    text = "\n".join(parts)
    return [{
        "source": Path(file_path).name,
        "page": None,
        "text": text,
    }] if text else []


def load_txt(file_path):
    """Extract text from a TXT file."""
    text = Path(file_path).read_text(
        encoding="utf-8-sig"
    ).strip()

    return [{
        "source": Path(file_path).name,
        "page": None,
        "text": text,
    }] if text else []


def load_document(file_path):
    """Select the appropriate loader by file extension."""
    file_path = Path(file_path)

    loaders = {
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".txt": load_txt,
    }

    extension = file_path.suffix.lower()

    if extension not in loaders:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    return loaders[extension](file_path)
