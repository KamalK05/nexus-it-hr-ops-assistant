"""Document I/O utilities for reading, writing, and diffing .txt, .md, and .docx files."""

import difflib
import re
from pathlib import Path

SUPPORTED_EXTENSIONS = {".txt", ".md", ".docx"}


def read_document_text(file_path: Path) -> str:
    """Extracts plain text from .txt, .md, or .docx files."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    if ext in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8", errors="replace")

    try:
        import docx
    except ImportError as exc:
        raise RuntimeError(
            "python-docx is required to process .docx files. Install it with: pip install python-docx"
        ) from exc

    document = docx.Document(str(file_path))
    blocks: list[str] = []
    for para in document.paragraphs:
        if para.text.strip():
            blocks.append(para.text)
    for table in document.tables:
        for row in table.rows:
            row_vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_vals:
                blocks.append(" | ".join(row_vals))
    return "\n\n".join(blocks)


def _strip_inline_markdown(text: str) -> str:
    """Removes inline Markdown bold/code wrappers for clean plain-text DOCX runs."""
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    return cleaned


def write_polished_document(
    source_path: Path,
    output_path: Path,
    polished_text: str,
) -> Path:
    """Writes polished text back to .txt, .md, or .docx while preserving .docx paragraph styles when possible."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = source_path.suffix.lower()

    if ext in {".txt", ".md"}:
        output_path.write_text(polished_text, encoding="utf-8")
        return output_path

    try:
        import docx
    except ImportError as exc:
        raise RuntimeError(
            "python-docx is required to write .docx files. Install it with: pip install python-docx"
        ) from exc

    doc = docx.Document(str(source_path))
    new_paragraphs = [p.strip() for p in polished_text.split("\n\n") if p.strip()]
    non_empty_paras = [p for p in doc.paragraphs if p.text.strip()]

    if len(non_empty_paras) == len(new_paragraphs) and non_empty_paras and not doc.tables:
        for orig_p, updated_txt in zip(non_empty_paras, new_paragraphs):
            clean_line = re.sub(r"^#{1,3}\s+", "", updated_txt)
            orig_p.text = _strip_inline_markdown(clean_line)
        doc.save(str(output_path))
        return output_path

    clean_doc = docx.Document()
    for block in new_paragraphs:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) > 1 and all(ln.startswith(("- ", "* ")) or re.match(r"^\d+\.\s+", ln) for ln in lines):
            for ln in lines:
                if ln.startswith(("- ", "* ")):
                    clean_doc.add_paragraph(_strip_inline_markdown(ln[2:].strip()), style="List Bullet")
                else:
                    item_txt = re.sub(r"^\d+\.\s+", "", ln)
                    clean_doc.add_paragraph(_strip_inline_markdown(item_txt), style="List Number")
        elif block.startswith("# "):
            clean_doc.add_heading(_strip_inline_markdown(block[2:].strip()), level=1)
        elif block.startswith("## "):
            clean_doc.add_heading(_strip_inline_markdown(block[3:].strip()), level=2)
        elif block.startswith("### "):
            clean_doc.add_heading(_strip_inline_markdown(block[4:].strip()), level=3)
        elif block.startswith(("- ", "* ")):
            clean_doc.add_paragraph(_strip_inline_markdown(block[2:].strip()), style="List Bullet")
        else:
            clean_doc.add_paragraph(_strip_inline_markdown(block))
    clean_doc.save(str(output_path))
    return output_path


def compute_diff_summary(original_text: str, polished_text: str, max_items: int = 30) -> list[dict[str, str]]:
    """Computes structured before/after sentence or paragraph diffs for UI display."""
    orig_lines = [ln.strip() for ln in original_text.splitlines() if ln.strip()]
    new_lines = [ln.strip() for ln in polished_text.splitlines() if ln.strip()]

    matcher = difflib.SequenceMatcher(None, orig_lines, new_lines)
    changes: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        before = " ".join(orig_lines[i1:i2]) or "(added)"
        after = " ".join(new_lines[j1:j2]) or "(removed)"
        changes.append({"type": tag, "before": before, "after": after})
        if len(changes) >= max_items:
            break
    return changes
