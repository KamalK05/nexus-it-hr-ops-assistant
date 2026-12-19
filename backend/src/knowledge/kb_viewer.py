"""Small local viewer and route helper for `data/kb_docs` markdown files."""

from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from src.config.config import settings


def list_kb_markdown_files(docs_dir: Path = settings.kb_docs_dir) -> list[Path]:
    """Returns sorted Markdown files under ``docs_dir``.

    Role: Knowledge Base File Enumerator
    Workflow:
        - Returns a sorted list of all Markdown policy and troubleshooting runbooks in `data/kb_docs/`.
    """
    if not docs_dir.exists():
        return []
    return sorted(docs_dir.rglob("*.md"))


def build_kb_viewer_url(
    local_path: str,
    docs_dir: Path = settings.kb_docs_dir,
    viewer_base_url: str | None = None,
) -> str | None:
    """Builds a local viewer URL (e.g. `?kb_doc=...#anchor` or a configured viewer URL).

    Role: Streamlit Query-Param Document Link Builder
    Workflow:
        - Translates local document paths into relative `?kb_doc=<file>#<anchor>` links handled natively by the Streamlit KB Viewer expander.
    """
    raw = (local_path or "").strip()
    if not raw:
        return None

    anchor = ""
    file_part = raw
    if "#" in raw:
        file_part, anchor_raw = raw.split("#", 1)
        anchor = anchor_raw.strip().lstrip("#")

    resolved_docs = docs_dir.resolve()
    candidate = Path(file_part)
    if candidate.is_absolute():
        try:
            rel_path = candidate.resolve().relative_to(resolved_docs).as_posix()
        except ValueError:
            rel_path = candidate.name
    else:
        rel_path = candidate.as_posix().lstrip("./")
        if rel_path.startswith(f"{docs_dir.as_posix().strip('./')}/"):
            rel_path = rel_path[len(docs_dir.as_posix().strip("./")) + 1 :]

    if not rel_path:
        return None

    base = (viewer_base_url or getattr(settings, "kb_viewer_base_url", "") or "").strip()
    frag = f"#{anchor}" if anchor else ""

    if base:
        clean_base = base.rstrip("/")
        sep = "&" if "?" in clean_base else "?"
        return f"{clean_base}{sep}kb_doc={quote(rel_path, safe='/')}{frag}"

    query = urlencode({"kb_doc": rel_path})
    return f"?{query}{frag}"


def read_kb_document(rel_or_abs_path: str, docs_dir: Path = settings.kb_docs_dir) -> dict[str, Any]:
    """Safely resolves and reads a Markdown document inside ``docs_dir``.

    Role: Path-Traversal-Safe KB Document Reader
    Workflow:
        - Resolves requested Markdown paths and verifies `relative_to(resolved_docs)` to block directory traversal outside `data/kb_docs/`.
    """
    resolved_docs = docs_dir.resolve()
    clean_input = (rel_or_abs_path or "").strip().split("#", 1)[0]
    if not clean_input:
        return {"found": False, "error": "Empty document path.", "content": "", "rel_path": ""}

    candidate = Path(clean_input)
    target = candidate.resolve() if candidate.is_absolute() else (resolved_docs / clean_input).resolve()

    try:
        rel = target.relative_to(resolved_docs).as_posix()
    except ValueError:
        return {"found": False, "error": "Access outside KB docs directory is not allowed.", "content": "", "rel_path": ""}

    if not target.exists() or not target.is_file() or target.suffix.lower() != ".md":
        return {"found": False, "error": f"KB document not found: {rel}", "content": "", "rel_path": rel}

    return {
        "found": True,
        "rel_path": rel,
        "file_name": target.name,
        "title": target.stem.replace("_", " ").title(),
        "content": target.read_text(encoding="utf-8"),
    }
