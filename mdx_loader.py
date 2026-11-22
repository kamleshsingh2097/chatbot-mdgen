"""
Reads the documentation produced by the MDX generator and turns it into chunks.

Expected input layout (this is what the MDX generator / Docusaurus project produces):

    docusaurus/
      docs/
        admin/    index.mdx, getting-started/signing-in.mdx, developer-docs/apis/...
        client/   ...
        public/   ...
      static/
        img/admin/*.png, img/client/*.png, img/public/*.png

    * The first folder under docs/ is the PORTAL (admin / client / public).
    * The folders between the portal and the file are the CATEGORY.
    * A document is identified by its path relative to docs/, for example
      "admin/getting-started/signing-in.mdx". The portal is part of the name because
      different portals contain pages with the same file name (reset-password.mdx).

This module only reads and splits text. It never embeds or indexes anything.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

from logger_config import get_logger

logger = get_logger(__name__)

DOC_EXTENSIONS = (".mdx", ".md")
# A section with fewer words than this is merged into the section before it, so we do not
# create tiny chunks out of headings such as "### GET /users" that only have one line of text.
MIN_SECTION_WORDS = 25

FRONTMATTER_RE = re.compile(r"^\ufeff?---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\(\s*([^)\s]+)[^)]*\)")
LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*```(\w*)")
TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
WORD_RE = re.compile(r"\S+\s*")  # a word plus the whitespace after it (keeps newlines inside chunks)


@dataclass
class LoadedDoc:
    name: str  # path relative to docs/, forward slashes
    portal: str
    category: str
    title: str
    description: str
    images: list[str]  # image paths exactly as written in the MDX, e.g. "/img/admin/login.png"
    chunks: list[dict]  # [{"text": ..., "section": ...}, ...]
    content_hash: str
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Front matter
# ---------------------------------------------------------------------------
def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Tiny front-matter reader (the generator only writes flat `key: "value"` lines)."""
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line or line[:1] in (" ", "\t", "#"):
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        if value[:1] == '"' and value[-1:] == '"' and len(value) >= 2:
            try:
                value = json.loads(value)
            except ValueError:
                value = value[1:-1]
        elif value[:1] == "'" and value[-1:] == "'" and len(value) >= 2:
            value = value[1:-1]
        meta[key.strip()] = value
    return meta, text[match.end():]


# ---------------------------------------------------------------------------
# MDX -> plain text
# ---------------------------------------------------------------------------
def _clean_inline(line: str) -> str:
    line = IMAGE_RE.sub("", line)
    line = LINK_RE.sub(r"\1", line)  # [Dashboard](./dashboard.mdx) -> Dashboard
    line = re.sub(r"\*\*|__", "", line)  # bold markers
    line = line.replace("`", "")
    line = re.sub(r"<[^>\n]+>", " ", line)  # stray html / jsx tags
    line = line.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    line = re.sub(r"\\([{}<>\[\]])", r"\1", line)  # the generator escapes { } < in prose
    return line.strip()


def _split_sections(body: str) -> list[tuple[str, str]]:
    """
    Walk the body line by line and return [(section_path, text), ...].

    * headings start a new section; section_path is the breadcrumb, e.g. "Endpoints > GET /users"
    * mermaid diagrams are dropped (they are drawing syntax, not prose)
    * other code blocks are kept as text (JSON examples can answer questions) but the ``` lines are removed
    * table rows become "cell; cell; cell" and the |---| separator rows are removed
    * ::: admonition marker lines are removed
    """
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_path = ""

    def flush() -> None:
        text = "\n".join(line for line in current_lines if line.strip()).strip()
        if text:
            sections.append((current_path, text))
        current_lines.clear()

    in_fence = False
    skip_fence = False
    for raw in body.splitlines():
        fence = FENCE_RE.match(raw)
        if fence:
            if not in_fence:
                in_fence = True
                skip_fence = fence.group(1).lower() == "mermaid"
            else:
                in_fence = False
                skip_fence = False
            continue
        if in_fence:
            if not skip_fence and raw.strip():
                current_lines.append(raw.strip())
            continue

        heading = HEADING_RE.match(raw)
        if heading:
            flush()
            level = len(heading.group(1))
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, _clean_inline(heading.group(2))))
            current_path = " > ".join(text for _, text in heading_stack if text)
            continue

        stripped = raw.strip()
        if not stripped or stripped.startswith(":::") or TABLE_SEP_RE.match(raw):
            continue
        if stripped.startswith("|"):
            cells = [_clean_inline(c) for c in stripped.strip("|").split("|")]
            stripped = "; ".join(c for c in cells if c)
            if stripped:
                current_lines.append(stripped)
            continue
        cleaned = _clean_inline(stripped)
        if cleaned:
            current_lines.append(cleaned)

    flush()
    return sections


def _word_windows(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Sliding word windows. Consecutive windows share `overlap` words; no pure-overlap tail chunk."""
    tokens = WORD_RE.findall(text)
    if len(tokens) <= chunk_size:
        return ["".join(tokens).strip()] if tokens else []
    step = max(1, chunk_size - overlap)
    out: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        out.append("".join(tokens[start:end]).strip())
        if end >= len(tokens):
            break
        start += step
    return out


def build_chunks(sections: list[tuple[str, str]], chunk_size: int, overlap: int) -> list[dict]:
    # 1) merge very small sections into the previous one
    merged: list[list[str]] = []
    for path, text in sections:
        if merged and len(text.split()) < MIN_SECTION_WORDS:
            leaf = path.split(" > ")[-1] if path else ""
            merged[-1][1] += "\n" + (f"{leaf}: " if leaf else "") + text
        else:
            merged.append([path, text])
    # 2) cut every section into word windows
    chunks: list[dict] = []
    for path, text in merged:
        for window in _word_windows(text, chunk_size, overlap):
            chunks.append({"text": window, "section": path})
    return chunks


# ---------------------------------------------------------------------------
# One document / a whole docs folder
# ---------------------------------------------------------------------------
def _prettify(stem: str) -> str:
    return stem.replace("-", " ").replace("_", " ").strip().title() or "Untitled"


def parse_document(
    name: str,
    raw_text: str,
    chunk_size: int,
    overlap: int,
    portal: str | None = None,
) -> LoadedDoc:
    """
    name   : path relative to docs/ ("admin/getting-started/signing-in.mdx") or just a file name.
    portal : only used when `name` has no folder (e.g. a file uploaded through POST /documents).
    """
    parts = Path(name).parts
    if len(parts) > 1:
        doc_portal = parts[0].lower()
        category = "/".join(parts[1:-1])
    else:
        doc_portal = (portal or "").strip().lower()
        category = ""

    meta, body = parse_frontmatter(raw_text)
    images = list(dict.fromkeys(IMAGE_RE.findall(body)))
    sections = _split_sections(body)

    title = meta.get("title") or ""
    if not title:
        h1 = re.search(r"^#\s+(.+)$", body, flags=re.MULTILINE)
        title = _clean_inline(h1.group(1)) if h1 else _prettify(Path(name).stem)

    digest = hashlib.sha256(f"{chunk_size}|{overlap}|{MIN_SECTION_WORDS}|{doc_portal}|".encode() + raw_text.encode("utf-8")).hexdigest()
    return LoadedDoc(
        name=Path(name).as_posix(),
        portal=doc_portal,
        category=category,
        title=title,
        description=meta.get("description", ""),
        images=images,
        chunks=build_chunks(sections, chunk_size, overlap),
        content_hash=digest,
        meta=meta,
    )


def load_docs_folder(docs_root: Path, chunk_size: int, overlap: int) -> dict[str, LoadedDoc]:
    """Scan docs/<portal>/**.mdx and return {relative_path: LoadedDoc}. Unreadable files are skipped."""
    docs: dict[str, LoadedDoc] = {}
    docs_root = Path(docs_root)
    if not docs_root.is_dir():
        return docs
    for path in sorted(docs_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in DOC_EXTENSIONS:
            continue
        rel = path.relative_to(docs_root)
        if len(rel.parts) < 2 or any(p.startswith((".", "_")) for p in rel.parts):
            continue  # needs a portal folder; ignore hidden / _partial files
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Skipping unreadable doc %s: %s", path, exc)
            continue
        doc = parse_document(rel.as_posix(), raw, chunk_size, overlap)
        if doc.chunks:
            docs[doc.name] = doc
        else:
            logger.info("Skipping %s: no text content", doc.name)
    return docs


# ---------------------------------------------------------------------------
# Images in docusaurus/static
# ---------------------------------------------------------------------------
def resolve_image_urls(images: list[str], static_root: Path | None, mount: str = "/static") -> list[str]:
    """
    MDX says  ![Login](/img/admin/login.png)  which lives in  docusaurus/static/img/admin/login.png.
    The chatbot serves that folder under `mount`, so the URL it returns is  /static/img/admin/login.png.
    Images whose file is missing are dropped. External http(s) images are returned unchanged.
    """
    urls: list[str] = []
    root = Path(static_root).resolve() if static_root else None
    for src in images:
        if src.startswith(("http://", "https://")):
            urls.append(src)
            continue
        if not src.startswith("/") or root is None:
            continue
        candidate = (root / unquote(src).lstrip("/")).resolve()
        if root in candidate.parents and candidate.is_file():
            urls.append(mount.rstrip("/") + src)
    return urls
