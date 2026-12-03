"""
Maps a chunk's relative .mdx path, frontmatter, and section heading to its clickable Docusaurus URL.

Follows Docusaurus' own routing rules so links open the right page:
  - the docs folder of a portal is the site root (docs: { path, routeBasePath: '/' })
  - numeric prefixes are dropped              01-intro.mdx            -> intro
  - frontmatter `slug` wins                   absolute (/x) or relative to the page's folder
  - frontmatter `id` replaces the file name   a1b2c3.mdx (id: pricing) -> pricing
  - category index pages are the folder       pricing/pricing.mdx, pricing/index.mdx, pricing/README.mdx -> pricing
"""

from __future__ import annotations

import re
from pathlib import Path

from app.config import settings

_SLUG_STRIP_RE = re.compile(r"[^\w\s-]")
_SLUG_SPACE_RE = re.compile(r"[\s_-]+")
_NUMBER_PREFIX_RE = re.compile(r"^\d+\s*[-_.]+\s*(?=[^-_.\s])")


def slugify_heading(heading: str) -> str:
    """Convert a Markdown heading into a Docusaurus/GitHub-style anchor slug."""
    if not heading:
        return ""
    leaf = heading.split(" > ")[-1].strip().lower()
    cleaned = _SLUG_STRIP_RE.sub("", leaf)
    return _SLUG_SPACE_RE.sub("-", cleaned).strip("-")


def _strip_number_prefix(segment: str) -> str:
    return _NUMBER_PREFIX_RE.sub("", segment)


def docs_route(
    portal: str,
    relative_path: str,
    frontmatter: dict | None = None,
    folder: str | None = None,
) -> str:
    """The page's route inside the portal's Docusaurus site, e.g. "/dashboard/pricing" ("/" for the home page)."""
    frontmatter = frontmatter or {}
    parts = list(Path(relative_path).parts)

    # 1. Strip the portal folder (e.g. client-documentation/)
    top_level = {portal.lower(), (folder or "").lower()} - {""}
    if len(parts) > 1 and parts[0].lower() in top_level:
        parts = parts[1:]

    # 2. Strip the docs root of the site (e.g. user-guide/), never the file itself
    root_parts = [p for p in settings.PORTAL_DOCS_ROOTS.get(portal, "").split("/") if p]
    if root_parts and len(parts) > len(root_parts) and [p.lower() for p in parts[:len(root_parts)]] == [r.lower() for r in root_parts]:
        parts = parts[len(root_parts):]

    directories = [_strip_number_prefix(p) for p in parts[:-1]]
    stem = _strip_number_prefix(Path(parts[-1]).stem) if parts else ""

    slug = str(frontmatter.get("slug", "") or "").strip()
    if slug:
        route = slug.strip("/") if slug.startswith("/") else "/".join(directories + [slug.strip("/")])
    else:
        index_names = {"index", "readme"}
        if directories:
            index_names.add(directories[-1].lower())
        if stem.lower() in index_names:
            route = "/".join(directories)  # category index page = the folder itself
        else:
            doc_id = str(frontmatter.get("id", "") or "").strip()
            route = "/".join(directories + [doc_id or stem])
    return "/" + route.strip("/")


def build_docusaurus_url(
    portal: str,
    relative_path: str,
    section: str = "",
    frontmatter: dict | None = None,
    folder: str | None = None,
) -> str:
    """
    Example (public portal, docs root "user-guide", BASE_URL empty):
      relative_path="govcon360-system-documentation/user-guide/dashboard/pricing/pricing.mdx", section="Plans"
      -> "/dashboard/pricing#plans"
    """
    base_url = settings.PORTAL_BASE_URLS.get(portal, "").rstrip("/")
    route = docs_route(portal, relative_path, frontmatter, folder)
    full_url = f"{base_url}{route}" if route != "/" else (base_url or "/")
    anchor = slugify_heading(section)
    return f"{full_url}#{anchor}" if anchor else full_url
