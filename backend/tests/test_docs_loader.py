"""
Tests for the docs folder layout, Docusaurus-style links and chunk sizes.
Run from backend/:   python -m unittest discover -s tests -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config import settings
from app.retrieval.loader import MAX_CHUNK_CHARS, _pack_blocks, _split_oversized, load_portal_docs, parse_document, resolve_portal_folder
from app.retrieval.urls import build_docusaurus_url

TEXT = "This page explains the topic with enough words to be indexed properly. " * 4


def write(root, rel, title, heading="Overview", extra_frontmatter="", body=None):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    front = f'---\ntitle: "{title}"\n{extra_frontmatter}---\n'
    path.write_text(front + (body if body is not None else f"## {heading}\n{TEXT}"), encoding="utf-8")


class DocsLayoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "docs"
        write(self.root, "client-documentation/user-guide/users.mdx", "Users")
        write(self.root, "govcon360-system-documentation/user-guide/pricing.mdx", "Pricing")
        write(self.root, "admin-documentation/admin-user-guide/signing-in.mdx", "Signing in")
        write(self.root, "admin-documentation/developer-docs/apis/liferay-api/headless.mdx", "Headless API")
        write(self.root, "admin-documentation/developer-docs/technical/authentication/keycloak.mdx", "Keycloak SSO")
        (self.root / "admin-documentation/developer-docs/technical/_category_.json").write_text("{}")
        self.patches = [
            patch.dict(settings.PORTAL_DOCS_ROOTS, {"public": "user-guide", "client": "user-guide", "admin": ""}),
            patch.dict(settings.PORTAL_BASE_URLS, {"public": "", "client": "", "admin": ""}),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_each_portal_reads_only_its_own_folder(self):
        for portal, folder in (("client", "client-documentation"), ("public", "govcon360-system-documentation"), ("admin", "admin-documentation")):
            self.assertEqual(resolve_portal_folder(self.root, portal), folder)
            for name in load_portal_docs(self.root, portal, 160):
                self.assertTrue(name.startswith(folder + "/"), name)

    def test_nested_developer_docs_are_indexed(self):
        names = set(load_portal_docs(self.root, "admin", 160))
        self.assertIn("admin-documentation/developer-docs/apis/liferay-api/headless.mdx", names)
        self.assertIn("admin-documentation/developer-docs/technical/authentication/keycloak.mdx", names)
        self.assertEqual(len(names), 3)  # _category_.json is skipped

    def test_links_start_at_the_docusaurus_site_root(self):
        admin = load_portal_docs(self.root, "admin", 160)
        keycloak = admin["admin-documentation/developer-docs/technical/authentication/keycloak.mdx"]
        self.assertEqual(keycloak.category, "developer-docs/technical/authentication")
        self.assertTrue(keycloak.chunks[0]["url"].startswith("/developer-docs/technical/authentication/keycloak#"))

        public = load_portal_docs(self.root, "public", 160)
        pricing = public["govcon360-system-documentation/user-guide/pricing.mdx"]
        self.assertTrue(pricing.chunks[0]["url"].startswith("/pricing#"))  # "user-guide" is not part of the site URL

    def test_old_layout_still_works(self):
        legacy = Path(self.tmp.name) / "legacy"
        write(legacy, "client/getting-started/dashboard.mdx", "Dashboard")
        self.assertEqual(resolve_portal_folder(legacy, "client"), "client")
        docs = load_portal_docs(legacy, "client", 160)
        self.assertEqual(list(docs), ["client/getting-started/dashboard.mdx"])
        self.assertTrue(docs["client/getting-started/dashboard.mdx"].chunks[0]["url"].startswith("/getting-started/dashboard#"))


class LinkRuleTests(unittest.TestCase):
    """Same rules Docusaurus uses to build page URLs."""

    def setUp(self):
        self.patches = [
            patch.dict(settings.PORTAL_DOCS_ROOTS, {"public": "user-guide", "client": "user-guide", "admin": ""}),
            patch.dict(settings.PORTAL_BASE_URLS, {"public": "", "client": "", "admin": ""}),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def url(self, path, frontmatter=None, portal="client", folder="client-documentation", section=""):
        return build_docusaurus_url(portal, path, section, frontmatter, folder)

    def test_docs_root_is_removed(self):
        self.assertEqual(self.url("client-documentation/user-guide/dashboard/home.mdx"), "/dashboard/home")

    def test_admin_has_no_docs_root(self):
        self.assertEqual(
            self.url("admin-documentation/admin-user-guide/a/b.mdx", portal="admin", folder="admin-documentation"),
            "/admin-user-guide/a/b",
        )

    def test_folder_index_pages(self):
        for name in ("pricing", "index", "README"):
            self.assertEqual(self.url(f"client-documentation/user-guide/dashboard/pricing/{name}.mdx"), "/dashboard/pricing")
        # a page that merely sits in a folder is not an index
        self.assertEqual(self.url("client-documentation/user-guide/dashboard/pricing/plans.mdx"), "/dashboard/pricing/plans")

    def test_id_replaces_the_file_name(self):
        self.assertEqual(
            self.url("client-documentation/user-guide/a/9f3c2b.mdx", {"id": "reset-password"}), "/a/reset-password"
        )

    def test_slug_absolute_and_relative(self):
        self.assertEqual(self.url("client-documentation/user-guide/a/x.mdx", {"slug": "/welcome"}), "/welcome")
        self.assertEqual(self.url("client-documentation/user-guide/a/x.mdx", {"slug": "intro"}), "/a/intro")
        self.assertEqual(self.url("client-documentation/user-guide/home.mdx", {"slug": "/"}), "/")

    def test_number_prefixes_are_dropped(self):
        self.assertEqual(self.url("client-documentation/user-guide/01-start/02-install.mdx"), "/start/install")

    def test_section_anchor_and_base_url(self):
        self.assertEqual(self.url("client-documentation/user-guide/a/b.mdx", section="Add a User"), "/a/b#add-a-user")
        with patch.dict(settings.PORTAL_BASE_URLS, {"client": "/docs"}):
            self.assertEqual(self.url("client-documentation/user-guide/a/b.mdx"), "/docs/a/b")

    def test_content_hash_changes_with_link_rules(self):
        raw = "---\ntitle: T\n---\n## H\n" + TEXT
        first = parse_document("client-documentation/user-guide/a.mdx", raw, 160, portal="client").content_hash
        with patch.dict(settings.PORTAL_BASE_URLS, {"client": "/docs"}):
            second = parse_document("client-documentation/user-guide/a.mdx", raw, 160, portal="client").content_hash
        self.assertNotEqual(first, second)  # so a changed base URL re-indexes the pages with the new links


class ChunkSizeTests(unittest.TestCase):
    def test_huge_code_block_is_cut_into_valid_fenced_pieces(self):
        code = "```json\n" + "\n".join(f'  "field{i}": "value number {i} with some words",' for i in range(300)) + "\n```"
        pieces = _split_oversized(code, 320, MAX_CHUNK_CHARS)
        self.assertGreater(len(pieces), 1)
        for piece in pieces:
            self.assertTrue(piece.startswith("```json") and piece.rstrip().endswith("```"))
            self.assertLessEqual(len(piece), MAX_CHUNK_CHARS)

    def test_huge_table_repeats_its_header(self):
        table = "| Name | Value |\n| --- | --- |\n" + "\n".join(f"| row{i} | some value {i} |" for i in range(400))
        pieces = _split_oversized(table, 320, MAX_CHUNK_CHARS)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(p.startswith("| Name | Value |\n| --- | --- |") for p in pieces))

    def test_minified_single_line_is_cut_without_losing_text(self):
        line = "{" + ",".join(f'"k{i}":{i}' for i in range(3000)) + "}"
        pieces = _split_oversized(line, 320, MAX_CHUNK_CHARS)
        self.assertEqual("".join(pieces).replace(" ", ""), line)
        self.assertTrue(all(len(p) <= MAX_CHUNK_CHARS for p in pieces))

    def test_small_blocks_are_untouched_and_packed(self):
        self.assertEqual(_split_oversized("hello world", 320, MAX_CHUNK_CHARS), ["hello world"])
        chunks = _pack_blocks(["one two three"] * 5, 160)
        self.assertEqual(len(chunks), 1)

    def test_every_chunk_of_a_page_with_a_giant_block_is_small(self):
        giant = "```json\n" + "\n".join(f'  "k{i}": "v{i}",' for i in range(2000)) + "\n```"
        doc = parse_document("admin-documentation/x/api.mdx", f"---\ntitle: Api\n---\n## Spec\n{giant}", 160, portal="admin")
        self.assertGreater(len(doc.chunks), 5)
        self.assertTrue(all(len(c["text"]) <= MAX_CHUNK_CHARS + 50 for c in doc.chunks))


if __name__ == "__main__":
    unittest.main()
