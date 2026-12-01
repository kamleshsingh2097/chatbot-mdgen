"""
Tests for the docs folder layout:
  docs/client-documentation, docs/govcon360-system-documentation, docs/admin-documentation
Run from backend/:   python -m unittest discover -s tests -v
"""

import tempfile
import unittest
from pathlib import Path

from app.retrieval.loader import load_portal_docs, resolve_portal_folder

PAGE = "---\ntitle: \"{title}\"\n---\n## {heading}\n" + "This page explains the topic with enough words to be indexed properly. " * 4


def write(root, rel, title, heading="Overview"):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PAGE.format(title=title, heading=heading), encoding="utf-8")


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

    def tearDown(self):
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

    def test_source_links_use_the_folder_name(self):
        docs = load_portal_docs(self.root, "admin", 160)
        doc = docs["admin-documentation/developer-docs/technical/authentication/keycloak.mdx"]
        self.assertEqual(doc.category, "developer-docs/technical/authentication")
        self.assertTrue(doc.chunks[0]["url"].startswith("/admin-documentation/developer-docs/technical/authentication/keycloak"))

    def test_old_layout_still_works(self):
        legacy = Path(self.tmp.name) / "legacy"
        write(legacy, "client/getting-started/dashboard.mdx", "Dashboard")
        self.assertEqual(resolve_portal_folder(legacy, "client"), "client")
        docs = load_portal_docs(legacy, "client", 160)
        self.assertEqual(list(docs), ["client/getting-started/dashboard.mdx"])


if __name__ == "__main__":
    unittest.main()
