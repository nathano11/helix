"""What the chat model reads back from two of its tools: a web page it
opened (agent.page_text / agent.browse) and HELIX's own manuals
(harness_doc). Both must return words a person would read, bounded, and the
manual reader must not be usable to read any other file.
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import agent, harness_tools

ROOT = Path(__file__).resolve().parents[1]

PAGE = """<!doctype html>
<html><head><title>  Tide
   tables </title>
<style>body { color: red } .x::after { content: "STYLE-TEXT" }</style>
<script>var hidden = "SCRIPT-TEXT"; document.write("<p>injected</p>");</script>
</head>
<body>
<header><a href="/home">Home</a> <a href="https://example.org/about">About</a></header>
<h1>High &amp; low   water</h1>
<p>First paragraph
   wraps over lines.</p>
<noscript>NOSCRIPT-TEXT</noscript>
<template><p>TEMPLATE-TEXT</p></template>
<svg><text>SVG-TEXT</text></svg>
<ul><li>Dover 11:42</li><li>Calais 12:07</li></ul>
<div>Caf&eacute; &lt;open&gt; &#169; 2026</div>
<a href="mailto:someone@example.org">Mail</a> <a href="javascript:alert(1)">Bad</a>
<a href="./next">Next</a> <a href="../up">Up</a> <a href='single-quoted'>Single</a>
</body></html>"""


class PageTextTests(unittest.TestCase):
    def test_only_the_words_a_person_would_read_survive(self):
        text = agent.page_text(PAGE)
        for hidden in ("STYLE-TEXT", "SCRIPT-TEXT", "NOSCRIPT-TEXT", "TEMPLATE-TEXT", "SVG-TEXT",
                       "color: red", "document.write", "<p>", "Tide tables"):
            with self.subTest(hidden=hidden):
                self.assertNotIn(hidden, text)
        lines = text.split("\n")
        self.assertIn("High & low water", lines)
        self.assertIn("First paragraph wraps over lines.", lines)
        self.assertIn("Dover 11:42", lines)
        self.assertIn("Calais 12:07", lines)
        self.assertIn("Café <open> © 2026", lines)
        self.assertNotIn("", lines)                       # no blank lines
        self.assertTrue(all(line == " ".join(line.split()) for line in lines))

    def test_line_breaks_in_running_text_are_spaces_but_preformatted_lines_stay(self):
        self.assertEqual(agent.page_text("<p>one\ntwo\r\nthree</p>"), "one two three")
        self.assertEqual(agent.page_text("<span>a\nb</span> <em>c\nd</em>"), "a b c d")
        self.assertEqual(agent.page_text("<pre>def f():\n    return 1\n</pre><p>after\nwards</p>"),
                         "def f():\nreturn 1\nafter wards")

    def test_text_is_bounded(self):
        markup = "<p>" + "word " * 10_000 + "</p>"
        self.assertEqual(len(agent.page_text(markup)), agent.MAX_PAGE_TEXT)
        self.assertEqual(len(agent.page_text(markup, limit=120)), 120)
        self.assertEqual(agent.page_text("<p>short</p>", limit=120), "short")

    def test_plain_text_and_empty_pages(self):
        self.assertEqual(agent.page_text("just words\n\n  on two   lines"), "just words\non two lines")
        self.assertEqual(agent.page_text(""), "")
        self.assertEqual(agent.page_text("<script>only()</script>"), "")

    def test_broken_markup_still_yields_what_could_be_read(self):
        for markup in ("<p>unclosed <b>bold", "<div><p>nested</div></p> tail", "< p >odd</ p >",
                       "<p>before</p><![weird[ <p>after</p>", "\x00<p>nul</p>", "<p>" + "<" * 500):
            with self.subTest(markup=markup[:30]):
                self.assertIsInstance(agent.page_text(markup), str)
        self.assertIn("unclosed bold", agent.page_text("<p>unclosed <b>bold"))

    def test_a_script_that_never_closes_hides_the_rest_rather_than_leaking_code(self):
        text = agent.page_text("<p>visible</p><script>var secret = 1; <p>not shown</p>")
        self.assertEqual(text, "visible")


class BrowseTests(unittest.TestCase):
    def page(self, body=PAGE, status=200, **extra):
        return {"status": status, "content_type": "text/html", "body": body, "truncated": False,
                "elapsed_ms": 12.5, **extra}

    def test_a_page_comes_back_as_title_text_and_links(self):
        with mock.patch.object(agent, "http_request", return_value=self.page()) as request:
            result = agent.browse("https://example.org/tides")
        request.assert_called_once_with("https://example.org/tides")
        self.assertEqual(set(result), {"status", "title", "text", "links", "elapsed_ms"})
        self.assertEqual((result["status"], result["title"], result["elapsed_ms"]), (200, "Tide tables", 12.5))
        self.assertIn("High & low water", result["text"])
        self.assertNotIn("SCRIPT-TEXT", result["text"])
        self.assertEqual(result["links"], ["/home", "https://example.org/about", "./next", "../up"])
        self.assertNotIn("body", result)                  # the raw markup is not handed to the model

    def test_links_are_bounded(self):
        body = "<html><body>" + "".join('<a href="/page%d">x</a>' % index for index in range(500)) + "</body></html>"
        with mock.patch.object(agent, "http_request", return_value=self.page(body)):
            result = agent.browse("https://example.org/")
        self.assertEqual(len(result["links"]), 64)
        long_link = '<a href="/' + "x" * 5000 + '">x</a>'
        with mock.patch.object(agent, "http_request", return_value=self.page(long_link)):
            self.assertLessEqual(len(agent.browse("https://example.org/")["links"][0]), 300)

    def test_pages_without_a_title_and_titles_with_attributes(self):
        with mock.patch.object(agent, "http_request", return_value=self.page("<p>no title here</p>")):
            self.assertEqual(agent.browse("https://example.org/")["title"], "")
        body = '<title data-x="1">Attributed\n title</title><p>x</p>'
        with mock.patch.object(agent, "http_request", return_value=self.page(body)):
            self.assertEqual(agent.browse("https://example.org/")["title"], "Attributed title")
        with mock.patch.object(agent, "http_request", return_value=self.page("<title>never closed <p>x</p>")):
            self.assertEqual(agent.browse("https://example.org/")["title"], "")
        with mock.patch.object(agent, "http_request",
                               return_value=self.page("<title>" + "t" * 900 + "</title>")):
            self.assertEqual(len(agent.browse("https://example.org/")["title"]), 200)

    def test_a_failed_fetch_is_passed_through_honestly(self):
        missing = {"status": 404, "error": "Not Found", "elapsed_ms": 3.0}
        with mock.patch.object(agent, "http_request", return_value=missing):
            self.assertEqual(agent.browse("https://example.org/missing"), missing)
        down = {"status": 0, "error": "connection refused", "elapsed_ms": 1.0}
        with mock.patch.object(agent, "http_request", return_value=down):
            self.assertEqual(agent.browse("https://example.org/"), down)

    def test_only_web_addresses_are_opened(self):
        for url in ("file:///etc/passwd", "ftp://example.org/x", "javascript:alert(1)", "example.org", "", None):
            with self.subTest(url=url), self.assertRaises(ValueError):
                agent.browse(url)


class ManualTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name) / "anywhere" / "state"
        self.state.mkdir(parents=True)

    def doc(self, name):
        return harness_tools.execute_harness_tool("harness_doc", {"name": name}, state_dir=self.state, memory=None)

    def test_the_manuals_are_found_wherever_the_state_folder_lives(self):
        for name in ("README.md", "API.md", "FEATURES.md"):
            with self.subTest(name=name):
                result = self.doc(name)
                self.assertEqual(result["name"], name)
                self.assertEqual(result["text"], (ROOT / name).read_text(encoding="utf-8",
                                                                         errors="replace")[:12000])
                self.assertTrue(result["text"].strip())

    def test_guides_can_be_asked_for_with_or_without_the_folder_name(self):
        expected = (ROOT / "docs" / "SETTINGS.md").read_text(encoding="utf-8", errors="replace")[:12000]
        self.assertEqual(self.doc("SETTINGS.md"), {"name": "SETTINGS.md", "text": expected})
        self.assertEqual(self.doc("docs/SETTINGS.md"), {"name": "SETTINGS.md", "text": expected})
        self.assertIn("text", self.doc("USERS.md"))

    def test_every_guide_in_the_docs_folder_is_readable(self):
        guides = sorted(path.name for path in (ROOT / "docs").glob("*.md"))
        self.assertIn("SETTINGS.md", guides)
        for name in guides:
            with self.subTest(name=name):
                result = self.doc(name)
                self.assertEqual(result.get("name"), name, result)
                self.assertLessEqual(len(result["text"]), 12000)

    def test_an_unknown_name_lists_what_can_be_read(self):
        result = self.doc("NOPE.md")
        self.assertEqual(result["error"], "unknown doc")
        self.assertIn("README.md", result["allowed"])
        self.assertIn("SETTINGS.md", result["allowed"])
        self.assertIn("error", self.doc(""))

    def test_it_cannot_be_used_to_read_any_other_file(self):
        (self.state / "users.json").write_text('{"users": []}', encoding="utf-8")
        outside = ["../README.md", "docs/../README.md", "docs/../../etc/passwd", "/etc/passwd", "..\\README.md",
                   "C:\\Windows\\win.ini", ".env", ".git/config", "docs/.hidden.md", "qwen_learning/service.py",
                   "users.json", "state/users.json", "pyproject.toml", "HANDOFF_2026-12-07.md",
                   "docs/docs/SETTINGS.md", "README.md/", "README.md\x00.png", "settings.md"]
        for name in outside:
            with self.subTest(name=name):
                result = self.doc(name)
                self.assertIn("error", result)
                self.assertNotIn("text", result)

    def test_a_guide_beside_another_checkout_is_also_found(self):
        # Installed layouts keep the state two levels below the checkout root.
        checkout = Path(self.state).parent.parent
        (checkout / "docs").mkdir()
        (checkout / "docs" / "LOCAL_NOTES.md").write_text("Notes for this site.\n", encoding="utf-8")
        self.assertEqual(self.doc("LOCAL_NOTES.md"), {"name": "LOCAL_NOTES.md", "text": "Notes for this site.\n"})

    def test_long_manuals_are_cut_to_a_readable_size(self):
        checkout = Path(self.state).parent.parent
        (checkout / "docs").mkdir()
        (checkout / "docs" / "LONG.md").write_text("line\n" * 10_000, encoding="utf-8")
        self.assertEqual(len(self.doc("LONG.md")["text"]), 12000)


if __name__ == "__main__":
    unittest.main()
