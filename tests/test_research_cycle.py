import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import research


class TestResearchCycle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.plans = []
        self.findings = []
        self.approved = True
        self.citations = ["A1", "B1"]
        self.quote = "The museum dates the coastal mosaic to 410 CE."
        self.question = "When was the coastal mosaic made?"
        self.searched = []
        self.model_stop = False
        self.stop = threading.Event()
        self.loop = research.ResearchCycle(self.directory, self.chat, search_fn=self.search)

    def chat(self, messages, **kwargs):
        self.assertNotIn("tools", kwargs)
        job = json.loads(messages[1]["content"])
        system = messages[0]["content"]
        if system.endswith(research.PLAN):
            self.plans.append(job)
            answer = {"question": self.question, "queries": ["coastal mosaic museum", "coastal mosaic excavation"]}
        elif system.endswith(research.REVIEW):
            answer = {"approved": self.approved}
        elif system.endswith(research.READ):
            answer = {"evidence": [{"source": job["sources"][0]["id"], "quote": self.quote}]}
        else:
            self.assertTrue(system.endswith(research.CONSOLIDATE))
            self.findings.append(job)
            if self.model_stop:
                self.stop.set()
            answer = {"summary": "The museum assigns a date around 410 CE.",
                      "citations": self.citations, "follow_up": "Which excavations record the mosaic's layers?"}
        return {"choices": [{"message": {"content": json.dumps(answer)}}]}

    def search(self, query):
        self.searched.append(query)
        return {"status": 200, "results": [
            {"title": "Unusable citation", "url": "http://127.0.0.1/private", "snippet": "local-only content"},
            {"title": "Excavation " + query, "url": "https://archives.example.org/" + query.split()[-1],
             "snippet": "The museum dates the coastal mosaic to 410 CE."}]}

    def test_real_notebook_follow_up_and_breadth_survive_restart(self):
        first = self.loop.step()
        self.assertEqual({arm["lens"] for arm in first["arms"]}, set(research.LENSES[:2]))
        self.assertEqual(len(first["sources"]), 2)
        self.assertFalse(first["verified"])
        self.assertEqual({e["quote"] for e in first["evidence"]}, {self.quote})
        self.assertEqual(self.loop.recall("coastal mosaic"), [first])
        self.assertEqual(self.loop.recall("zeppelins"), [])
        restarted = research.ResearchCycle(self.directory, self.chat, search_fn=self.search)
        self.assertEqual(restarted.status(), {"completed_cycles": 1, "latest": first})
        self.question = "Where was the coastal mosaic excavated?"
        second = restarted.step()
        self.assertEqual(self.plans[-1]["suggestion"], first["follow_up"])
        self.assertEqual(second["related"], [first["id"]])
        self.assertIn(first["summary"], str(self.findings[-1]["previous_notes"]))
        self.assertTrue(set(a["lens"] for a in first["arms"]).isdisjoint(a["lens"] for a in second["arms"]))
        self.question = "How do astronomers date a star cluster?"
        restarted.step()
        self.assertEqual(self.plans[-1]["suggestion"], research.FIELDS[1])

    def test_no_external_search_after_denial(self):
        self.approved = False
        with self.assertRaisesRegex(ValueError, "outside"):
            self.loop.step("public research")
        self.assertEqual(self.searched, [])
        self.assertEqual(self.loop.status()["completed_cycles"], 0)

    def test_missing_and_invented_evidence_never_persist(self):
        self.citations = ["A16"]
        with self.assertRaisesRegex(ValueError, "lacks valid citations"):
            self.loop.step()
        self.quote = "This invented phrase did not appear in the original source"
        with self.assertRaisesRegex(ValueError, "no citable excerpts"):
            self.loop.step()
        self.assertEqual(self.loop.status()["completed_cycles"], 0)
        self.assertEqual(self.loop._lenses(), list(research.LENSES))

    def test_recall_is_read_only_and_unrelated_query_has_no_matches(self):
        self.assertEqual(research.recall_notes(self.directory / "missing", "coastal mosaic"), [])
        self.assertFalse((self.directory / "missing").exists())
        self.loop.step()
        files = sorted(self.directory.iterdir())
        before = self.loop.path.read_bytes()
        self.assertEqual(research.recall_notes(self.directory, "When was the movie filmed?"), [])
        self.assertEqual(research.recall_notes(self.directory, "mosaic")[0]["id"], 1)
        self.assertEqual(self.loop.path.read_bytes(), before)
        self.assertEqual(sorted(self.directory.iterdir()), files)

    def test_search_offline_is_reported_without_learning(self):
        self.loop.search_fn = lambda query: {"status": 503, "error": "offline"}
        with self.assertRaisesRegex(ValueError, "Search provider unavailable"):
            self.loop.step()
        self.assertEqual(self.loop.status()["completed_cycles"], 0)

    def test_shared_url_is_reviewed_once_and_both_queries_get_retrieval_credit(self):
        def search(query):
            return {"status": 200, "results": [{"url": "https://museum.example.org/paper#" + query.split()[-1],
                                                "snippet": self.quote, "title": "one page"}]}
        self.citations = ["A1"]
        self.loop.search_fn = search
        finding = self.loop.step()
        self.assertEqual(len(finding["sources"]), 1)
        self.assertEqual([a["snippets_reviewed"] for a in finding["arms"]], [1, 0])
        self.assertTrue(all(a["cited"] for a in finding["arms"]))

    def test_stop_during_synthesis_discards_pending_cycle(self):
        self.model_stop = True
        with self.assertRaises(InterruptedError):
            self.loop.step(cancelled=self.stop.is_set)
        self.assertEqual(self.loop.status()["completed_cycles"], 0)

    def test_service_search_uses_state_scoped_endpoint(self):
        self.loop.search_fn = None
        with (mock.patch.object(research.settings, "get", return_value="http://localhost:7777") as config,
              mock.patch.object(research.agent, "search", side_effect=lambda query, **kwargs: self.search(query)) as search):
            self.loop.step()
        self.assertEqual(config.call_args_list, [mock.call("searxng_url", self.directory)] * 2)
        self.assertEqual({c.kwargs["searxng_url"] for c in search.call_args_list}, {"http://localhost:7777"})
