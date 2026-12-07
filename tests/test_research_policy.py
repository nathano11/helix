import json
from contextlib import closing
import tempfile
import unittest
from unittest import mock

import numpy as np

from qwen_learning.research import LENSES, ResearchCycle
from qwen_learning.research_policy import byte_features, fit, preferred, residual_tsqr


def paired_questions():
    """Two observably distinct text families with opposite useful lenses."""
    notes = []
    for i in range(80):
        numeric = i % 2 == 0
        pair = (i // 2) % 3
        prefix = "1602 1745 1890 1930 2000 " if numeric else "When did artists begin weaving tapestries "
        notes.append({"routing_context": prefix + str(i),
                      "arms": [{"lens": LENSES[pair * 2], "cited": numeric},
                               {"lens": LENSES[pair * 2 + 1], "cited": not numeric}]})
    return notes


class ResearchPolicyTests(unittest.TestCase):
    def test_byte_vector_matches_pinned_homonculus_encoder(self):
        # Produced by UnlimitedByteTree(seed=0)'s table and
        # encode_raw_bytes_to_tokens + extract_byte_token_features.
        expected = [-0.03252310852447791, -0.03526189661074974, 0.044162957891133184,
                    -0.01985621362547073, 0.1122903115371448, 0.03560424512153373,
                    0.04553235193426909, 0.1513180417665183, 3.1780538303479458,
                    0.4961252037344991, 0.6828644501278772, 0.18193235640821043,
                    0.24188948306595365, 0, 0, 0, 0.9565217391304348]
        np.testing.assert_allclose(byte_features("夏夜の天文学 🪐"), expected, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(byte_features(""), np.zeros(17))

    def test_sharded_tsqr_matches_dense_reference_on_collinear_data(self):
        rng = np.random.default_rng(1207)
        structured = rng.normal(size=(57, 5))
        structured[:, 2] = structured[:, 1] + 1e-14
        hidden = np.tanh(rng.normal(size=(57, 7)))
        y = rng.normal(size=(57, 2))
        base, residual = residual_tsqr(structured, hidden, y)
        dense = np.linalg.lstsq(structured, y, rcond=1e-12)[0]
        augmented = np.vstack([hidden, np.sqrt(.01) * np.eye(hidden.shape[1])])
        target = np.vstack([y - structured @ dense, np.zeros((7, 2))])
        dense_residual = np.linalg.lstsq(augmented, target, rcond=1e-12)[0]
        np.testing.assert_allclose(base, dense, atol=1e-12)
        np.testing.assert_allclose(residual, dense_residual, atol=1e-12)

    def test_holdout_gates_contextual_lead_and_preserves_exploration(self):
        notes = paired_questions()
        model = json.loads(json.dumps(fit(notes, LENSES)))
        report = model["report"]
        self.assertTrue(report["adopted"])
        self.assertEqual(report["train_cycles"], 72)
        self.assertEqual(report["holdout_cycles"], 8)
        self.assertEqual(report["candidate_cited_picks"], 8)
        self.assertEqual(report["baseline_cited_picks"], 4)
        self.assertLess(report["candidate_brier"], report["baseline_brier"])
        for n in notes[-2:]:
            ranked = preferred(model, LENSES, n["routing_context"], list(LENSES))
            self.assertEqual(len(set(ranked)), 2)
            self.assertEqual(LENSES.index(ranked[0]) % 2, int("artists" in n["routing_context"]))
        for n in notes[-8:]:
            for arm in n["arms"]:
                arm["cited"] = not arm["cited"]
        rejected = fit(notes, LENSES)
        self.assertFalse(rejected["report"]["adopted"])
        self.assertEqual(preferred(rejected, LENSES, "hi", list(LENSES)), list(LENSES[:2]))

    def test_service_router_consumes_and_reloads_heldout_notebook_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = ResearchCycle(directory, None)
            notes = paired_questions()
            with closing(engine._database()) as db, db:
                db.executemany("INSERT INTO notes(question_key,document) VALUES(?,?)",
                               [(str(i), json.dumps(note)) for i, note in enumerate(notes)])
            context = notes[-1]["routing_context"]
            lenses, report = engine._route(context, len(notes))
            self.assertTrue(report["adopted"])
            self.assertEqual(LENSES.index(lenses[0]) % 2, 1)
            self.assertNotEqual(lenses[0], lenses[1])
            with mock.patch("qwen_learning.research_policy.fit", side_effect=AssertionError):
                restored = ResearchCycle(directory, None)
                self.assertEqual(restored._route(context, len(notes)), (lenses, report))
