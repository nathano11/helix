from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import unittest

from qwen_learning.meta_scout import decision, bucket
from qwen_learning.workflow import Workflow
from qwen_learning.tower_draft import draft, measure, train

def job(lo,hi):
    return {"kind":"bounded_integer_minimization","problem":{"objective":"sum_squared_distance","targets":[3,8,13]},
            "domain":{"x_min":lo,"x_max":hi},"budget":{"max_evaluations":100000,"timeout_ms":2000},
            "verify":"independent_integer_enumeration"}

class MetaScoutTests(unittest.TestCase):
    def test_scope_decisions(self):
        self.assertEqual(decision(0,0,0.,0.,0.,False),"baseline")
        self.assertEqual(decision(1,0,.01,0.,0.,False),"baseline")
        self.assertEqual(decision(1,0,1.,0.,0.,False),"scout")
        self.assertEqual(decision(4,3,1.,3.,15.,True),"reuse")
        self.assertEqual(decision(4,3,1.,.1,15.,True),"baseline")
        self.assertEqual(decision(4,3,1.,3.,15.,False),"baseline")
        self.assertEqual(decision(32,3,.01,0.,30.,False),"scout")

    def test_persistent_scope_and_no_learning_opt_out(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            j=job(-10,20)
            out=Workflow(p).run_job(j,learn=False,meta=True,_persist=False)
            self.assertEqual(out["receipt"]["candidate"],{"x":8,"objective":50})
            self.assertFalse((p/"meta-v1.sqlite3").exists())
            for _ in range(2):
                out=Workflow(p).run_job(j,meta=True,_persist=False)
                self.assertTrue(out["meta_learning"]["exact_checker_required"])
                self.assertEqual(out["receipt"]["candidate"],{"x":8,"objective":50})
            with closing(sqlite3.connect(p/"meta-v1.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT key,n FROM meta").fetchone(),(bucket(j),2))

class TowerDraftTests(unittest.TestCase):
    def test_parity_repeat_and_bounded_rejection(self):
        self.assertEqual(draft([1,2]*10,(8,4,2,1)),(1,2,1,2))
        self.assertEqual(measure([1,2]*10,[1,2,2,7],(8,4,2,1))["accepted"],2)
        with self.assertRaises(ValueError): draft([True])
        with self.assertRaises(ValueError): draft([1,2],[3])

    def test_fit_does_not_need_eval_data(self):
        order=train([([1,2]*9,[1,2]*4)])
        self.assertEqual(set(order),{1,2,4,8})


