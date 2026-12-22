"""Regression tests for the paired context diagnostic."""
import unittest

from fma_cases import QUESTIONS
from fma_score import grade, paired, probe, summarize


def mark(text,i):
    return grade(text.encode().hex(),QUESTIONS[i])


class FocusTests(unittest.TestCase):
    def test_number_and_equation(self):
        self.assertTrue(mark(" 23 ms",1)["correct"])
        self.assertTrue(mark(" 81 ms",1)["decoy"])
        self.assertFalse(mark(" -23 ms",1)["correct"])
        self.assertIsNone(mark(" no number",1)["first"])
        result = mark(" 23 + 1 = 24",2)
        self.assertFalse(result["correct"])
        self.assertTrue(result["equation"])
        self.assertFalse(mark("23 + 1 = ",2)["equation"])
        self.assertFalse(mark("24 + 1 = 24",2)["equation"])

    def test_pairing(self):
        a = dict(ids="10",index=0,q_tokens=20,**mark("73",0))
        b = dict(ids="11",index=0,q_tokens=20,**mark("75",0))
        self.assertEqual(paired([a,b],[b,a]),dict(n=2,same_ids=0,same_first=0,lost=1,gained=1))
        with self.assertRaises(ValueError):
            paired([a],[dict(b,index=1)])

    def test_missing_and_limits(self):
        meta = dict(engine="test",kind="test",steps=8,capacity=256)
        a = probe("PROBE short 93 0 18 5.2 - 128001",meta,QUESTIONS)
        self.assertIsNone(a["first"])
        with self.assertRaises(ValueError):
            probe("PROBE short 240 0 18 5.2 - 128001",meta,QUESTIONS)

    def test_conditional_application(self):
        part = [dict(stage="short",index=i,engine="test",kind="test",depth=90,q_tokens=17,
                     ms=1,ids="1",**mark(str(q[3]),i)) for i,q in enumerate(QUESTIONS)]
        part[1].update(mark("missing",1))
        s = next(summarize(part))
        self.assertEqual((s["read"],s["apply"],s["apply_given_read"],s["missing"]),(7,8,7,1))


if __name__=="__main__":
    unittest.main()
