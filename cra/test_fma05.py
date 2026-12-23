import unittest
import numpy as np
from fma05_data import generate, TRAIN, TEST, ASK, NEW_ASK
from fma05_train import check_gradient, batch, initial, step, D, F
from fma04_score import parse


class ContentMemory(unittest.TestCase):
    def test_reverse_scan(self):
        self.assertLess(check_gradient(),1e-7)

    def test_pad_and_empty(self):
        rng = np.random.default_rng(19)
        x,c = rng.normal(size=(32,F)),rng.normal(size=(32,D))/8
        a = dict(h=[1,2,3,4,5],q=[2,4],y=3)
        b = dict(h=list(range(17)),q=[1,5,8,11],y=-1)
        p = initial(41)
        before = step(p,x,c,batch([a]),False)[0]
        after = step(p,x,c,batch([b,a,dict(a,h=[])]),False)
        np.testing.assert_allclose(before,after[1],atol=1e-7)
        np.testing.assert_array_equal(after[2],np.zeros(D))

    def test_frozen_targets(self):
        self.assertFalse(set(TRAIN)&set(TEST) or set(ASK)&set(NEW_ASK))
        rng = np.random.default_rng(505)
        for split in ("held","train"):
            for i in range(80):
                r = generate(rng,["A","B","C","D"],split,i)
                if split=="train" and i%5==0:
                    self.assertIsNone(r["target"])
                else:
                    valid = [s for s in r["history"].splitlines() if s.split()[0] in ("Current","LIVE")
                             and s.split()[1]==r["key"]]
                    self.assertEqual(int(valid[-1].split()[-1][:-1]),r["target"])

    def test_shift_grade_is_token_id(self):
        task = dict(case="shifted",name="2",role="noise",h=[1],q=[2],steps=1,y=42)
        self.assertFalse(parse("ANSWER 2 9 1.5 9:3432",task,"trained")["correct"])
