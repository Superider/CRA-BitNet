import unittest
import numpy as np
from fma04_train import initial,check_gradient,step,batch,D,F
from fma04_varied import varied
from fma04_score import parse


class FastWeights(unittest.TestCase):
    def test_gradient(self):
        self.assertLess(check_gradient(),1e-7)

    def test_padding_and_clear(self):
        rng = np.random.default_rng(7)
        x,c = rng.normal(size=(32,F)),rng.normal(size=(32,D))/8
        a = dict(h=[1,2,3,4,5],q=[2,4],y=3)
        b = dict(h=list(range(17)),q=[1,5,8,11],y=4)
        p = initial(41)
        before = step(p,x,c,batch([a]),False)[0]
        after = step(p,x,c,batch([b,a,dict(a,h=[])]),False)
        np.testing.assert_allclose(before,after[1],atol=1e-7)
        np.testing.assert_array_equal(after[2],np.zeros(D))

    def test_schedule_truth(self):
        rng = np.random.default_rng(777)
        for i in range(64):
            r = varied(rng,["A","B","C","D"],"held",i)
            valid = [line for line in r["history"].splitlines() if line.split()[0] in ("Current","LIVE")
                     and line.split()[1]==r["key"]]
            self.assertEqual(int(valid[-1].split()[-1][:-1]),r["target"])

    def test_metric(self):
        task = dict(case="held",name="1",role="noise",h=[1],q=[2],steps=1,y=9)
        row = "ANSWER 2 9 8.5 9:3432"
        self.assertTrue(parse(row,task,"trained")["correct"])
        self.assertFalse(parse(row,dict(task,case="ports"),"trained")["correct"])
        with self.assertRaises(ValueError):
            parse(row,task,"disabled")
