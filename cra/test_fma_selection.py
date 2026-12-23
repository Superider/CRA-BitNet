import unittest

from fma_selection_score import validate_pick
from fma_selection_cases import stimulus3, OLD
import json


class TestSelector(unittest.TestCase):
    def test_old_history_has_no_markers(self):
        for name in ("buried","late"):
            data = stimulus3(name+"-auto")[2].decode().splitlines()
            mode,n,*ids = data[0].split()
            self.assertEqual(mode,"ids")
            self.assertEqual(int(n),1536)
            self.assertEqual(list(map(int,ids)),json.loads((OLD/"histories.json").read_text())[name])
            self.assertEqual(len(data),11)

    def test_new_histories_paired(self):
        for name in ("ports","pressure"):
            self.assertEqual(stimulus3(name+"-auto")[2],stimulus3(name+"-full")[2])

    def test_selection_bounds(self):
        validate_pick([0,2,3],4)
        for seq in ([],[1],[0,-1],[0,3,1],[0,2,2],[0,200],list(range(193))):
            with self.assertRaises(ValueError):
                validate_pick(seq,200)
