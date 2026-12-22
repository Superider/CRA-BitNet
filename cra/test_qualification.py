from argparse import Namespace
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from qualify import ROOT
from score_qualification import score


class Qualification(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.native = ROOT/"v1/native"
        self.candidate = self.folder/"test"
        self.candidate.mkdir()
        for filename in ("run.json","answers.jsonl"):
            shutil.copyfile(self.native/filename,self.candidate/filename)
        self.args = Namespace(native=self.native,candidates=[self.candidate],output=self.folder/"out")

    def test_loss_not_hidden_by_gain(self):
        path = self.candidate/"answers.jsonl"
        records = [json.loads(s) for s in path.read_text().splitlines()]
        changes = {"M03":("400",0),"M05":("20",1)}
        with (self.candidate/"grades.csv").open("w",newline="") as f:
            w = csv.writer(f)
            w.writerow(["id","answer","correct","reason"])
            for record in records:
                if record["id"] in changes:
                    answer,grade = changes[record["id"]]
                    record.update(answer=answer,ids=[0],hex=answer.encode().hex())
                    w.writerow([record["id"],answer,grade,"synthetic control"])
        path.write_text("".join(json.dumps(row)+"\n" for row in records))
        with redirect_stdout(io.StringIO()):
            score(self.args)
        a,b = json.loads((self.args.output/"summary.json").read_text())
        self.assertEqual(a["correct"],b["correct"])
        math = b["domains"]["Mathematics"]
        self.assertEqual(math["native"]["lost"],["M03"])
        self.assertEqual(math["native"]["gained"],["M05"])
        self.assertEqual(math["previous"],math["native"])
        self.args.output = self.folder/"gated"
        self.args.gate = True
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit,"M03"):
            score(self.args)
        self.assertTrue((self.args.output/"summary.json").is_file())

    def test_ungraded_change(self):
        path = self.candidate/"answers.jsonl"
        path.write_text(path.read_text().replace("Tokyo.","Paris.",1))
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError,"G01"):
            score(self.args)

    def test_missing_response(self):
        path = self.candidate/"answers.jsonl"
        path.write_text("\n".join(path.read_text().splitlines()[:-1]))
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError,"missing responses"):
            score(self.args)
