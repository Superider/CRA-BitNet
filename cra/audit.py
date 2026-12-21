"""Simulate a merge in a disposable bare repository. Reads committed Git objects only."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("peer", type=Path)
    p.add_argument("--cra", default="v0.1.0")
    p.add_argument("--pma", default="HEAD")
    a = p.parse_args()
    left = git(ROOT, "rev-parse", "--verify", "--end-of-options", a.cra+"^{commit}")
    right = git(a.peer, "rev-parse", "--verify", "--end-of-options", a.pma+"^{commit}")
    with tempfile.TemporaryDirectory() as tmp:
        git(tmp, "init", "-q", "--bare")
        objects = [git(r, "rev-parse", "--path-format=absolute", "--git-path", "objects")
                   for r in (ROOT, a.peer)]
        os.environ["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = os.pathsep.join(objects)
        base = git(tmp, "merge-base", left, right)
        print("CRA", left, "PMA", right, "base", base, sep="\n")
        def changed(rev):
            return set(git(tmp, "diff", "--no-renames", "--name-only", base, rev).splitlines())
        common = sorted(changed(left) & changed(right))
        print("Changed on both sides", len(common))
        for path in common:
            same = git(tmp, "ls-tree", left, "--", path) == git(tmp, "ls-tree", right, "--", path)
            print("identical" if same else "different", path)
        result = subprocess.run(["git", "-C", tmp, "merge-tree", "--write-tree", "--name-only",
                                 "--no-messages", left, right], capture_output=True, text=True)
        if result.returncode not in (0, 1):
            raise RuntimeError(result.stderr)
        print("Conflicts", *result.stdout.splitlines()[1:], sep="\n")
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
