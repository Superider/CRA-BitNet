"""Export unmodified bytes for standalone CRA5 kernel experiments."""
from pathlib import Path
import struct
import sys
from census_c1 import matrices
from run import DEFAULT, COMPRESSED_SHA, check_model


def export(path):
    check_model(DEFAULT, COMPRESSED_SHA)
    path.mkdir()
    with (path/"codes.bin").open("xb") as out:
        count = 0
        for layer, op, a in matrices():
            out.write(struct.pack("<ii", *a.shape))
            out.write(a.tobytes())
            count += 1
        assert count == 210


if __name__ == "__main__":
    export(Path(sys.argv[1]))
