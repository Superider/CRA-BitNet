"""Offline compatibility boundaries for alternate BitNet GGUFs."""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from convert import convert, directory, sha, validate_layout
from run import verified_environment


def string(s):
    return struct.pack("<Q",len(s))+s.encode()


def fixture(k=384, m=68, arch="bitnet", kind=36, name="alternate"):
    meta = b"".join(string(key)+struct.pack("<I",8)+string(value) for key,value in
                    [("general.name",name),("general.architecture",arch),("tokenizer.ggml.pre","test-pre"),
                     ("test.preserved","bitnet2b")])
    hdr = struct.pack("<4sIQQ",b"GGUF",3,1,4)+meta+string("blk.0.attn_q.weight")
    hdr += struct.pack("<IQQIQ",2,k,m,kind,0)
    return hdr+bytes(-len(hdr)%32)+bytes([85])*(k*m//4)+struct.pack("<f",0.5)+bytes(28)


class Alternate(unittest.TestCase):
    def test_convert(self):
        with TemporaryDirectory() as d:
            src, dst = Path(d)/"alt.gguf", Path(d)/"alt.cra5"
            for name in ("x","another bitnet "+"long"*20):
                src.write_bytes(fixture(name=name))
                with self.assertRaises(ValueError):
                    convert(src,dst)
                result = convert(src,dst,sha(src))
                with dst.open("rb") as f:
                    info = {}
                    hdr, entries = directory(f,info)
                    self.assertEqual(validate_layout(info,entries,dst.stat().st_size-len(hdr),True),1)
                    self.assertIn(b"bitnet2b",hdr)
                    self.assertEqual(f.read(),bytes([121])*(68*77)+struct.pack("<f",0.5)+bytes(28)+bytes(-(68*77)%32))
                env = verified_environment(dst,result["compressed_sha256"],False,0,0,0,64)
                self.assertEqual(env["CRA_EMBEDDED_TOKENIZER"],"1")
                self.assertEqual(env["CRA_DECODE_TILE"],"64")
                dst.unlink()

    def test_incompatible(self):
        with TemporaryDirectory() as d:
            src, dst = Path(d)/"alt.gguf", Path(d)/"alt.cra5"
            for payload in (fixture(k=127),fixture(m=65),fixture(arch="llama"),
                            fixture(kind=43),fixture()[:-1]):
                src.write_bytes(payload)
                with self.assertRaises(ValueError):
                    convert(src,dst,sha(src))
                self.assertFalse(dst.exists())
