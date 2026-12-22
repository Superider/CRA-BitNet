"""Build a deterministic, untrained BitNet graph for shape regression. Local use only."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

from convert import SOURCE_SHA, directory, number, sha, skip, convert
from run import check_model


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def synthetic(source, out):
    check_model(source, SOURCE_SHA)
    # Borrow tokenizer metadata only. Generate all weights locally.
    with source.open("rb") as f:
        f.seek(16)
        metadata = []
        for _ in range(number(f, "Q")):
            start = f.tell()
            key = f.read(number(f, "Q")).decode()
            skip(f, number(f, "I"))
            end = f.tell()
            if key.startswith("tokenizer."):
                f.seek(start)
                metadata.append(f.read(end-start))
    arch = "bitnet-b1.58"
    for key, value in (("general.architecture",arch),("general.name","CRA synthetic regression")):
        metadata.append(string(key)+struct.pack("<I",8)+string(value))
    for key, value in {"block_count":2, "context_length":512, "embedding_length":384,
                       "feed_forward_length":896, "attention.head_count":3, "attention.head_count_kv":1,
                       "rope.dimension_count":128}.items():
        metadata.append(string(arch+"."+key)+struct.pack("<II",4,value))
    metadata.append(string(arch+".attention.layer_norm_rms_epsilon")+struct.pack("<If",6,1e-5))
    rng = np.random.default_rng(3105)
    entries, data = [], bytearray()

    def add(name, dims, kind, payload):
        entries.append(string(name)+struct.pack("<I",len(dims))+struct.pack("<"+"Q"*len(dims),*dims)
                       +struct.pack("<IQ",kind,len(data)))
        data.extend(payload)
        data.extend(bytes(-len(data)%32))

    # Vocabulary size is taken from the donor token embeddings.
    with source.open("rb") as f:
        info = {}
        _, tensors = directory(f, info)
    vocab = tensors[info["names"].index("token_embd.weight")][3][1]
    embedding = rng.standard_normal((vocab,384),dtype=np.float32)
    embedding *= 0.02
    add("token_embd.weight",(384,vocab),1,embedding.astype("<f2").tobytes())
    for layer in range(2):
        prefix = f"blk.{layer}."
        for name,k in (("attn_norm",384),("attn_sub_norm",384),("ffn_norm",384),("ffn_sub_norm",896)):
            add(prefix+name+".weight",(k,),0,np.ones(k,dtype="<f4").tobytes())
        for op,k,m in (("attn_q",384,384),("attn_k",384,128),("attn_v",384,128),
                       ("attn_output",384,384),("ffn_up",384,896),("ffn_gate",384,896),("ffn_down",896,384)):
            planes = rng.integers(0,3,(4,k*m//4),dtype=np.uint8)
            packed = sum(planes[i] << (6-2*i) for i in range(4))
            add(prefix+op+".weight",(k,m),36,packed.tobytes()+struct.pack("<f",0.04)+bytes(28))
    add("output_norm.weight",(384,),0,np.ones(384,dtype="<f4").tobytes())
    hdr = struct.pack("<4sIQQ",b"GGUF",3,len(entries),len(metadata))+b"".join(metadata+entries)
    with out.open("xb") as f:
        f.write(hdr)
        f.write(bytes(-len(hdr)%32))
        f.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    path = args.folder/"synthetic.gguf"
    synthetic(args.source,path)
    result = convert(path,path.with_suffix(".cra5"),sha(path))
    print(json.dumps(result,indent=2))
