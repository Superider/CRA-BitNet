"""Exact census over packed CRA5 codes, aligned to the activation coordinate."""
from collections import defaultdict
import json
import re
import sys

import numpy as np

from convert import CRA5, directory
from run import BUILD, COMPRESSED_SHA, DEFAULT, check_model

FAMILY = dict(ffn_gate="gate_up", ffn_up="gate_up", attn_q="qkv", attn_k="qkv", attn_v="qkv")


def matrices():
    with DEFAULT.open("rb") as f:
        header, entries = directory(f)
        for pos, kind, offset, dims in entries:
            if kind != CRA5:
                continue
            end = pos-8*len(dims)-4
            name = re.search(rb"blk\.(\d+)\.(\w+)\.weight$", header[end-64:end])
            layer, op = int(name[1]), name[2].decode()
            k, m = dims
            n = (k+4)//5
            f.seek(len(header)+offset)
            codes = np.fromfile(f, dtype="u1", count=m*n).reshape(m,n)
            assert codes.max() <= 242 and m%32 == 0
            yield layer, op, codes


def patterns(a, width):
    n = a.shape[1]//width
    packed = a[:, :n*width].reshape(len(a), n, width)
    keys = packed[:,:,0].astype([None, "u1", "u2", "u4"][width])
    for j in range(1,width):
        keys *= 243
        keys += packed[:,:,j]
    return np.ascontiguousarray(keys.T)


def counts(keys, rows):
    # Independent segments per input offset. Include a final short row block.
    total = 0
    for start in range(0, keys.shape[1], rows):
        block = np.sort(keys[:,start:start+rows], axis=1)
        total += len(block) + np.count_nonzero(block[:,1:] != block[:,:-1])
    return int(total)


def census(a, pooled):
    out = []
    for w in (1,2,3):
        keys = patterns(a,w)
        sign = np.minimum(keys, 243**w-1-keys)
        for block in ([len(a)] if pooled else [32,256,len(a)]):
            raw, folded = counts(keys,block), counts(sign,block)
            assert 0 < folded <= raw <= keys.size
            out.append(dict(width=w, block=block, instances=keys.size, raw=raw, folded=folded,
                            tail=a.size-w*keys.size))
    return out


def check(rng, a):
    # Independent signed INT16 table entries bounded by 5*128 per code.
    table = rng.integers(-640,641,size=(a.shape[1],121),dtype=np.int32)
    table = np.column_stack([table, np.zeros(len(table),dtype=np.int32), -table[:,::-1]])
    ref = table[np.arange(len(table)),a].sum(1,dtype=np.int32)
    for w in (2,3):
        keys = patterns(a,w)
        acc = np.zeros(len(a),dtype=np.int32)
        for i,row in enumerate(keys):
            neg = 243**w-1-row
            unique, inv = np.unique(np.minimum(row,neg),return_inverse=True)
            values = np.zeros(len(unique),dtype=np.int32)
            for j in range(w):
                values += table[w*i+j, (unique//243**(w-1-j))%243]
            assert abs(values).max() <= w*640
            acc += np.where(row<=neg,values[inv],-values[inv])
        for j in range(len(keys)*w,len(table)):
            acc += table[j,a[:,j]]
        np.testing.assert_array_equal(ref,acc)


def main(run):
    check_model(DEFAULT,COMPRESSED_SHA)
    folder = BUILD / run
    rng = np.random.default_rng(3102)
    # Controls include an incomplete row block, sign inversion and an odd tail.
    test = rng.integers(0,243,size=(35,11),dtype=np.uint8)
    test[1] = 242-test[0]
    test[2] = test[0]
    check(rng,test)
    for rec in census(test,False):
        w,b = rec["width"],rec["block"]
        patterns_ref = [(i//b,j,tuple(map(int,row[j:j+w]))) for i,row in enumerate(test)
                        for j in range(0,len(row)-w+1,w)]
        assert rec["raw"] == len(set(patterns_ref))
        assert rec["folded"] == len({(i,j,min(t,tuple(242-v for v in t))) for i,j,t in patterns_ref})

    projections, pools = {}, {}
    shared = defaultdict(list)
    checked = 0
    for layer, op, a in matrices():
        name = f"{layer}.{op}"
        assert name not in projections
        projections[name] = census(a,False)
        check(rng,a)
        checked += 2*len(a)
        if op in FAMILY:
            key = f"{layer}.{FAMILY[op]}"
            shared[key].append(a)
            if len(shared[key]) == (2 if FAMILY[op]=="gate_up" else 3):
                pools[key] = census(np.vstack(shared.pop(key)),True)
        if len(projections)%35 == 0:
            print(len(projections),flush=True)
    assert len(projections)==210 and len(pools)==60 and not shared
    result = dict(model=COMPRESSED_SHA, seed=3102, checked=checked, numpy=np.__version__,
                  projections=projections, pools=pools)
    with (folder/"census.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
