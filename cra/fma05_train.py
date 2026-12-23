"""Causal content-dependent keys for the FMA-04 fast-weight matrix."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from fma04_data import D,F,L,sha
from fma04_train import batch,load,mv,outer,softmax

BASE = 1+(L+1)*F
SIZE = BASE+L+4*F


def initial(seed):
    p = np.random.default_rng(seed).normal(0,.003,SIZE).astype("f")
    p[0] = -2
    return p


def salience(z,w):
    s = z @ w[:F]
    s[:,1:] += z[:,:-1] @ w[F:]
    return s


def backward(z,ds):
    return np.concatenate([np.einsum("bt,btf->f",ds,z),np.einsum("bt,btf->f",ds[:,1:],z[:,:-1])])


def step(p,x,c,data,grad=True):
    h,q,y = data
    b,t = h.shape
    w = p[1:BASE].reshape(L+1,F)
    z,v = x[h],c[h]
    strength = salience(z,p[BASE+L:-2*F])
    # The last score stays at zero. It represents a zero vector.
    scores = np.zeros((b,t,L+1),dtype=p.dtype)
    scores[:,:,:L] = -1e6
    a = np.full((b,t),p[0],dtype=p.dtype)
    for i in range(min(L+1,t)):
        a[:,i:] += z[:,:t-i] @ w[i]
        if i:
            scores[:,i:,i-1] = strength[:,:t-i]+p[BASE+i-1]
    att = softmax(scores)
    k = np.zeros((b,t,D),dtype=p.dtype)
    for i in range(1,min(L+1,t)):
        k[:,i:] += att[:,i:,i-1,None]*v[:,:t-i]
    g = (h>=0)/(1+np.exp(-np.clip(a,-60,60)))
    qs = np.where(q>=0,salience(x[q],p[-2*F:]),p.dtype.type(-1e6))
    u = softmax(np.pad(qs,((0,0),(0,1))))[:,:-1]
    r = (u[:,None,:] @ c[q])[:,0]
    m = np.zeros((b,D,D),dtype=p.dtype)
    if grad:
        tape = np.empty((t,b,D,D),dtype=p.dtype)
        err = np.empty_like(k)
    for j in range(t):
        e = v[:,j]-mv(m,k[:,j])
        if grad:
            tape[j],err[:,j] = m,e
        m += outer(g[:,j,None]*e,k[:,j])
    pred = mv(m,r)
    if not grad:
        return pred
    diff = pred-c[y]*(y>=0)[:,None]
    loss = (diff**2).sum()/(2*b)
    dp = np.zeros_like(p)
    dr = mv(m.transpose(0,2,1),diff/b)
    du = mv(c[q],dr)
    dq = u*(du-(u*du).sum(1,keepdims=True))
    dp[-2*F:] = backward(x[q],dq)
    dm = outer(diff/b,r)
    dk = np.zeros_like(k)
    da = np.zeros_like(a)
    for j in reversed(range(t)):
        e = err[:,j]
        f = mv(dm,k[:,j])
        da[:,j] = (e*f).sum(1)*g[:,j]*(1-g[:,j])
        dk[:,j] = g[:,j,None]*(mv(dm.transpose(0,2,1),e)-mv(tape[j].transpose(0,2,1),f))
        dm -= outer(g[:,j,None]*f,k[:,j])
    dp[0] = da.sum()
    dw = dp[1:BASE].reshape(L+1,F)
    ds = np.zeros_like(strength)
    shared = (dk*k).sum(2)
    for i in range(min(L+1,t)):
        dw[i] = np.einsum("bt,btf->f",da[:,i:],z[:,:t-i])
        if i:
            d = att[:,i:,i-1]*((dk[:,i:]*v[:,:t-i]).sum(2)-shared[:,i:])
            dp[BASE+i-1] = d.sum()
            ds[:,:t-i] += d
    dp[BASE+L:-2*F] = backward(z,ds)
    return float(loss),dp


def check_gradient():
    rng = np.random.default_rng(15)
    x = rng.normal(size=(24,F))
    c = rng.normal(size=(24,D))/8
    p = initial(2).astype(float)
    data = batch([dict(h=list(range(n)),q=[2,7,9],y=5 if n==13 else -1) for n in [13,18]])
    _,dp = step(p,x,c,data)
    errors = []
    for i in [0,4,138,440,965,BASE,BASE+6,BASE+L,BASE+L+F+22,-2*F,-1,-10]:
        delta = np.zeros_like(p)
        delta[i] = 1e-5
        numerical = (step(p+delta,x,c,data)[0]-step(p-delta,x,c,data)[0])/2e-5
        errors.append(abs(numerical-dp[i]))
    if max(errors)>1e-7:
        raise ValueError(errors)
    return max(errors)


def train(root,seed,steps):
    begin = time.perf_counter()
    out = root/str(seed)
    out.mkdir()
    x,c,rows = load(root)
    train_rows = [r for r in rows if r["split"]=="train"]
    held = [r for r in rows if r["split"]=="held"]
    rng = np.random.default_rng(seed)
    p = initial(seed)
    p.tofile(out/"initial.bin")
    m,s = np.zeros_like(p),np.zeros_like(p)
    losses = []
    gradient = check_gradient()
    for i in range(1,steps+1):
        ix = rng.choice(len(train_rows),24,replace=False)
        loss,dp = step(p,x,c,batch([train_rows[j] for j in ix]))
        if not np.isfinite(loss):
            raise ValueError("Diverged")
        m = .9*m+.1*dp
        s = .999*s+.001*dp**2
        lr = .003 if i<=steps*3//4 else .0006
        p -= lr*(m/(1-.9**i))/(np.sqrt(s/(1-.999**i))+1e-8)
        losses.append(loss)
        if i%200==0:
            print(seed,i,round(float(np.mean(losses[-200:])),6),flush=True)
    p.tofile(out/"trained.bin")
    result = dict(seed=seed,steps=steps,gradient_error=gradient,loss=losses,
                  parameters=SIZE,sha256=sha(out/"trained.bin"))
    for arm in ["initial","trained","no_content"]:
        param = np.fromfile(out/("initial.bin" if arm=="initial" else "trained.bin"),dtype="<f4")
        if arm=="no_content":
            param[BASE+L:-2*F] = 0
        pred = step(param,x,c,batch(held),False)
        answer = (pred@c.T).argmax(axis=1)
        result[arm] = answer.tolist()
        result[arm+"_correct"] = sum(int(r["y"]==a) for r,a in zip(held,answer))
    result["seconds"] = time.perf_counter()-begin
    (out/"train.json").write_text(json.dumps(result,indent=2)+"\n")
    print(seed,result["initial_correct"],result["trained_correct"],result["no_content_correct"],result["seconds"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("seed",type=int)
    parser.add_argument("--steps",type=int,default=1600)
    a = parser.parse_args()
    train(a.root,a.seed,a.steps)
