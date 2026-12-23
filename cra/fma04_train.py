"""NumPy training of the fast-weight controller, with an explicit reverse scan."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from fma04_data import D,F,L,sha

SIZE = 1+(L+1)*F+L+F


def load(root):
    meta = json.loads((root/"data.json").read_text())
    if sha(root/"basis.bin")!=meta["basis"] or sha(root/"episodes.jsonl")!=meta["episodes"]:
        raise ValueError("Changed training inputs")
    a = np.fromfile(root/"basis.bin",dtype="<f4",offset=16)
    n = meta["vocab"]
    return a[:n*F].reshape(n,F),a[n*F:].reshape(n,D),[
        json.loads(l) for l in (root/"episodes.jsonl").read_text().splitlines()]


def initial(seed):
    p = np.random.default_rng(seed).normal(0,.003,SIZE).astype("f")
    p[0] = -2
    return p


def softmax(z):
    e = np.exp(z-z.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


def batch(rows):
    def pad(key):
        ids = np.full((len(rows),max(len(r[key]) for r in rows)),-1,dtype=np.int32)
        for i,r in enumerate(rows):
            ids[i,:len(r[key])] = r[key]
        return ids
    return pad("h"),pad("q"),np.array([r["y"] for r in rows])


def mv(a,b):
    return (a @ b[...,None])[...,0]


def outer(a,b):
    return a[:,:,None]*b[:,None,:]


def step(p,x,c,data,grad=True):
    h,q,y = data
    b,t = h.shape
    w = p[1:1+(L+1)*F].reshape(L+1,F)
    lag = softmax(p[-F-L:-F])
    z = x[h]
    v = c[h]
    a = np.full((b,t),p[0],dtype=p.dtype)
    k = np.zeros((b,t,D),dtype=p.dtype)
    for i in range(min(L+1,t)):
        a[:,i:] += z[:,:t-i] @ w[i]
        if i:
            k[:,i:] += lag[i-1]*v[:,:t-i]
    g = (h>=0)/(1+np.exp(-np.clip(a,-60,60)))
    u = softmax(np.where(q>=0,x[q] @ p[-F:],p.dtype.type(-1e6)))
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
    diff = pred-c[y]
    loss = (diff**2).sum()/(2*b)
    dp = np.zeros_like(p)
    dr = mv(m.transpose(0,2,1),diff/b)
    du = mv(c[q],dr)
    dq = u*(du-(u*du).sum(1,keepdims=True))
    dp[-F:] = dq.ravel() @ x[q].reshape(-1,F)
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
    dl = np.zeros_like(lag)
    dw = dp[1:1+(L+1)*F].reshape(L+1,F)
    for i in range(min(L+1,t)):
        dw[i] = np.einsum("bt,btf->f",da[:,i:],z[:,:t-i])
        if i:
            dl[i-1] = (dk[:,i:]*v[:,:t-i]).sum()
    dp[-F-L:-F] = lag*(dl-lag@dl)
    return float(loss),dp


def check_gradient():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(24,F))
    c = rng.normal(size=(24,D))/8
    p = initial(2).astype(float)
    data = batch([dict(h=list(range(n)),q=[2,7,9],y=5) for n in [13,18]])
    _,dp = step(p,x,c,data)
    errors = []
    for i in [0,4,138,440,965,-F-2,-F-L,-1,-10]:
        delta = np.zeros_like(p)
        delta[i] = 1e-5
        numerical = (step(p+delta,x,c,data)[0]-step(p-delta,x,c,data)[0])/2e-5
        errors.append(abs(numerical-dp[i]))
    if max(errors)>1e-7:
        raise ValueError(errors)
    return max(errors)


def train(root,seed,steps):
    varied = json.loads((root/"data.json").read_text()).get("schedule")=="varied"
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
    print("gradient",check_gradient(),flush=True)
    for i in range(1,steps+1):
        ix = rng.choice(len(train_rows),32,replace=False)
        loss,dp = step(p,x,c,batch([train_rows[j] for j in ix]))
        if not np.isfinite(loss):
            raise ValueError("Diverged")
        m = .9*m+.1*dp
        s = .999*s+.001*dp**2
        lr = .015 if i<=steps*3//4 else .003
        if varied:
            lr *= .2
        p -= lr*(m/(1-.9**i))/(np.sqrt(s/(1-.999**i))+1e-8)
        losses.append(loss)
        if i%100==0:
            print(seed,i,round(float(np.mean(losses[-100:])),5),flush=True)
    p.tofile(out/"trained.bin")
    result = dict(seed=seed,steps=steps,gradient_error=check_gradient(),loss=losses,
                  lag=softmax(p[-F-L:-F]).tolist(),parameters=SIZE,sha256=sha(out/"trained.bin"))
    for arm in ["initial","trained"]:
        param = np.fromfile(out/(arm+".bin"),dtype="<f4")
        pred = step(param,x,c,batch(held),False)
        answer = (pred@c.T).argmax(axis=1)
        result[arm] = answer.tolist()
        result[arm+"_correct"] = sum(int(r["y"]==a) for r,a in zip(held,answer))
    result["seconds"] = time.perf_counter()-begin
    (out/"train.json").write_text(json.dumps(result,indent=2)+"\n")
    print(seed,result["initial_correct"],result["trained_correct"],result["seconds"],result["lag"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("seed",type=int)
    parser.add_argument("--steps",type=int,default=600)
    a = parser.parse_args()
    train(a.root,a.seed,a.steps)
