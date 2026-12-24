"""FLYMAP. Offline directed contact reader and structural controls. No download."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,io,json,random
import numpy as np

NAMES=(("PFG_hDeltaK_mat.csv",5535,"39ff10644f8e96c82460d304816a81c2"),
       ("hDeltaK_PFG_mat.csv",5239,"a18a3239e4db9b7ba3a80c767c77a74e"))
ORDER="c21fcaff157c1e45b437a58a9a9a0007a12d106afaea0f53255112b3e6fdf3e5"
ARMS=("measured","switch","readdress","return")
MODES=ARMS+("sham",)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def parse(raw,src,dst):
    """Columns are senders. Use ID order, never the file's row order."""
    rows=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    assert rows and len(rows[0])>=5
    if not rows[0][0].strip().isdigit():
        assert "id" in rows[0][0].lower() and "id" in rows[0][2].lower()
        assert "weight" in rows[0][4].lower()
        rows=rows[1:]
    assert rows and len(set(src+dst))==len(src+dst)
    a={u:j for j,u in enumerate(src)}
    b={v:j for j,v in enumerate(dst)}
    counts=np.zeros((len(dst),len(src)),np.int64)
    seen=set()
    for row in rows:
        assert len(row)==5
        u,v,w=[int(row[k]) for k in (0,2,4)]
        assert u in a and v in b and w>0 and (u,v) not in seen
        seen.add((u,v))
        counts[b[v],a[u]]=w
    assert np.count_nonzero(counts)==len(rows)
    return counts


def trim(ab,ba):
    assert ab.shape==(31,18) and ba.shape==(18,31)
    assert min(ab.min(),ba.min())>=0
    return (ab[:-1].copy(),ba[:,:-1].copy()),(int(ab[-1].sum()),int(ba[:,-1].sum()))


def load(source):
    """Private input only. Identity checks always precede parsing or training."""
    first,second=json.loads((source/"order.json").read_bytes())
    assert len(first)==18 and len(second)==31 and all(type(u)is int for u in first+second)
    assert digest(json.dumps([first,second],separators=(",",":")).encode())==ORDER
    tables=[]
    evidence=[]
    for (file,size,expected),left,right in zip(NAMES,(first,second),(second,first)):
        raw=(source/file).read_bytes()
        assert len(raw)==size and hashlib.md5(raw,usedforsecurity=False).hexdigest()==expected
        tables.append(parse(raw,left,right))
        evidence.append(digest(raw))
    pair,removed=trim(*tables)
    return pair,dict(order=ORDER,tables=evidence,removed=removed)


def switch(m,rng):
    """Markov switches confined to one positive multiplicity level at a time."""
    pools=defaultdict(list)
    z=m.copy()
    for r,c in np.argwhere(m>0):pools[int(m[r,c])].append((int(r),int(c)))
    changes=0
    for w in sorted(pools):
        cells=pools[w]
        if len(cells)<2:continue
        for _ in range(32*len(cells)):
            i,j=rng.sample(range(len(cells)),2)
            (r,c),(s,d)=cells[i],cells[j]
            assert z[r,c]==z[s,d]==w
            if z[r,d] or z[s,c]:continue
            z[r,d]=z[s,c]=w
            z[r,c]=z[s,d]=0
            cells[i],cells[j]=(r,d),(s,c)
            changes+=1
    for dim in (0,1):
        assert np.array_equal(np.sort(m,axis=dim),np.sort(z,axis=dim))
    return z,changes


def permutation(n,rng):
    k=list(range(n))
    while True:
        rng.shuffle(k)
        if all(j!=v for j,v in enumerate(k)):return np.asarray(k)


def describe(ref,q,moves):
    assert ref.sum()==q.sum()>0 and q.dtype==np.int64
    norm=normalize(q)
    before=normalize(ref)
    return dict(n=int(q.sum()),edges=int((q!=0).sum()),empty=int((q.sum(1)==0).sum()),
                lost=float(np.maximum(ref-q,0).sum()/ref.sum()),
                overlap=int(((q>0)&(ref>0)).sum()),moves=int(moves),
                send=float(np.abs(norm.sum(0)-before.sum(0)).max()),
                receive=float(np.abs(norm.sum(1)-before.sum(1)).max()),
                digest=digest(q.astype("<i8").tobytes()))


def normalize(q):
    w=q/q.sum(1,keepdims=True).clip(min=1)
    assert np.all(np.isfinite(w)) and np.allclose(w.sum(1),(q.sum(1)>0).astype(float))
    return w


def controls(pair,seed,arm):
    assert arm in MODES and seed in (1,2,3)
    out,back=pair
    assert out.shape==(30,18) and back.shape==(18,30)
    rng=random.Random(426439+17*seed)
    p,k=permutation(18,rng),permutation(30,rng)
    q,u=out,back
    a=b=0
    if arm=="switch":
        q,a=switch(out,rng)
        u,b=switch(back,rng)
    elif arm=="readdress":q,u=out[:,p],back[p,:]
    elif arm=="return":u=back[:,k]
    elif arm=="sham":q,u=out[k,:],back[:,k]
    report=[describe(out,q,a),describe(back,u,b)]
    return (normalize(q).astype(np.float32),normalize(u).astype(np.float32)),report


def fixture():
    left,right=list(range(18)),list(range(18,49))
    header="a.bodyId,a.type,b.bodyId,b.type,w.weight"
    cases=["0,x,18,y,3","3,x,20,y,6","0,x,20,y,2","4,x,48,y,1"]
    ab=parse(("\n".join([header]+cases[::-1])).encode(),left,right)
    ba=parse(b"18,y,2,x,4\n19,y,0,x,5\n48,y,5,x,9",right,left)
    assert ab[0,0]==3 and ab[2,3]==6 and ba[0,1]==5
    x,exc=trim(ab,ba)
    assert exc==(1,9) and np.array_equal(normalize(x[0])[2,[0,3]],[.25,.75])
    assert not normalize(x[1])[5].any()
    for bad in (cases[0],"99,x,18,y,1","1,x,18,y,-1","18,x,6,y,4","1,x,18,y,1.25"):
        try:parse(("\n".join(cases+[bad])).encode(),left,right)
        except (AssertionError,ValueError):pass
        else:raise ValueError("ignored malformed contact")
    rng=np.random.default_rng(175977)
    fake=tuple(rng.choice([0,0,0,0,1,2,3],size=s) for s in ((30,18),(18,30)))
    before=tuple(t.copy() for t in fake)
    for i in (1,2,3):
        original,_=controls(fake,i,"measured")
        for a in MODES:
            pair,receipt=controls(fake,i,a)
            assert receipt==controls(fake,i,a)[1]
            if a=="switch":assert all(v["lost"]>.15 and v["moves"]>0 for v in receipt)
            if a=="sham":
                q,u=pair
                assert np.allclose(u@q,original[1]@original[0],rtol=1e-6,atol=1e-7)
            if a=="return":assert np.array_equal(pair[0],original[0]) and not np.array_equal(pair[1],original[1])
    assert all(np.array_equal(u,v) for u,v in zip(before,fake))
    return "synthetic directed counts only"


if __name__=="__main__":
    import sys
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==1
    print("FLYMAP local fixture",fixture())
