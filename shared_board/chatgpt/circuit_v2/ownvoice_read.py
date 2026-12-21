"""OWNVOICE. Readout is for the examiner only. It never influences the circuit."""
import numpy as np

FIELDS=("post","gain","prior","cut","new","spelling","recent")
OPEN=16
RESERVE=8
TOTAL=OPEN+RESERVE
GUIDES=4
WIDTHS=(8,8,8,8,8,192,96)
CONDITIONS=("earlier","fresh")
RIDGE=1.
TOL=1.e-6


def decode(train,target,x):
    """Practice-only scaling and mean. Linear least squares with unpenalised intercept."""
    z=np.asarray(train,dtype=np.float64)
    tx=np.asarray(x,dtype=np.float64)
    labels=np.asarray(target)
    assert z.ndim==tx.ndim==2 and z.shape[1]==tx.shape[1]
    assert len(z)==len(labels)>0 and (labels>=0).all() and (labels<GUIDES).all()
    assert np.isfinite(z).all() and np.isfinite(tx).all()
    m=z.mean(0)
    d=z.std(0)
    d[d<1.e-10]=1.
    xx=(z-m)/d
    X=(tx-m)/d
    Y=np.eye(GUIDES)[labels]
    means=Y.mean(0)
    W=xx.T@np.linalg.solve(xx@xx.T+RIDGE*np.eye(len(xx)),Y-means)
    scores=X@W+means
    assert np.isfinite(scores).all()
    correct=scores.argmax(1)
    vals=np.sort(scores,axis=1)
    margin=vals[:,-1]-vals[:,-2]
    correct[margin<=TOL]=-1
    return correct,margin


def evaluate(rows,measures):
    assert len(rows)==TOTAL and all(x["j"]==j and x["parity"] for j,x in enumerate(rows))
    assert len(measures)==TOTAL
    points=[x for r in rows for x in r["alternatives"]]
    assert len(points)==TOTAL*6
    results=[]
    for field,width in zip(FIELDS,WIDTHS,strict=True):
        tests=np.array([p[field] for p in measures],dtype=np.float64)
        assert tests.shape==(TOTAL,6,width)
        for j,row in enumerate(rows):
            assert all(x["item"]==k for k,x in enumerate(row["alternatives"][:4]))
        only=tests[:OPEN,:GUIDES].reshape(-1,width)
        guesses,leads=decode(only,np.tile(np.arange(GUIDES),OPEN),tests.reshape(-1,width))
        assert len(guesses)==len(points)
        for pos,(item,pred,lead) in enumerate(zip(points,guesses,leads,strict=True)):
            j,k=divmod(pos,6)
            policy=rows[j]["role"]==0
            real=k>=GUIDES
            eligible=int(item["item"]>=0 and (not real or policy))
            hit=int(eligible and pred==item["item"])
            results.append(dict(j=j,trial=k,view=field,probe=int(not real),allowed=eligible,
              item=item["item"],prediction=int(pred),match=hit,margin=float(lead),
              group=CONDITIONS[int(j>=OPEN)],direct=eligible*item["continued"],
              proposal=item["continued"],verified=item["same"]))
    return results


def count(rows):
    assert len(rows)%6==0
    n=len(rows)//6
    given=[x for x in rows if x["probe"]]
    real=[x for x in rows if not x["probe"]]
    assert len(given)==4*n and len(real)==2*n
    diff=0
    both=0
    for j in range(n):
        a,b=real[2*j:2*j+2]
        assert a["trial"]==4 and b["trial"]==5 and a["j"]==b["j"]
        ok=a["allowed"]*b["allowed"]*int(a["item"]!=b["item"])
        diff+=ok
        both+=ok*a["match"]*b["match"]
    return dict(n=n,scripted=sum(x["match"] for x in given),free=sum(x["match"] for x in real),
      eligible=sum(x["allowed"] for x in real),pairs=diff,recovered=both,
      actual=sum(x["direct"] for x in real),hypothetical=sum(x["direct"] for x in given),
      ties=sum(int(x["prediction"]<0) for x in real),
      equal=sum(x["verified"] for x in rows))


def panel(rows):
    out=[]
    for g in CONDITIONS:
        table={k:count([r for r in rows if r["view"]==k and r["group"]==g]) for k in FIELDS}
        for k,m in table.items():
            gain=m["scripted"]-max(table[v]["scripted"] for v in ("prior","cut"))
            ok=int(g=="fresh" and k in ("post","gain") and m["scripted"]>=28 and
                    m["free"]>=12 and m["recovered"]>=2 and gain>=16 and m["equal"]==6*RESERVE)
            out.append(dict(group=g,view=k,**m,advantage=gain,qualifies=ok))
    return out
