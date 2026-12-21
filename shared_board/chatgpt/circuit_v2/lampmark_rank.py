"""LAMPMARK. Recoverability of the supervised timing cue, apart from choosing a threshold."""
import numpy as np

KINDS=("learned","capital","uncertain")


def ordered(values,success):
    """Higher is better. Tied groups contribute precision at the end of the group."""
    p=np.asarray(values,dtype=np.float64)
    y=np.asarray(success,dtype=np.int64)
    assert p.ndim==1 and np.isfinite(p).all() and p.shape==y.shape
    assert set(np.unique(y))=={0,1}
    order=np.argsort(-p,kind="stable")
    a=p[order]
    tail=np.r_[np.flatnonzero(a[:-1]!=a[1:]),len(a)-1]
    tp=np.cumsum(y[order])[tail]
    fp=tail+1-tp
    dt=np.diff(np.r_[0,tp])
    df=np.diff(np.r_[0,fp])
    ap=np.sum(dt*(tp/(tail+1)))/tp[-1]
    area=np.sum(df*(tp-.5*dt))/(tp[-1]*fp[-1])
    return dict(ap=float(ap),auc=float(area),rate=float(tp[-1]/len(p)),unique=len(tail))


def maximum(series,limit=2):
    """Privileged sweep. Keep only the first qualifying time per passage at each possible cut."""
    events=[]
    for i,(scores,n) in enumerate(series):
        high=-np.inf
        for j,v in enumerate(scores):
            if v>high:
                events.append((float(v),i,j,int(j==n)))
                high=v
    events.sort(reverse=True)
    chosen=[None]*len(series)
    best=(0,0)
    mark=total=0
    for pos,(v,i,j,win) in enumerate(events):
        if chosen[i] is None:
            total+=1
        else:
            assert chosen[i][0]>j
            mark-=chosen[i][1]
        mark+=win
        chosen[i]=(j,win)
        if pos+1<len(events) and events[pos+1][0]==v:
            continue
        wrong=total-mark
        if wrong<=limit:
            best=max(best,(mark,-wrong))
    return dict(bound=best[0],errors=-best[1])


def rank(series):
    values=[]
    positives=[]
    wins=reachable=needed=0
    for p,n in series:
        p=np.asarray(p)
        values.extend(p)
        positives.extend(np.arange(len(p))==n)
        if n>=0:
            needed+=1
            wins+=int(np.all(np.delete(p,n)<p[n]))
            reachable+=int(np.all(p[:n]<p[n]))
    return dict(total=len(values),positives=needed,wins=wins,reachable=reachable,
                **ordered(values,positives),**maximum(series))


def returned(row,name):
    import re
    text=row["text"]
    match=re.match(" "+re.escape(name)+r"(?=$|[^A-Za-z])",text)
    stop=row["reason"]=="end"
    exact=bool(match and (match.end()<len(text) or stop))
    further=bool(exact and re.search("[A-Za-z]",text[match.end():]))
    return int(exact),int(further),int(stop and (not text or text==" "+name))
