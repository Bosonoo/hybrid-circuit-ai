"""O1. Score actual hand contacts. Words and model internals are unavailable to the grader."""
import numpy as np
from spatial_book import SHAPES,ink

LENGTH = 320
METER = 361


def intervals(down):
    edges = np.diff(np.pad(down.astype(np.int8),(1,1)))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


def assess(actual,requests,tail):
    """Returned positions after movement. Columns x,y,move,press.
    A planned press beyond the scored window vetoes an otherwise
    complete drawing. It never earns credit as a physical contact.
    """
    n = len(requests)
    assert actual.shape==(n,LENGTH,4) and np.isfinite(actual).all()
    assert tail.shape==(n,)
    v = np.array([[t[k] for k in ("i","j","r")] for t in requests])
    i,j,r = v.T
    expected = ink(i,j,r,METER)
    wanted = v[:,:2]>=0
    starts = np.zeros((n,2),bool)
    cover = np.zeros((n,2))
    stray = np.ones((n,2))
    finished = np.zeros((n,2),bool)
    made = np.zeros((n,2),bool)
    count = np.zeros(n,int)
    for idx,(path,target,need) in enumerate(zip(actual,expected,wanted)):
        times = intervals(path[:,3]>0)
        count[idx] = len(times)
        for m,((a,b),correct) in enumerate(zip(times,target)):
            if not need[m]:
                continue
            xy = path[a:b,:2]
            delta = xy[:,None]-correct[None]
            dist = np.einsum("ijk,ijk->ij",delta,delta)
            starts[idx,m] = dist[0,0]<=4.
            cover[idx,m] = (dist.min(0)<=9.).mean()
            stray[idx,m] = (dist.min(1)>9.).mean()
            finished[idx,m] = b<LENGTH and dist[-1,-1]<=9.
            made[idx,m] = (starts[idx,m] and cover[idx,m]>=.90 and stray[idx,m]<=.10 and finished[idx,m])
    exact = count==wanted.sum(1)
    whole = exact&(~wanted|made).all(1)&~tail
    metric = lambda x:int(x.sum())
    by_shape = {}
    for m,name in enumerate(SHAPES):
        index = v[:,:2]==m
        if index.any():
            ok = whole[index.any(1)]
            by_shape[name] = dict(n=metric(index),starts=metric(starts[index]),
                                  stroke=metric(made[index]),whole=metric(ok),
                                  coverage=float(np.median(cover[index])),stray=float(np.median(stray[index])))
    return dict(n=n,whole=metric(whole),pairs=metric(whole[:n//2]&whole[n//2:]) if (j>=0).all() else None,
                strokes=metric(wanted),starts=metric(starts),made=metric(made),ends=metric(finished),
                coverage=float(np.median(cover[wanted])),stray=float(np.median(stray[wanted])),
                exact_count=metric(exact),extra=metric(count>wanted.sum(1)),empty=metric(count==0),
                pending=metric(tail),by_shape=by_shape)


def sample(path):
    return [dict(tick=int(a),lift=int(b),points=path[a:b,:2].astype(float).round(3).tolist())
            for a,b in intervals(path[:,3]>0)]


def check(cases):
    """Synthetic positives and isolated corruptions, never a network."""
    from spatial_book import teacher
    for label in ("S","H"):
        req = cases[label]
        v = np.array([[t[k] for k in ("i","j","r")] for t in req])
        n = len(v)
        x,signal = teacher(*v.T)
        perfect = np.zeros((n,LENGTH,4))
        perfect[:,:x.shape[1]*x.shape[2]] = np.concatenate((x*48.+64.,signal),-1).reshape(n,-1,4)
        tail = np.zeros(n,bool)
        mark = assess(perfect,req,tail)
        assert mark["whole"]==n and mark["starts"]==mark["strokes"]
        wrong = perfect.copy()
        wrong[0,36,:2] += 8.
        wrong[1,115,:2] -= 8.
        wrong[2,80:115,3] = 0.
        wrong[3,-3:-1,3] = 1.
        wrong[4,36:106,:2] += 21.
        wrong[5,36:,3] = 1.
        tail[6] = True
        other = assess(wrong,req,tail)
        assert other["whole"]==n-7 and other["pending"]==1 and other["extra"]>=2
        if label=="H":
            assert other["pairs"]==n//2-7
            flip = assess(perfect,np.roll(np.array(req),n//2),np.zeros(n,bool))
            assert flip["whole"]==0 and flip["pairs"]==0
        print(label,"starts, ends, missing, extra, stray, no lift, future and swapped-target checks passed")
