"""HC. Entirely paired orders, including a case where repetition is misleading."""
from collections import Counter
import itertools
import numpy as np

from alias_practice import LINK,QUERY,ACTION
from alias_panels import N,TEST,vocabulary,coin,scene,stories
from lessons import words,Q
from scenes import COLOURS

SALT = 18723653
PANELS = dict(D=1,T=3,X=6,M=3,W=3,U=3,P=3)


def prepare(kind,seed,d,c,salt=SALT):
    if kind=="P":
        rows,want,view,proof = stories("D",seed,d,c,salt+1)
        return rows,want,view,proof,None
    depth = PANELS[kind]
    rng = np.random.default_rng([salt,ord("T" if kind=="U" else kind),seed])
    tell,ask,go = TEST if kind=="W" else (LINK,QUERY,ACTION)
    used = vocabulary(d,c)
    pick = lambda x:x[rng.integers(len(x))]
    def unique():
        while True:
            s = coin(rng)
            if s not in used:
                used.add(s)
                return s.capitalize()
    rows,want,proof = [None]*(2*N),np.empty(2*N,np.int64),[]
    swaps = []
    order = list(itertools.permutations(range(3)))*(N//6)
    rng.shuffle(order)
    for i,(a,b,fixed) in enumerate(order):
        chains = [[unique() for _ in range(depth)]+[col] for col in COLOURS]
        k = rng.integers(1,depth-1) if depth>1 else 0
        source = chains[a][k]
        before,after = chains[a][k+1],chains[b][k+1]
        # Reserve one unambiguously unrelated statement for last.
        tail = rng.integers(depth)
        others = [(x,j) for x in (a,b,fixed) for j in range(depth)
                  if (x,j) not in ((a,k),(fixed,tail))]
        rng.shuffle(others)
        repeats = 3 if kind=="M" else 1
        count = len(others)+repeats+1
        change = sorted(rng.choice(count,repeats+1,replace=False).tolist())
        swaps.append([change[0],change[-1]])
        stable = iter(others+[(fixed,tail)])
        declarations = [None if j in change else next(stable) for j in range(count+1)]
        frames = [pick(tell) for _ in declarations]
        # Use one phrasing for both meanings and every repetition.
        for j in change:
            frames[j] = frames[change[0]]
        name = chains[fixed if kind=="U" else a][0]
        questions = [pick(t).format(x=name) for t in (ask,go)]
        for side in (0,1):
            labels = {}
            lines = []
            rare = change[-1] if side==0 else change[0]
            for j,(index,frame) in enumerate(zip(declarations,frames)):
                if index is None:
                    x,y = source,(after if j==rare else before)
                else:
                    path,place = index
                    x,y = chains[path][place:place+2]
                labels[x] = y
                lines.append(frame.format(x=x,y=y))
            right = fixed if kind=="U" else (b,a)[side]
            path = [name]
            while path[-1] in labels:
                nxt = labels[path[-1]]
                assert nxt not in path
                path.append(nxt)
            assert path[-1]==COLOURS[right] and len(path)==depth+1
            assert labels[source]==(after,before)[side]
            assert source not in lines[-1] and chains[fixed][tail] in lines[-1]
            if depth>1:
                assert source!=name and not {before,after}&set(COLOURS)
            j = i+side*N
            rows[j],want[j] = lines+questions,right
            if not i:
                proof.append(path)
        p,q = rows[i],rows[i+N]
        assert Counter(p)==Counter(q) and p[-3:]==q[-3:]
        assert [j for j,(x,y) in enumerate(zip(p,q)) if x!=y]==swaps[-1]
        if kind=="M":
            assert p.count(p[change[-1]])==1 and q.count(q[change[-1]])==3
    base = scene(rng,N,True)
    view = type(base)(*[np.concatenate([x,x]) for x in base])
    assert not (view.xy%2).any()
    assert np.all((want[:N]==want[N:])==(kind=="U"))
    for v in np.split(want,2):
        assert np.bincount(v).tolist()==[N//3]*3
    assert all(len(words(s))<=Q for row in rows for s in row)
    return rows,want,view,proof,swaps


def check(d,c):
    for seed in (1,2,3):
        for kind,depth in PANELS.items():
            rows,answers,view,proof,swap = prepare(kind,seed,d,c)
            assert len(rows)==2*N and len(proof)==2
            assert set(map(len,rows))=={3*depth+dict(P=2,M=5).get(kind,3)}
            if kind=="T":
                old,targets,displays = rows,answers,view
            if kind=="U":
                for u,t in zip(rows,old):
                    assert u[:-2]==t[:-2] and all(x!=y for x,y in zip(u[-2:],t[-2:]))
                assert np.all((answers!=targets)&(answers!=np.roll(targets,N)))
                assert all(np.array_equal(x,y) for x,y in zip(view,displays))
    print("HC repeated definitions, stable question, order, lengths, answers and views checked.")
