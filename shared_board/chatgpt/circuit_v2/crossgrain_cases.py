"""Cross only the groups of instruments. The examiner retains scene labels."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreshadow_cases import scene,root,RESERVE

MAPS={"within":(0,0),"east":(3,3),"opposite":(6,6),"west":(9,9),"left":(3,0),"right":(0,3)}
FORMS=("common","far")
INDEX=tuple(product(MAPS,FORMS,range(4),range(2)))


def group(which,j):
    jobs,tools=root.held()[j]
    p=tuple((x+y)%12 for x,y in zip(tools,MAPS[which],strict=True))
    assert len(set(p))==2
    return jobs,p


def instance(which,form,d,j):
    orig=scene(form,j,d)
    shape=root.SETUP[j%4]if form=="common"else RESERVE[j%2]
    jobs,tools=group(which,j)
    z=dict(root.descriptions(jobs,tools,*root.DIRECTIONS[d],shape),ask=orig["ask"])
    if which=="within":assert z==orig
    assert orig["j"]==z["j"] and orig["rival"]==z["rival"]
    u=root.DIRECTIONS[d][1]
    assert (z["d"]-orig["d"])%12==MAPS[which][u]
    return z


def deck(tok,book,extra):
    def ids(s):
        values=[8+k for k in tok.encode(s).ids]
        assert 8<=min(values)<=max(values)<4096
        return values
    deck={}
    for f in FORMS:
        marginal=None
        for k in MAPS:
            seen=Counter()
            for d in range(4):
                source=(book if f=="common"else extra)[f][d]
                block=[]
                for j in range(24):
                    v=instance(k,f,d,j)
                    seen[v["d"]]+=1
                    x=ids(v["setup"])
                    msg=dict(context=[0,1,*x])
                    for label,q in zip(root.BRANCHES,v["ask"],strict=True):
                        y=ids(v["setup"]+" "+q)
                        assert y[:len(x)]==x
                        msg[label]=y[len(x):]+[3,2]
                        assert msg[label]==source[label][j]
                    if k=="within":assert source["context"][j]==msg["context"]
                    block.append(msg)
                for g in range(2):
                    portion=block[12*g:12*(g+1)]
                    deck[(k,f,d,g)]={b:[v[b]for v in portion]for b in portion[0]}
            if marginal is None:marginal=seen
            assert marginal==seen and set(marginal.values())=={8}
    assert set(deck)==set(INDEX)
    return deck


def tag(index):return "%s_%s_%d_%d"%index
