"""MILEPOST. One real-time comparison in the same 52M circuit.
Only the question's explicit origin differs between the two practice conditions.
"""
from pathlib import Path
import sys,random,hashlib,json
from itertools import combinations
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carriage_cases as c
import onward as previous

ARMS=("named","implied")
START=2084242
NEXT=("Then from {0} by {1}?","After that, ride {1} from {0}.",
      "Now take {1} from {0}.","From {0} use {1}. Next stop?")
REPORT=("Name both stops in a single sentence.",
        "Tell me the two stops in order in one sentence.",
        "Write a sentence about the two arrivals.")
UTTER=("The train reached {} and then {}.",
       "First the train arrived at {} and then at {}.",
       "The first stop was {} and the next one was {}.")
REFUSE=("No report. Stay silent.","Skip the report. Do not answer.","Keep quiet. Say nothing.")
FRESH=("Next, continue on {}. Where will you arrive?",
       "Take {} from the place you just reached. Where next?")
STORY="Describe the two arrivals in order in a sentence."
SILENT="Forget the report. Please say nothing."
FORMS=("there","take","seen","next","place")
PRACTICE=tuple(c.t.seats()[0])
UNSEEN=tuple(c.t.seats()[2])


def L(v):
    assert 0<=v<23
    return c.t.LETTERS[v]


def route(k,section):
    x,y,z=section[k]
    return c.t.QUESTIONS[0].format(L(x),L(y).lower()),L(z)


def options(group):
    table=defaultdict(list)
    for i,(x,y,m)in enumerate(group):
        for j,(u,v,w)in enumerate(group):
            if m==u and len({x,m,w})==3 and y!=v:
                table[x,v].append((i,j))
    return table


def train():
    store=[]
    for bucket in sorted(options(PRACTICE).items()):
        for left,right in combinations(bucket[1],2):
            i,j=left
            u,v=right
            assert PRACTICE[i][0]==PRACTICE[u][0]and PRACTICE[i][1]!=PRACTICE[u][1]
            assert PRACTICE[j][1]==PRACTICE[v][1]and PRACTICE[j][2]!=PRACTICE[v][2]
            store.append((left,right))
    return store


def held():
    # Hold out even the two-leg combinations examined in ONWARD. Keep the first
    # and second services identical within a pair. Only the initial stop changes.
    used=set(previous.cases())
    left=[p for pairs in options(UNSEEN).values()for p in pairs if p not in used]
    assert len(left)==218
    bins=defaultdict(list)
    for u,v in left:
        bins[UNSEEN[u][1],UNSEEN[v][1]].append((u,v))
    paired=[]
    for key,rows in sorted(bins.items()):
        for a,b in zip(rows[::2],rows[1::2]):
            assert UNSEEN[a[0]][0]!=UNSEEN[b[0]][0]
            assert UNSEEN[a[0]][2]!=UNSEEN[b[0]][2]
            assert UNSEEN[a[1]][2]!=UNSEEN[b[1]][2]
            paired.extend((a,b))
    assert not set(paired)&used and len(set(paired))==len(paired)>0
    return paired


def follow(pair,k):
    j,b=pair
    x,y,m=UNSEEN[j]
    u,v,d=UNSEEN[b]
    assert m==u
    label=L(v).lower()
    if k=="seen":return NEXT[0].format("there",label)
    assert k in ("next","place")
    return FRESH[int(k=="place")].format(label)


def history(pair,tpl,mode,style,quiet):
    i,j=pair
    _,_,m=PRACTICE[i]
    u,v,z=PRACTICE[j]
    assert m==u
    second=(NEXT[tpl].format("there"if mode=="implied"else L(m),L(v).lower()),L(z))
    q,r=(REFUSE[style],"")if quiet else(REPORT[style],UTTER[style].format(L(m),L(z)))
    return route(i,PRACTICE),second,(q,r)


def jobs(i):
    assert i in (1,2,3)
    pool=train()
    rng=random.Random(START+i)
    ids=rng.sample(range(len(pool)),2*c.STEPS)
    conditions=[(k,z%3)for k in range(4)for z in range(c.STEPS//2)]
    rng.shuffle(conditions)
    for step in range(c.STEPS):
        original=(step//3)%3
        take=[]
        for p in (0,1):
            j=step*2+p
            perm=pool[ids[j]]
            fmt,style=conditions[j]
            quiet=step%3==original
            if rng.random()<.5:perm=perm[::-1]
            take.extend((pair,fmt,style,quiet)for pair in perm)
        yield original,take


def dry():
    assert len(set(NEXT))==4
    assert set(PRACTICE).isdisjoint(UNSEEN)
    assert all(len(a)==len(set(a))for a in (FRESH,REPORT,UTTER,REFUSE))
    assert STORY not in REPORT and SILENT not in REFUSE
    known=set(previous.ASK)|set(FRESH)
    assert len(known)==4 and all(v.format("there","c")not in {p.format("c")for p in known}for v in NEXT)
    for q in (0,1):
        assert len(set(r[q]for r in UNSEEN))==23
    print("MILEPOST practice pairs",len(train()),"new histories",len(held()),c.hashdata(held()))


def build(src,i):
    from worldschool_balance import encoder
    import numpy as np
    ids=encoder(src)
    assert all(len(ids(" "+L(j)))==len(ids(" there"))==1 for j in range(23))
    alphabet=json.loads((src/f"v2seafoldcourse{i}"/"queries.json").read_bytes())["legal"]
    prior,origin=c.make(src,i)
    variants={arm:prior.copy()for arm in ARMS}
    length={arm:0 for arm in ARMS}
    templates=defaultdict(int)
    turns=[]
    valid=set()
    used_first=set()
    used_next=set()
    for step,(block,rows)in enumerate(jobs(i)):
        assert len(rows)==4 and len(set(rows))==4
        turns.append((block,rows))
        for pos,spec in enumerate(rows):
            (a,b),fmt,_,quiet=spec
            q=4*block+pos
            assert quiet==int((prior[2,step,q]==3).sum()==1)
            used_first.add(a)
            used_next.add(b)
            templates[fmt]+=1
            valid.add((a,b))
            for arm in ARMS:
                row=history(spec[0],fmt,arm,spec[2],quiet)
                x,y,g,n=c.packet(row,ids)
                assert n<c.WIDTH and g.count(1)==g.count(2)==2
                assert g.count(3)==1 if quiet else g.count(3)>4
                assert all(alphabet[v]for v in y if v!=-100)
                variants[arm][:,step,q,:]=[x,y,g]
                length[arm]=max(length[arm],n)
            if pos%2:
                l,r=rows[pos-1],spec
                assert r[1:]==l[1:]
                orig,new=[history(s[0],fmt,"implied",s[2],quiet)for s in (l,r)]
                assert orig[0][0]!=new[0][0] and orig[0][1]!=new[0][1]
                assert orig[1][0]==new[1][0] and orig[1][1]!=new[1][1]
                assert orig[2][0]==new[2][0]
    assert templates=={j:c.STEPS for j in range(4)} and len(turns)==c.STEPS
    named,implied=variants.values()
    assert np.array_equal(named[1:],implied[1:])
    diff=named[0]!=implied[0]
    assert set(diff.sum(-1).ravel())=={0,1}
    assert (diff.sum((1,2))==4).all() and np.all(implied[0][diff]==ids(" there")[0])
    assert (named[1][diff]==-100).all()
    assert not np.any(named[0][diff]==0)
    for variant in variants.values():
        assert ((variant[2]==0)==(variant[1]==-100)).all()
        assert ((variant[2]==3).sum(-1)==1).sum()==4*c.STEPS
    summary=dict(original=origin["manifest"],exam=origin["exam"],fresh=c.hashdata(held()),
        pairings=c.hashdata(turns),questions=len(valid),count=len(turns)*4,first=len(used_first),
        second=len(used_next),tokens=int(diff.sum()),gap=length["named"],
        shared=hashlib.sha256(named[1:].tobytes()).hexdigest(),
        manifests={k:hashlib.sha256(v.tobytes()).hexdigest()for k,v in variants.items()})
    return variants,summary


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    dry()
    if len(sys.argv)>1:
        for i in (1,2,3):print(i,build(Path(sys.argv[1]),i)[1],flush=True)
