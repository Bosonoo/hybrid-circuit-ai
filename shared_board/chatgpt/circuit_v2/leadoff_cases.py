"""LEADOFF. Reorder identical reference sentences within teaching replies only."""
from pathlib import Path
from collections import Counter
import hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stagecall_cases as prior
from stagecall_cases import Lexicon,pin,N,SLOTS,STEPS,c,event
ARMS=("lead",)
DEPTH={"lead":12}


def lead(history):
    change=history[-2]
    if change[2]!=c.TALE:
        assert change[1]==""
        return history
    q,text,task,role,more=change
    key=role[0]
    intro,=[z for z in event.INTRO if text.startswith(z+" * had the ~. ")]
    pre=intro+" * had the ~. "
    rest=text[len(pre):]
    problem,=[z[0]for z in event.SCENES[key].lessons if rest.startswith(z[0]+" ")]
    body=rest[len(problem)+1:]
    new=problem+" "+pre+body
    assert new!=text and len(new)==len(text)
    assert Counter(new.split())==Counter(text.split())
    assert sorted(new.split(". "))==sorted(text.split(". "))
    return (*history[:-2],(q,new,task,role,more),history[-1])


def training(i,j,lex,arm):
    assert arm in ARMS
    old=prior.batch(i,j)
    batch=[lead(q)if n<4 else q for n,q in enumerate(old)]
    values=[lex.package(t)for t in batch]
    size=(max(len(z[0])for z in values)+31)//32*32
    assert 0<size<=384,(i,j,size)
    return batch,values,size


def targets(rows,j):
    """Index only response sites. No label or paired index enters the author."""
    pairs=[]
    for left in ((0,2)if j%2 else (0,)):
        x,y=rows[left:left+2]
        # Local slot ids start at zero, last request is always a location.
        turn=x[-1][-1]-1
        assert turn==y[-1][-1]-1 and turn>=1
        a,b=([v for v in z if v[-1]==turn]for z in (x,y))
        k=next(s for s,(u,v)in enumerate(zip(a,b))if u[1]!=v[1])
        assert 0<=k<24 and a[0][0]==b[0][0]==2
        assert a[:k]==b[:k]and a[k][0]==b[k][0]
        assert a[k][2]==b[k][2]==0 and min(a[k][1],b[k][1])>=8
        here=[]
        for t,vals in enumerate((x,y),start=left):
            offset=sum(len(z)for z in rows[:t])+sum(z[-1]<turn for z in vals)
            assert vals[offset-sum(len(z)for z in rows[:t])+k]==(a,b)[t-left][k]
            here.append(offset+k)
        pairs.append((*here,k))
    return pairs


def manifest(rows):
    return [pin([r[k]for r in rows])for k in ("samples","indexes")]


def audit(home,i):
    lex=Lexicon(home,i)
    rows=[]
    lengths=Counter()
    changed=0
    worlds=hashlib.sha256()
    used=set()
    doses=Counter()
    for j in range(1,STEPS+1):
        old,control,width=prior.training(i,j,lex,prior.ARMS[1])
        batch,values,size=training(i,j,lex,"lead")
        assert batch[4:]==old[4:] and values[4:]==control[4:]
        for a,b in zip(batch,old,strict=True):
            if a!=b:
                assert a[:-2]==b[:-2] and a[-1]==b[-1]
                assert a[-2][0]==b[-2][0] and a[-2][2:]==b[-2][2:]
                assert a[-2][2]==c.TALE
                changed+=1
            worlds.update(pin([v[0]for v in a]).encode())
        aligned=[]
        for tag,pack,d in (("old",control,width),("lead",values,size)):
            decode=[[v for v in zip(*q,strict=True)if v[1]!=-100]for q in pack]
            doses[tag+"_live"]+=sum(len(x[0])for x in pack)
            doses[tag+"_ticks"]+=N*d
            doses[tag+"_pieces"]+=sum(map(len,decode))
            aligned.append([[v[2]for v in turn if v[2]>0]for turn in decode])
        assert aligned[0]==aligned[1]
        positions=targets(decode,j)
        seen=[v for turn in decode for v in turn]
        for d,(l,r,k)in enumerate(positions):
            a,b=batch[2*d:2*d+2]
            assert a[:-2]==b[:-2] and a[-1]==b[-1]
            x,g=lex.pieces(a[-2])
            y,h=lex.pieces(b[-2])
            assert x[:k]==y[:k] and x[k]!=y[k] and g[k]==h[k]==0
            assert (seen[l][1],seen[r][1])==(x[k],y[k])
            assert seen[l][0]==seen[r][0]==(x[k-1]if k else 2)
            lengths[k]+=1
            used.add(tuple(sorted((x[k],y[k]))))
        rows.append(dict(samples=[pin(batch),*map(pin,values)],indexes=pin(positions)))
    assert len(rows)==STEPS==640 and sum(lengths.values())==960
    assert changed==4*STEPS-160 and sum(v for k,v in lengths.items()if k<8)>=912
    for z in ("live","pieces","ticks"):
        assert abs(1-doses["lead_"+z]/doses["old_"+z])<.02
    return dict(seed=i,changed=changed,manifest=manifest(rows),worlds=worlds.hexdigest(),
                doses=dict(doses),common=dict(lengths),pairs=len(used))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (1,2,3):print(audit(Path(sys.argv[1]),i),flush=True)
