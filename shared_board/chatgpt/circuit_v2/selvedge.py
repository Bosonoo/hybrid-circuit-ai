"""SELVEDGE. Examiner only. No edits to the model and no scored assisted visits."""
from pathlib import Path
import sys,math,time
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_scores as scoring
from loom_read import torch,freeze,case,read,t,wire,m
from loom_counts import buckets,rows
from torch.nn.functional import normalize

MODES=("read","first","second","depth","source","question","middle","deposits","clean","exact")
LABELS=("holder","direct","inferred")


def identity(s,letters):
    return torch.stack([s.word(a)[m.BODY:] for a in letters])


def graphs(s,worlds,start,items):
    # For examination alone. Form the four ideal ordered associations.
    lefts=[];rights=[]
    for j,(_,_,target)in enumerate(items):
        people,things,places=worlds[(j+start)//4]
        assert list(target[:2])==[people[k^((j//2)%2)]for k in (0,1)]
        lefts.append(identity(s,(*things,*people)))
        rights.append(identity(s,target[:4]))
    keys=torch.stack(lefts)[:,:,:m.ADDR]/math.sqrt(m.ADDR)
    vals=torch.stack(rights)
    return (keys.transpose(1,2)@vals).clamp(-1.,1.),keys,vals


def verify(learned,q,ref):
    state,p,trace,addr=learned
    assert freeze(trace)==ref["proposal"] and freeze(state)==ref["bank"]
    assert freeze(addr)==ref["address"]and p[:,3].sigmoid().tolist()==ref["level"]


def contact(f,s,q,ref,query,mem,ideal,source,first,word,other,branch):
    # Query/read/choice/placement are intervened on separately. Spelling before
    # competition with the old writer, over all 4096 possible next pieces.
    carried=f(mem,q)
    verify(carried,q,ref)
    _,p,trace,guess=carried
    passno=int(branch>=4)
    normal,directed=f.return_signal(mem,guess,p)
    assert torch.equal(trace,normal)
    a,requested=f.return_signal(mem,source,p)
    b,perfect=f.return_signal(ideal,guess,p)
    c,final=f.return_signal(ideal,source,p)
    lifted=normalize(first[:,:m.ADDR],dim=1)
    bypass=(lifted[:,None,:]@mem).squeeze(1)[:,m.ADDR:].reshape(-1,m.COUNT,m.BITS)
    v=(guess[:,None,:]@mem).squeeze(1)[:,:m.ADDR]
    alignment=(guess*source).sum(1)
    mid=(normalize(v,dim=1)*lifted).sum(1)
    variants=(normal,directed[:,0],directed[:,1],directed[:,passno],a,
              requested[:,passno],bypass if passno else requested[:,0],b,final[:,passno],
              first[:,m.ADDR:].reshape(-1,m.COUNT,m.BITS)if not passno else query)
    # The final control spells the requested result directly to test the
    # vocabulary interface and scoring. Deliberate answer leakage here only.
    wanted=s.desired(word)
    wrong=s.desired(other)
    outs=f.spell(torch.stack(variants)).argmax(-1)
    right=((outs==wanted)|(wanted<0)).all(-1).T.int()
    rival=((outs==wrong)|(wrong<0)).all(-1).T.int()
    assert right[:,-1].all()and not (rival&right).any()
    assert torch.isfinite(alignment).all()and torch.isfinite(mid).all()
    assert len(variants)==len(MODES)
    for j in range(len(normal)):
        yield dict(src=int(round(10**4*alignment[j].item())),mid=int(round(10**4*mid[j].item())),
                   use=int(p[j,:3].argmax().item()==2),two=int(p[j,3].item()>=0),
                   success=sum(v<<k for k,v in enumerate(right[j].tolist())),
                   other=sum(v<<k for k,v in enumerate(rival[j].tolist())))


def trial(s,f,i,proof):
    for name in case.TAGGED:
        data=case.heldout(i,name)
        worlds=case.pairs(i,name in ("new","together"))
        for j in range(0,96,12):
            ref=proof["panels"][name][str(j//12)]
            items=data[j:j+12]
            mem=f.initial(12)
            for texts,prior in zip(zip(*(v[0]for v in items)),ref["incoming"],strict=True):
                z=s.lines(texts)
                action=f(mem,z)
                verify(action,z,prior)
                mem=action[0]
            ideal,keys,vals=graphs(s,worlds,j,items)
            for k in range(6):
                inquiry=s.lines([r[1][k]for r in items])
                correct=[r[2][k]for r in items]
                rival=[r[2][k^1]for r in items]
                exact=identity(s,correct)[:,m.ADDR:].reshape(-1,m.COUNT,m.BITS)
                col=k%4
                proposal=ref["questions"]["normal"][str(k)]
                out=contact(f,s,inquiry,proposal,exact,mem,ideal,keys[:,col],vals[:,col],correct,rival,k)
                for b,r in enumerate(out):
                    yield dict(seed=i,panel=name,kind=LABELS[k//2],j=j+b,k=k,**r)


def totals(obs):
    for (i,panel,label),group in sorted(buckets(obs,"seed","panel","kind").items()):
        assert len(group)==len({(r["j"],r["k"])for r in group})==192
        base=sum(v["success"]&1 for v in group)
        completed=sum(bool(v["two"])==(label=="inferred")for v in group)
        for j,mode in enumerate(MODES):
            count=lambda k:sum((r[k]>>j)&1 for r in group)
            gains=sum((r["success"]>>j)&1 and not r["success"]&1 for r in group)
            drops=sum((r["success"]&1)and not (r["success"]>>j)&1 for r in group)
            assert base+gains-drops==count("success")
            avg=lambda k:round(sum(r[k]for r in group)/len(group))
            yield dict(seed=i,panel=panel,kind=label,mode=mode,n=len(group),read=sum(r["use"]for r in group),
                       right_depth=completed,src=avg("src"),mid=avg("mid"),exact=count("success"),
                       other=count("other"),repairs=gains,spoils=drops)


def check():
    v=list(rows("items","selvedge"))
    assert v and all(0<=r["success"]<(1<<len(MODES))and r["success"]>>(len(MODES)-1)==1
                    and not r["success"]&r["other"]for r in v)
    assert list(totals(v))==list(rows("parts","selvedge"))
    flat=[r for r in totals(v)if r["mode"]=="read"]
    print("SELVEDGE verified on",len(v),"questions in",len(flat)//18,"starts")


@torch.no_grad()
def run(home,out):
    rows0=[];index=[]
    for i in (1,2,3):
        if not (t.folder(out,i,"joint").parent/"normal_repeat.json").exists():continue
        now=time.monotonic()
        t.guard(out,now)
        parent,s=t.setup(home,i)
        f,record=scoring.runner.load(out,s,i,"joint")
        meta,proof=scoring.authenticate(out,i,"normal")
        assert proof["pin"]["current"]==record
        samples=list(trial(s,f,i,proof))
        assert len(samples)==6*96*6
        assert time.monotonic()-now<3600
        rows0.extend(samples)
        index.append(dict(seed=i,parent=meta["parent"],model=meta["model"],proof=meta["proof"],
                     code=scoring.sha(Path(__file__)),result=wire.stamp(samples)))
        del parent,s
        print(i,"verified",len(samples),flush=True)
    assert rows0
    scoring.export(dict(items=rows0,parts=list(totals(rows0)),index=index),"selvedge")
    check()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="test":check()
    else:run(Path(sys.argv[1]),Path(sys.argv[2]))
