"""RECAST. Frozen owner contacts, without calling the language decoder."""
from pathlib import Path
import sys,time,copy,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recast_cases as cases
import sparekeyr_run as src
import ballotboxr_fit as cmd
from sparekeyr_run import fit,learn,cell,torch,sha,read,save,order,pin,fingerprint,contact,decode,yes
from loom_counts import rows

MODES=("actual","before","after")
DECK="23f7df8f018d0299db0cb63add4d61b24038b38be32f607ba2a3c406e41e2547"
ROOT="v2recast28"


def code():
    return dict(contact=pin(src.code()),command=pin(cmd.code()),cases=sha(Path(cases.__file__)),
            phrase=sha(Path(__file__).with_name("phrasing_cases.py")),file=sha(Path(__file__)))


def place(h,i):
    p=h/ROOT/str(i)
    assert h.is_dir()and p==p.resolve()and i in (1,2,3)and not any((x/".git").exists()for x in p.parents)
    return p


def guard(h,t):
    assert time.monotonic()-t<1500 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<256*2**20


def source(h,out,i):
    f,layer,s,meta=fit.source(h,out,i)
    model,cert=learn.load(h,i,"last_apart")
    vote,info=cmd.load(h,i,"guide")
    assert cert["cfg"]["source"]==meta and info["cfg"]["source"]["threader"]==meta["threader"]
    layer=cmd.Receiver(layer,vote).eval().requires_grad_(False)
    r,=[v for v in rows("runs","ballotboxr")if v["seed"]==i and v["arm"]=="guide"]
    u,=[v for v in rows("runs","sparekeyr")if v["seed"]==i and v["arm"]=="last_apart"]
    assert r["model"]==fingerprint(layer.state_dict())and r["final"]==info["mark"]["file"]
    assert u["model"]==fingerprint(model.state_dict())and u["file"]==cert["mark"]["file"]
    assert all(not p.requires_grad for n in (f,layer,model)for p in n.parameters())
    return (f,layer,s,model),dict(reader=u["model"],guide=r["model"],upstream=meta)


def alternate(base,mode):
    assert mode in MODES
    model=copy.deepcopy(base)
    if mode!="actual":
        direction=-1 if mode=="before"else 1
        p=model.gap
        keep=cell.WINDOW
        assert keep==6 and p.shape==(13,)
        mix=(p[keep+direction*2]+p[keep+direction*3])*.5
        for g in (4,5,6):p[keep+direction*g]=mix
        assert (p!=base.gap).sum()==3
    return model


def ppm(x):
    return round(float(x)*1000000)


def evaluate(net,block,arm,sham=False):
    lines=[cases.prompt(v,arm)for v in block]
    _,prior,_=contact(net,[v[5]for v in block])
    before=fingerprint(prior)
    assert all(torch.equal(x,x[::4].repeat_interleave(4,0))for x in prior)
    result,post,_=contact(net,lines,prior)
    if sham:
        copy0,post0,_=contact((*net[:-1],copy.deepcopy(net[-1])),lines,tuple(x.clone()for x in prior))
        assert fingerprint(result)==fingerprint(copy0)and fingerprint(post)==fingerprint(post0)
    label=fingerprint(post)
    nextq,end,_=contact(net,[v[7]for v in block],post)
    assert before==fingerprint(prior)and label==fingerprint(post)
    # Only here obtain sites, answers and judgement targets.
    _,_,s,reader=net
    who=[v[6][0]for v in block]
    other=[v[6][1]for v in block]
    route,focus,scores,sites,current,opened,hold,signal=result[-1]
    x=decode(s,result[1][0])
    direct=yes(s,decode(s,signal),who).all(1)
    right=yes(s,x,who)
    opposite=yes(s,x,other).all(1)
    later=yes(s,decode(s,nextq[1][0]),other)[:,2]
    weight=scores.softmax(2);prefer=scores.argmax(2);pick=focus.argmax(1)
    records=[]
    for j,z in enumerate(block):
        obj,q,edges,span=cases.key(z,arm)
        (source,dest),=[e for e in edges if e[1]==obj]
        assert torch.isfinite(weight[j]).all()and torch.isfinite(sites[j]).all()
        records.append(dict(prompt=pin(lines[j]),span=span,
            chosen=int(pick[j]==q),link=int(prefer[j,source]==dest),
            both=int(all(prefer[j,a]==b for a,b in edges)),skip=int(prefer[j,source]==scores.size(-1)-1),
            focused=ppm(focus[j].softmax(0)[q]),attached=ppm(weight[j,source,dest]),
            pressure=ppm(sites[j,obj]),top=int(sites[j,obj]>0 and sites[j].argmax()==obj),
            read=int(opened[j,0]>0),raw=int(direct[j]),tool=int(right[j,0]),
            actor=int(right[j,1]),site=int(right[j,2]),internal=int(right[j].all()),
            wrong=int(opposite[j]),later=int(later[j]),response=pin(x[j].tolist())))
    return dict(before=before,post=label,end=fingerprint(end),signals=fingerprint(result[1]),records=records)


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and cases.verify()==DECK
    t=time.monotonic();guard(h,t)
    rev=phase=="repeat"
    d=place(h,i);d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    stack,meta=source(h,out,i)
    models={k:alternate(stack[-1],k)for k in MODES}
    variants={a:dict(fingerprint=fingerprint(m.state_dict()),gap=[ppm(x)for x in m.gap])for a,m in models.items()}
    assert variants["actual"]["fingerprint"]==meta["reader"]
    cfg=dict(seed=i,source=meta,model=variants,code=code(),deck=DECK,engine=str(torch.__version__))
    if dest.exists():
        already=read(dest)
        assert pin(already["proof"])==already["stamp"]and already["proof"]["cfg"]==cfg
        return
    jobs=[(a,p,j)for a in MODES for p in cases.ARMS for j in range(48,96,12)]
    episodes={}
    for a,p,j in order(jobs,rev):
        b=cases.deck()[j:j+12]
        episodes[a,p,j]=evaluate((*stack[:-1],models[a]),b,p,j==48 and p in ("old","changed"))
        if len(episodes)%80==0:
            print("RECAST",i,phase,len(episodes),round(time.monotonic()-t,1),flush=True)
            guard(h,t)
    for a,m in models.items():
        assert fingerprint(m.state_dict())==variants[a]["fingerprint"]
        assert all(episodes[a,"changed",j]==episodes[a,"notice_new",j]for j in range(48,96,12))
    assert fingerprint(stack[-1].state_dict())==meta["reader"]
    proof=dict(cfg=cfg,episodes=[episodes[z]for z in jobs])
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard(h,t)
    stamp=pin(proof)
    save(dest,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-t))
    print("RECAST",i,phase,stamp[:16],flush=True)


if __name__=="__main__":
    fit.setup()
    for arg in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(arg),sys.argv[3])
