"""STAGEBOX. Inspect existing activity without changing a writer or calling a device."""
from pathlib import Path
import sys,time,shutil
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import proscenium_run as lab
import fresnel_run as fitted
import vocative_run as v
import vocative_cell as cell
from proscenium_run import (earlier,sim,identity,load,PHASES,DECK,cases,
                           sha,read,save,pin,torch,setup,fingerprint)
ARMS=("middle","middleproduct","middlecov","middlelive")
GROUPS=("time","speaker","choice")
CONTENT=24


def folder(h,i):
    d=h/"v2stagebox29"/str(i)
    assert i in (1,2,3)and h.is_dir()and h.resolve()==h and d.resolve()==d
    assert not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def cost(d,t):
    assert shutil.disk_usage(d).free>17*2**30 and time.monotonic()-t<3600
    assert sum(p.stat().st_size for p in d.iterdir()if p.is_file())<1020*2**20


@lru_cache(maxsize=3)
def panel(i):
    assert cases.audit(i)==DECK
    deck=cases.deck(i)
    lines=[]
    for f in GROUPS:
        key=("held",f,-1)
        lines.append(v.questions(key))
        assert len(lines[-1])==CONTENT
    for j,r in enumerate(deck[::4]):
        assert r["scene"]=="direct"and r["j"]==j
        intro,ask,later=[q for _,q in r["turns"]]
        assert all(len(z[j])==4 and all(x.startswith(ask+" ")for x in z[j])for z in lines)
    return lines


@lru_cache(maxsize=1)
def readers(h,i):
    return fitted.project(h,i)


def project(h,i,c):
    panel(i)
    nets,ref=readers(h,i)
    actor,package=load(h,i,c,"joint")
    state=identity(actor)
    if c=="opening":
        assert package["sha"]==ref["package"]and state==ref["actor"]
    models={a:nets[a]for a in ARMS}
    assert all(not m.training for m in models.values())
    p=v.basis()
    assert fingerprint(p)==ref["basis"]
    cfg=dict(seed=i,course=c,actor=state,package=package["sha"],readouts=pin(ref),
             observers={a:ref["models"][a]["model"]for a in ARMS},basis=ref["basis"],
             code=sha(Path(__file__)),source=pin(lab.code()),deck=DECK,lines=pin(panel(i)),
             engine=str(torch.__version__))
    return actor,models,p,cfg


def readout(features,models):
    return {a:v.decision.choice(m,features)for a,m in models.items()}


def intake(author,line,old):
    # One forward hook watches the already running live cascade. The observer receives
    # only the initial input pieces through the terminator, excluding every output contact.
    prefix,positions=cell.align(author.lex,line)
    if old is not None:
        prefix=prefix[1:]
        positions=[q-1 for q in positions]
    seen=[]
    def hook(layer,args,output):
        if len(seen)<len(prefix):seen.append(output[0].detach().clone())
    tap=author.net.writer.base.layers[5].register_forward_hook(hook)
    try:
        trace,nxt,_=earlier.runline(author,line,old)
    finally:tap.remove()
    assert len(seen)==len(prefix)
    volts=torch.cat(seen,1)
    assert volts.size()==(1,len(prefix),640) and all(1<=j<len(prefix)-1 for j in positions)
    return trace,nxt,volts[:,positions]


def features(author,p,line,z):
    body,_,valid=author.surface.lines([line])
    assert valid.shape==z.shape[:2]and bool(valid.all())
    x=torch.cat((body,body.new_zeros(*valid.shape,1),cell.rms(z@p,valid)),2)
    assert x.shape[-1]==136
    return x,None,valid


def neutral(h,i,c,d,cfg,actor,models,p,rev):
    result={}
    prior=read(v.folder(h,i)/"exam.json")
    if c=="opening":assert cfg["actor"]==read(v.folder(h,i)/"teaching.json")["cfg"]["check"]["author"]
    for j in v.order(range(3),rev):
        t=time.monotonic()
        path=d/f"{c}_blank_{j}_{int(rev)}.json"
        assert path.resolve()==path
        subject=panel(i)[j]
        if not path.exists():
            clock=time.monotonic()
            entries={}
            for n in v.order(range(4),rev):
                b,count,padded=v.extract(actor.author,p,[q[n]for q in subject])
                votes=readout(v.observed(b,"middle"),models)
                entries[str(n)]=dict(votes=votes,signals=fingerprint(b),pieces=count,padded=padded)
                cost(d,t)
            body=dict(cfg=pin(cfg),family=j,entries=entries)
            save(path,dict(proof=body,digest=pin(body),ms=round(1000*(time.monotonic()-clock))))
        entry=lab.sealed(path)["proof"]
        assert entry["family"]==j and entry["cfg"]==pin(cfg)
        if rev:assert entry==lab.sealed(d/f"{c}_blank_{j}_0.json")["proof"]
        if c=="opening":
            # Strict batched observation and Middle baseline checks, even before other reports.
            record=v.receipt(v.folder(h,i),prior["cfg"],9+j,"exam")
            assert record["stamp"]==prior["proof"]["parts"][9+j]
            assert record["data"]["lines"]==pin(subject)
            for n in range(4):
                q=entry["entries"][str(n)]
                assert q["signals"]==record["data"]["signals"][n]
                assert q["votes"]["middle"]==record["data"]["outputs"]["middle_4096"][n]
        result[j]=entry
    return [result[k]for k in range(3)]


def prompt(h,i,c,j,actor,cfg):
    r=cases.deck(i)[4*j]
    line=r["turns"][0][1]
    orig=lab.sealed(lab.path(lab.folder(h,i),c,"joint",4*j))["proof"]
    assert orig["code"]==lab.code()and orig["package"]==cfg["package"]and orig["actor"]==cfg["actor"]
    assert orig["value"]["facts"]==pin(r)
    record,active,_=earlier.runline(actor.author,line,None)
    assert record==orig["value"]["history"][0]
    assert record["reply"]["state"]==fingerprint(active)
    return record,active


def session(h,i,c,d,cfg,actor,models,p,j,rev,snapshot):
    entry,active=prompt(h,i,c,j,actor,cfg)
    mark,resumed=lab.restore(d/f"{c}_state{j}.pt",active,snapshot)
    base=resumed if rev else active
    fixed=fingerprint(base)
    records={}
    for f in v.order(range(3),rev):
        for n in v.order(range(4),rev):
            line=panel(i)[f][j][n]
            reply,nxt,voltage=intake(actor.author,line,earlier.frozen(base))
            ids=fingerprint(nxt)
            if n==0 and f==0:
                control,after,_=earlier.runline(actor.author,line,earlier.frozen(base))
                assert control==reply and fingerprint(after)==ids
            obs=features(actor.author,p,line,voltage)
            choice=readout(obs,models)
            assert fixed==fingerprint(base)and ids==fingerprint(nxt)
            records[4*f+n]=dict(reply=reply,signals=fingerprint(obs[0]),volts=fingerprint(voltage),
                              observer={a:q[0]for a,q in choice.items()})
    return dict(j=j,cfg=pin(cfg),intro=entry,mark=mark,start=fixed,
                branches=[records[k]for k in range(12)])


def file(d,c,j,rev):
    loc=d/f"{c}_account{j}_{int(rev)}.json"
    assert loc.resolve()==loc
    return loc


@torch.no_grad()
def run(h,i,phase):
    d=folder(h,i)
    if phase=="check":
        return check(h,i,d)
    c,rev=PHASES[phase]
    check_data=lab.sealed(d/"check.json")["proof"]
    actor,models,p,cfg=project(h,i,c)
    assert cfg==check_data[c]["cfg"]
    with sim.model.routed(actor.author.net,"slow"):
        blank=neutral(h,i,c,d,cfg,actor,models,p,rev)
        for block in v.order(range(4),rev):
            t=time.monotonic()
            actual=0
            for j in v.order(range(block*6,block*6+6),rev):
                cost(d,t)
                ref=lab.sealed(file(d,c,j,False))["proof"]if rev else None
                dest=file(d,c,j,rev)
                if not dest.exists():
                    start=time.monotonic()
                    z=session(h,i,c,d,cfg,actor,models,p,j,rev,ref["mark"]if rev else None)
                    if rev:assert z==ref
                    save(dest,dict(proof=z,digest=pin(z),ms=round(1000*(time.monotonic()-start))))
                q=lab.sealed(dest)
                if rev:assert q["proof"]==ref
                assert q["proof"]["cfg"]==pin(cfg)and q["proof"]["j"]==j
                assert q["proof"]["mark"]==sha(d/f"{c}_state{j}.pt")
                actual+=q["ms"]
                assert actual<3600000
                cost(d,t)
                print("STAGEBOX",i,phase,j,actual,flush=True)
    assert identity(actor)==cfg["actor"]
    for a,m in models.items():assert fingerprint(m.state_dict())==cfg["observers"][a]
    proof=dict(cfg=cfg,blank=pin(blank),parts=[lab.sealed(file(d,c,j,rev))["digest"]for j in range(CONTENT)])
    dest=d/(phase+".json")
    if not dest.exists():save(dest,dict(proof=proof,digest=pin(proof)))
    assert lab.sealed(dest)["proof"]==proof
    if rev:assert lab.sealed(d/(c+".json"))["proof"]==proof


@torch.no_grad()
def check(h,i,d):
    target=d/"check.json"
    alltests={}
    for c in ("opening","returning"):
        actor,models,p,cfg=project(h,i,c)
        t=time.monotonic()
        with sim.model.routed(actor.author.net,"slow"):
            intro,base=prompt(h,i,c,0,actor,cfg)
            text=panel(i)[2][0][0]
            old,after,z=intake(actor.author,text,base)
            ref,tail,_=earlier.runline(actor.author,text,base)
            assert old==ref and fingerprint(tail)==fingerprint(after)
            votes=readout(features(actor.author,p,text,z),models)
            _,_,standalone=intake(actor.author,text,None)
            isolated=features(actor.author,p,text,standalone)[0]
            batch,_,_=v.extract(actor.author,p,[text])
            independent=v.observed(batch,"middle")[0]
            error=float((isolated-independent).abs().max())
            assert error<=.002,error
            assert identity(actor)==cfg["actor"]and fingerprint(base)==intro["reply"]["state"]
        alltests[c]=dict(cfg=cfg,error=round(error*10**9),parity=pin(old),signals=pin(votes))
        cost(d,t)
        print("STAGEBOX",i,c,"capture, state and output checked",error,flush=True)
        del actor,models
    if not target.exists():save(target,dict(proof=alltests,digest=pin(alltests)))
    assert lab.sealed(target)["proof"]==alltests


if __name__=="__main__":
    setup()
    for s in sys.argv[3:]:run(Path(sys.argv[1]),int(s),sys.argv[2])
