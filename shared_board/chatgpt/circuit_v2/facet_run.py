"""FACET. Free openings, ten-turn dialogue, independent probes and a fresh-process resume."""
from pathlib import Path
import argparse
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import autograph_play as old
import facet_cases as c
from facet_marks import assess
import facet_fit as fit
from facet_fit import read,signature,digest,checksum,torch,atomic,store
from autograph_play import fingerprint,ask,private

PREVIOUS=old.PANELS+old.OLD
RESTORE=c.CHAIN[3:]


def folder(h,a,i,k):
    return h/("v2facetread"+k+a+str(i))


def write(p,x):
    if not p.is_file():
        store(p,x)
    assert read(p)==x


def origin(h,a,i):
    return old.folder(h,a,i,"independent")


def examine_weights(h,a,i,k):
    reader,port,base=old.inherited(h,a,i,"independent")
    net=reader.net
    q=origin(h,a,i)
    previous=read(q/"settings.json")
    assert previous==old.settings(h,a,i,"independent",base)
    assert old.finalize(q,previous)==read(q/"result.json")
    assert read(q/"restart.json")["result"]==digest(q/"result.json")
    loaded=dict(active=checksum(net),frozen=checksum(net.base),goal=checksum(net.goal))
    lineage=dict(parent=base,previous=digest(q/"result.json"))
    if k=="prior":
        return reader,port,dict(**lineage,**loaded)
    src,path=fit.source(h,a,i)
    assert digest(path)==src["checkpoint"]==base["checkpoint"] and src["parent"]==loaded["active"]
    _,data=fit.data(h,i,k)
    cfg=fit.method(h,a,i,k,src,data)
    for phase in ("pre","fit"):
        p=fit.folder(h,a,i,k,phase)
        sign=read(p/"approved.json")
        assert cfg==read(p/"settings.json") and signature(cfg)==sign["settings"]
        assert sign["steps"]==digest(p/"steps.jsonl")
        proof=read(p/"proof.json")
        assert signature(proof)==sign["proof"]
        assert proof==read(fit.folder(h,a,i,k,"pre")/"proof.json")
        rows=fit.old.lines(p/"steps.jsonl")
        ck=fit.verify(cfg,rows,proof,phase=="pre")
        assert ck["flat"]==sign["flat"] and ck["sha256"]==sign["checkpoint"]
        assert proof["frozen"]==loaded["frozen"]
        if phase=="pre":
            initial=ck["flat"]
        else:
            assert rows[0]["model"]==initial
    weights=fit.retrieve(p,cfg,fit.STEPS)
    assert weights["frozen"]==loaded["frozen"]
    net.goal.load_state_dict(weights["goal"],strict=True)
    assert loaded["goal"]!=checksum(net.goal) and checksum(net)==sign["flat"]
    assert checksum(net.base)==loaded["frozen"] and not fit.count(net)
    return reader,port,dict(**lineage,active=checksum(net),frozen=loaded["frozen"],
           goal=checksum(net.goal),delta=sign["checkpoint"],config=signature(cfg))


def signals(i,d):
    gen=torch.Generator().manual_seed(c.SEED+27011*i+757*d)
    return torch.rand(c.BUDGET,c.N,generator=gen,dtype=torch.float64)


def settings(a,i,k,loaded):
    code={u:digest(Path(__file__).with_name(u+".py")) for u in
          ("facet_cases","facet_run","facet_marks","autograph_play","autograph_cases","refrain_run",
           "longview_run","selfname_cases","foldback_run","book_reply","ribbon_port")}
    return dict(arm=a,seed=i,version=k,weights=loaded,deck=c.lock(),code=code,
       temperature=old.TEMP,framework=str(torch.__version__),
       length=c.BUDGET,stop=c.LIMIT,panels=list(c.PANELS),previous=list(PREVIOUS),resume=list(RESTORE),
       signals=[c.signature(signals(i,d).tolist()) for d in c.DRAWS])


def scripts(panel):
    # Only messages and branch points, never targets, enter the inference harness.
    plans=[c.moves(panel,j) for j in range(c.N)]
    script={}
    for key in c.NODES:
        source,={plan[key][0] for plan in plans}
        script[key]=(source,[plan[key][1] for plan in plans])
    return script


def forward(reader,mask,i,d,script,again=None):
    rng=signals(i,d)
    states={}
    preds={}
    paths={}
    if again is not None:
        states["turn5"]=again
        paths["turn5"]=fingerprint(again)
    for key in (RESTORE if again is not None else c.NODES):
        from_key,msgs=script[key]
        state=states.get(from_key)
        assert (state is None)==(key=="opening")
        limit=c.BUDGET if state is None else c.LIMIT
        preds[key],after=ask(reader,mask,msgs,rng,limit,state,greedy=state is not None)
        if state is not None:
            assert fingerprint(state)==paths[from_key]
        states[key]=after
        paths[key]=fingerprint(after)
    if again is None:
        # The first serial question shares one direct question per row.
        for j,z in enumerate(preds["turn3"]):
            assert z==preds["ask"+str(j%3)][j]
    return preds,paths,states["turn5"]


def fetch(p,cfg,panel):
    q=p/(panel+".json")
    r=read(q)
    tape=read(q.with_suffix(".private"))
    assert r["proof"]==digest(q.with_suffix(".private")) and r["settings"]==signature(cfg)
    assert r["marks"]==assess(panel,tape)
    assert r["panel"]==panel
    for d in c.DRAWS:
        path=p/(panel+str(d)+".pt")
        assert digest(path)==r["state"][str(d)]
    return tape,r


def lesson(p,cfg,reader,mask,panel):
    doc=p/(panel+".json")
    if not doc.exists():
        script=scripts(panel)
        tape,trace,seals={},{},{}
        start=time.monotonic()
        for d in c.DRAWS:
            t,log,state=forward(reader,mask,cfg["seed"],d,script)
            t1=str(d)
            tape[t1]=t
            trace[t1]=log
            path=p/(panel+t1+".pt")
            if not path.exists():
                atomic(path,lambda q:torch.save(state,q))
            assert fingerprint(torch.load(path,weights_only=True,map_location="cpu"))==log["turn5"]
            seals[t1]=digest(path)
        elapsed=time.monotonic()-start
        private(doc.with_suffix(".private"),tape)
        store(doc,dict(panel=panel,settings=signature(cfg),proof=digest(doc.with_suffix(".private")),
             trace=trace,state=seals,seconds=elapsed,marks=assess(panel,tape)))
    return fetch(p,cfg,panel)


def result(p,cfg):
    data={key:fetch(p,cfg,key) for key in c.PANELS}
    left,right=data.values()
    for d in ("0","1"):
        for key in ("opening","break","title","maybe","edit"):
            assert left[0][d][key]==right[0][d][key]
            assert left[1]["trace"][d][key]==right[1]["trace"][d][key]
    return dict(settings=digest(p/"settings.json"),panels={k:digest(p/(k+".json")) for k in c.PANELS},
                totals={k:r["marks"]["summary"] for k,(_,r) in data.items()})


def restart(p,cfg,reader,mask):
    assert result(p,cfg)==read(p/"result.json")
    proof={}
    for panel in c.PANELS:
        tape,info=fetch(p,cfg,panel)
        for d in c.DRAWS:
            path=p/(panel+str(d)+".pt")
            state=torch.load(path,weights_only=True,map_location="cpu")
            trace=info["trace"][str(d)]
            assert fingerprint(state)==trace["turn5"]
            t,m,_=forward(reader,mask,cfg["seed"],d,scripts(panel),state)
            assert t=={k:tape[str(d)][k] for k in RESTORE}
            assert m=={k:trace[k] for k in ("turn5",*RESTORE)}
            proof[path.stem]=c.signature([t,m])
    r=dict(result=digest(p/"result.json"),resumes=proof,n=c.N*len(RESTORE)*len(proof))
    write(p/"restart.json",r)
    print(cfg["arm"],cfg["seed"],cfg["version"],"restart",r["n"],flush=True)


def retention(h,p,cfg,reader,mask):
    a,i,k=cfg["arm"],cfg["seed"],cfg["version"]
    q=origin(h,a,i)
    assert k!="prior" and read(p/"restart.json")["result"]==digest(p/"result.json")
    evidence=[]
    for name in PREVIOUS:
        old.sample(h,a,i,k,p,name,reader,mask,cfg)
        tables=[old.paper(where,name,read(where/"settings.json"))[1]["data"]["totals"] for where in (q,p)]
        orig,new=tables
        cols=("valid","immediate","later","edit","keep","item","job","line","success") if name in old.PANELS else tuple(x for x in orig if x!="n")
        assert orig["n"]==new["n"]
        for col in cols:
            loss=(orig[col]-new[col])*100
            evidence.append(dict(panel=name,measure=col,n=orig["n"],before=orig[col],after=new[col],
                    passed=int(loss<=2*orig["n"])))
        print(name,"retained",sum(x["passed"] for x in evidence),len(evidence),flush=True)
    write(p/"retention.json",dict(previous=digest(q/"result.json"),current=digest(p/"result.json"),
          grades=evidence,passed=int(all(x["passed"] for x in evidence)),
          panels={name:digest(p/(name+".json")) for name in PREVIOUS}))


@torch.inference_mode()
def run(h,a,i,k,mode):
    reader,port,info=examine_weights(h,a,i,k)
    cfg=settings(a,i,k,info)
    p=folder(h,a,i,k)
    if mode=="independent":
        p.mkdir(exist_ok=True)
        write(p/"settings.json",cfg)
        for key in c.PANELS:
            _,d=lesson(p,cfg,reader,port.mask,key)
            print(a,i,k,key,d["marks"]["summary"],flush=True)
        write(p/"result.json",result(p,cfg))
    else:
        assert read(p/"settings.json")==cfg
        if mode=="restart":
            restart(p,cfg,reader,port.mask)
        else:
            retention(h,p,cfg,reader,port.mask)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=c.PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=c.VARIANTS)
    cli.add_argument("mode",choices=("independent","restart","retention"))
    run(**vars(cli.parse_args()))
