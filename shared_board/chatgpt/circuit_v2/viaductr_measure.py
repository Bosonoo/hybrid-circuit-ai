"""VIADUCTR. Frozen six-hop exam, action-independent probes, repeat and export."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import viaductr_counts as totals
from viaductr_fit import torch,lab,load,load_base,path,files,c,studio,fingerprint,guard,read,save,pin,sha,DECK
from report import output


def sources():
    return {**files(),**{n:sha(Path(__file__).with_name(n+".py"))for n in
               ("viaductr_measure","viaductr_counts","viaduct_counts")}}


def history(layer,surf):
    tests=c.retained()
    prompts=surf.lines([x for x,v in tests])
    m=layer(layer.initial(len(tests)),prompts)[0]
    start=lab.code(surf,[[t[0]for t in pair]for _,pair in tests])[:,:,:64]/8.
    words=[w for _,pair in tests for v in pair for w in v[1:]]
    gold=surf.desired(words).view(len(tests),2,2,6)
    codes=lab.single(start,m)
    second=lab.single(lab.F.normalize(codes[:,:,:64],dim=-1,eps=1.e-4),m)
    data=torch.stack([lab.decode(layer,v)for v in (codes,second)],2)
    ok=lab.success(data,gold)
    return dict(bits=ok.int().tolist(),evidence=fingerprint((data,m)))


def deposit(s,f,b,label):
    updates=[]
    for turn in zip(*(c.text(facts,label)for facts,p in b),strict=True):
        x=s.lines(turn)
        key,weight,*_=f.activity(x)
        updates.append((key,weight@x[1],weight.sum(-1,True),x))
    return lab.update(f,updates,"settle")


@torch.no_grad()
def exam(home,i,arm,orig,surface,back):
    t=time.monotonic()
    guard(home,t)
    d=path(home,i)/(arm+"_panel")
    assert d==d.resolve()
    d.mkdir(exist_ok=True)
    target=d/("repeat.json"if back else "exam.json")
    code=sources()
    layer=orig if arm=="before"else load(home,i,arm,orig)[0]
    sig=fingerprint(layer.state_dict())
    if target.exists():
        q=read(target)
        assert q["mark"]==pin(q["proof"])and q["proof"]["model"]==sig and q["proof"]["source"]==code
        if back:assert q["proof"]==read(d/"exam.json")["proof"]
        return
    def order(x):return x[::-1] if back else x
    out={}
    earlier=history(layer,surface)
    for depth in order(c.DEPTHS):
        for variant in order(c.PANEL):
            b=c.cases(depth,variant)
            setup=lab.setup(surface,b)
            m=deposit(surface,layer,b,variant)
            mark=fingerprint(m)
            result=lab.read_chain(m,layer,setup,"sharp")
            assert mark==fingerprint(m)
            out[f"{depth}_{variant}"]=result
        guard(home,t)
        if depth in (3,6):
            print("VIADUCTR",i,arm,depth,round(time.monotonic()-t,1),flush=True)
    assert fingerprint(layer.state_dict())==sig
    doc=dict(seed=i,arm=arm,deck=DECK,source=code,writer=studio.evidence(i,"mixed")["model"],
             model=sig,version=str(torch.__version__),earlier=earlier,results=out)
    if back:assert doc==read(d/"exam.json")["proof"]
    save(target,dict(proof=doc,mark=pin(doc),elapsed=time.monotonic()-t))


def grade(home):
    assert totals.DECK==DECK==c.digest()
    curve=[]
    fits=[]
    earlier=[]
    runs=[]
    items=[]
    for i in (1,2,3):
        original,s=load_base(home,i)
        for a in c.CHECK:
            tag=dict(seed=i,arm=a)
            layer=original
            if a!="before":
                layer,x,y=load(home,i,a,original)
                cfg=y["cfg"]
                fits.append(dict(**tag,author=cfg["author"],base=cfg["floor"],fixed=cfg["fixed"],
                    final=fingerprint(layer.state_dict()),deck=DECK,trained=cfg["trained"],effective=cfg["trained"]-33,
                    practice=cfg["text"],config=pin(cfg),start=x["mark"]["file"],weights=y["mark"]["file"],
                    pre_ms=round(x["seconds"]*1000),fit_ms=round(y["seconds"]*1000),replay=y["replay"]))
                for q in y["log"]:
                    curve.append(dict(**tag,j=q["j"],batch=q["batch"],n=q["n"],
                     **{k:round(q[k]*1.e7)for k in ("loss","direct","idle","drift","grad")},
                     model=q.get("model",""),optimizer=q.get("optimizer","")))
            d=path(home,i)/(a+"_panel")
            x,y=[read(d/(u+".json"))for u in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and x["mark"]==y["mark"]==pin(p)
            assert p["deck"]==DECK and p["source"]==sources() and p["seed"]==i and p["arm"]==a
            assert p["model"]==fingerprint(layer.state_dict())
            old=[]
            for j,((h1,p1),(h2,p2))in enumerate(p["earlier"]["bits"]):
                old.append(dict(**tag,j=j,h1=h1,h2=h2,p1=p1,p2=p2,ok=h1*h2*p1*p2,
                            mark=p["earlier"]["evidence"]))
            earlier+=old
            common=dict(**tag,deck=DECK,source=pin(p["source"]),writer=p["writer"],model=p["model"],
                        exam=x["mark"],replay=sha(d/"repeat.json"),older=pin(old),
                        first_ms=round(1000*x["elapsed"]),again_ms=round(1000*y["elapsed"]))
            for depth in c.DEPTHS:
                for panel in c.PANEL:
                    rows=[]
                    v=p["results"][f"{depth}_{panel}"]
                    for j in range(c.N):
                        both=slice(2*j,2*j+2)
                        scores=sum(v["hits"][both],[])
                        counts=sum(v["depths"][both],[])
                        u,w=v["links"][both]
                        rows.append(dict(**tag,depth=depth,panel=panel,j=j,cut=j%depth,synthetic=int(j>=24),
                          first=u,other=w,**{"hits"+str(k):n for k,n in enumerate(scores)},
                          **{"stop"+str(k):n for k,n in enumerate(counts)}))
                    items+=rows
                    runs.append(dict(**common,depth=depth,panel=panel,proof=v["proof"],records=pin(rows)))
    doc=dict(fits=fits,curve=curve,earlier=earlier,runs=runs,items=items)
    doc.update(totals.count(doc))
    for key,v in doc.items():
        for j in range(0,len(v),432):output(f"viaductr_{key}_{j//432+1:03d}.csv",v[j:j+432])
    totals.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="grade":grade(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        reverse=sys.argv[2]=="repeat"
        for tag in sys.argv[3:]:
            i=int(tag)
            original,s=load_base(home,i)
            for arm in (c.CHECK[::-1]if reverse else c.CHECK):exam(home,i,arm,original,s,reverse)
