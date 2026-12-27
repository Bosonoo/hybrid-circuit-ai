"""Run the held comparisons through the unchanged addressing signal and the two new variants."""
from pathlib import Path
from collections import defaultdict
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from farthread_fit import (ref,load,featurise,initial,measures,torch,studio,EXTRA,TRIAL,ARMS,path,
                            fingerprint,read,sha,pin,Insert,guard,cases)
from farthread_counts import summarize,verify,PORTS
from loom_scores import export


def paired(scores,chosen,table):
    def unique(p,k):
        return int(p[k]>torch.cat((p[:k],p[k+1:])).max())
    rows=[]
    for n,(panel,j,a,b,blind)in enumerate(table):
        def single(line,other,k):
            index=cases.offset(line[1],line[2])
            rival=cases.offset(line[1],other[2])
            return (unique(scores[k],index),unique(chosen[k],index),
                    float(scores[k,index]-scores[k,rival]))
        x,u,d1=single(a,b,n*2)
        y,v,d2=single(b,a,n*2+1)
        rows.append(dict(panel=panel,j=j,kind=a[0],same=blind,a=x,b=y,q1=u,q2=v,
                         first=round(d1*1.e6),second=round(d2*1.e6),drift=round((d1+d2)*1.e6),
                         score=x*y,address=u*v,reversed=int(d1>0 and d2>0)))
    return rows


@torch.no_grad()
def trial(home,i,data):
    record=ref(i)
    actor=studio.load_model(home,i,"mixed")
    actor.surface.mem={}
    base=actor.net.floor
    tasks=list(cases.rows(i))
    prompts=[x[1]for k,j,a,b,w in tasks for x in (a,b)]
    raw=actor.surface.lines(prompts)
    assert all(cases.parts(t)==actor.surface.parse(t)for t in prompts)
    z,addr=initial(base,raw)
    a,p,q,r=base.activity(raw)
    assert torch.equal(addr,a)
    h1=pin({k:sha(Path(__file__).with_name(k+".py"))for k in ("farthread_sites","farthread_counts")})
    for arm in PORTS:
        tag=dict(**record,arm=arm,inspect=h1)
        active=arm in ARMS
        if active:
            extra,summary=load(home,i,arm)
            d=path(home,i,arm)
            early=read(d/"pre.json")
            cfg=summary["cfg"]
            details=dict(**cfg["course"],total=cfg["coefficients"],replay=summary["replay"],steps=TRIAL,
                        input_hash=cfg["input_hash"],initial=cfg["first"],checkpoint=early["mark"]["file"],
                        final=summary["mark"]["file"],model=fingerprint(extra.state_dict()),
                        pre_ms=round(early["seconds"]*1000),fit_ms=round(summary["seconds"]*1000))
            change=extra(raw[0],raw[2])
            block=Insert(base,extra)
        else:
            details=dict(word=0,anchor=0,source="",batch="",selection="",unique=0,
                         total=52605371,replay=0,steps=0,input_hash="",initial="",checkpoint="",
                         final="",model=tag["writer"],pre_ms=0,fit_ms=0)
            change=torch.zeros_like(z)
            block=base
        scores,chosen,query=measures(z,change,addr,raw[2])
        a2,p2,q2,r2=block.activity(raw)
        assert torch.equal(a2,a)and torch.equal(p2,p)and torch.equal(q2,query)
        if not active:assert torch.equal(q2,q) and torch.equal(r2,r)
        for row in paired(scores,chosen,tasks):
            if row["same"] and arm!="long":assert abs(row["drift"])<=100
            data["sites"].append(dict(seed=i,arm=arm,**row))
        data["fits"].append(dict(**tag,**details,score_hash=fingerprint((scores,chosen,query,r2))))
    assert fingerprint(actor.net.state_dict())==record["writer"]


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    data=defaultdict(list)
    for i in (1,2,3):
        if all((path(home,i,a)/"fit.json").is_file()for a in ARMS):
            guard(home)
            trial(home,i,data)
    data.update(summarize(data))
    export(data,"farthread")
    verify()
