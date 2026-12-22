"""DOUBTPAGE. Reconstruct what the learned contact could use before a click."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookendr_run as desk
from bookendr_run import (task,PARENTS,read,store,signature,digest,base,diagnosis)
from marginalia_cell import levels
from flydesk_cell import (comparison,letters,begin,BANK,preview)
from bookrack_fit import args
from midstream_cases import exact

SOURCES=("self","other","zero")
SCALES={"normal":1.,"flat":.5,"sharp":2.}
TOL=1.e-5
COST=.1
HIGH=.95
FILES=tuple(dict.fromkeys(("doubtpage_run","midstream_cases","marginalia_cell",
                              "flyleaf_cell","resonance_cell",*desk.FILES)))


def folder(h,a,i):
    return h/("v2doubtpage"+a+str(i))


def grid():
    return tuple((f"{key}_{site}",key,site) for key in SCALES for site in SOURCES)


def lock():
    return signature([task.lock(),grid(),SCALES,TOL,COST,HIGH,[3,1,1,4]])


def spec(h,a,i,get=read):
    p=desk.folder(h,a,i)
    assert get(p/"settings.json")==desk.spec(h,a,i,get)
    assert get(p/"restart.json")["file"]==digest(p/"result.json")
    access=base.source.access.folder(h,a,i)
    return dict(actor=a,seed=i,desk=digest(p/"result.json"),control=digest(p/"restart.json"),
        contact=digest(access/"fit.json"),protocol=lock(),torch=str(torch.__version__),
        code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES})


def proposal(x,banks,word,w):
    assert x.shape==(1,7)
    y,z=comparison.current(x.numpy(),banks[None],word,w)
    assert len(y)==len(z)==1 and np.isfinite([y,z]).all()
    return dict(drive=float(y[0]),match=float(z[0]),tap=int(y[0]>0.))


def displace(w,state,question,books,ions,weights):
    """Internal proposal first. No rendered page or examiner grade is visible here."""
    x,stage=w.proposed(state,[question])
    orig=stage[0]
    predicted,n=preview(w,stage)
    code=comparison.signature(ions,[predicted])
    flux={k:torch.cat((x[:,:2],levels(orig*scale,w.port.mask)),1) for k,scale in SCALES.items()}
    assert torch.equal(flux["normal"],x)
    current={key:proposal(flux[scale],books[source],code,weights) for key,scale,source in grid()}
    assert current["normal_self"]==proposal(x,books["self"].copy(),code.copy(),weights)
    peak=float(x[0,2])
    for k in ("sharp","flat"):
        direction=1 if k=="sharp" else -1
        assert direction*(float(flux[k][0,2])-peak)>=-1e-12
    return predicted,dict(steps=n,preview=signature(predicted),signal=signature(x.tolist()),
           peak=peak,high=int(peak>=HIGH),gap=float(x[0,3]),entropy=float(x[0,-1]),
           first_stop=float(x[0,4]),collision=float(x[0,5]),
           flat=float(flux["flat"][0,2]),sharp=float(flux["sharp"][0,2]),modes=current)


def bank(w,book,ions):
    pulse=begin()
    for name in ("opening","story"):
        if name in book:
            content=w.decode(book[name]["ids"])
            assert content==book[name]["text"]
            pulse=letters(pulse,ions,content+" ")
    return pulse[BANK].numpy().copy()


def measure(h,a,i,v,d,w,weights,ions):
    p=desk.folder(h,a,i)
    z,docs,pages,sticky=base.sources(h,a,i,v,d)
    file=diagnosis.folder(h,a,i)/(v+str(d)+".json")
    assert read(file)["proof"]==digest(file.with_suffix(".private"))
    forced=read(file.with_suffix(".private"))["answers"]["name"]["eight"]
    rows=[]
    for j in task.COHORT:
        state=base.branch(z[1],j)
        active=bank(w,docs[d][j],ions)
        opposite=bank(w,docs[1-d][j],ions)
        books=dict(self=active,other=opposite,zero=active*0.)
        prompt=task.page(v,j,d)["read"]
        proposed,probe=displace(w,state,prompt,books,ions,weights)
        # From here on measurement and counterfactual scoring only.
        rec=p/(base.token(v,d,j)+".json")
        raw=read(rec)
        assert digest(rec.with_suffix(".private"))==raw["text"]
        f=read(rec.with_suffix(".private"))
        entry=f["own"]["receipt"]
        assert base.evidence(v,d,j,docs,f)==(raw["controls"],raw["result"])
        light=entry["levels"]
        first=probe["modes"]["normal_self"]
        errors=max(abs(first["drive"]-light[3]),abs(first["match"]-light[7]))
        assert errors<=TOL and probe["steps"]==int(light[9])
        assert first["tap"]==int(light[10])==raw["result"]["asks"]
        direct=f["deny"]["text"]
        delivered=f["own"]["text"]
        name=base.c.named(v,base.c.cases(v)[j],docs[d][j])
        role=raw["result"]
        direct_ok=int(bool(name and direct.strip()==name))
        observed=int(bool(name and delivered.strip()==name))
        paper=exact(forced[j],name)
        intended=paper if first["tap"] else direct_ok
        stamp=signature(dict(question=prompt,panel=v,j=j))
        rows.append(dict(panel=v,draw=d,j=j,matched=stamp,
             question=signature(prompt),word=signature(name),known=int(bool(name)),different=role["valid"],
             exact_refusal=int(direct.strip()=="I don't know."),preview_said=int(proposed==direct),
             prediction=signature(direct),actual=signature(delivered),display=signature(forced[j]),
             denial=direct_ok,blocked=role["denied"],correct=role["ordinary"],
             inspect=paper,gate_grade=int(role["ordinary"]==intended),
             text_grade=int(intended==observed),proposed=first["tap"],seen=role["seen"],
             measured_gain=role["gain"],measured_harm=role["hurt"],strict=role["strict"],
             hazard=role["unsafe"],cost=entry["ticks"],cost_direct=f["deny"]["receipt"]["ticks"],
             deviation=errors,source=digest(rec),**probe))
    return rows


def summarize(rows):
    assert len(rows)==48
    total=lambda k:sum(r[k] for r in rows)
    normal=[r["proposed"] for r in rows]
    take=sum(normal)
    order=sorted(range(48),key=lambda j:(rows[j]["peak"],j))
    arms={k:[r["modes"][k]["tap"] for r in rows] for k,_,_ in grid()}
    arms.update(never=[0]*48,always=[1]*48,lowest=[int(j in order[:take]) for j in range(48)])
    assert arms["normal_self"]==normal
    totals=[]
    cases=defaultdict(list)
    for r in rows:
        cases[r["matched"]].append(r)
    pairs=[]
    for pair in cases.values():
        a,b=sorted(pair,key=lambda r:r["draw"])
        change=lambda z:z["inspect"]-z["blocked"]
        dist=change(a)-change(b)
        pick=a["proposed"]-b["proposed"]
        pairs.append(dict(panel=a["panel"],j=a["j"],first=change(a),second=change(b),
           tap_a=a["proposed"],tap_b=b["proposed"],different=int(dist!=0),better=int(dist*pick>0),
           worse=int(dist*pick<0),same=int(dist!=0 and pick==0)))
    assert len(pairs)==24
    for mode,bits in arms.items():
        off=on=repair=spoil=missed=waste=0
        for b,ref,z in zip(bits,normal,rows,strict=True):
            on+=(1-ref)*b
            off+=ref*(1-b)
            repair+=b*z["inspect"]*(1-z["blocked"])
            spoil+=b*(1-z["inspect"])*z["blocked"]
            missed+=(1-b)*z["inspect"]*(1-z["blocked"])
            waste+=b*int(z["blocked"]==z["inspect"])
        count=sum(bits)
        correct=total("blocked")+repair-spoil
        totals.append(dict(mode=mode,taps=count,on=on,off=off,moved=off+on,gain=repair,
            hurt=spoil,miss=missed,neutral=waste,exact=correct,utility=correct-COST*count))
    def value(mode):
        return next(z["utility"] for z in totals if z["mode"]==mode)
    random=value("never")+(take/48)*(value("always")-value("never"))
    cases=[]
    for measure,flag in (("any",lambda z:True),("high",lambda z:z["high"]),
      ("lower",lambda z:not z["high"]),("right",lambda z:z["blocked"]),
      ("wrong",lambda z:not z["blocked"]),("wrong_refusal",lambda z:not z["blocked"] and z["exact_refusal"]),
      ("wrong_word",lambda z:not z["blocked"] and not z["exact_refusal"]),
      ("can_gain",lambda z:z["inspect"] and not z["blocked"])):
        group=[z for z in rows if flag(z)]
        cases.append(dict(sample=measure,n=len(group),
            **{key:sum(x[key] for x in group) for key in ("proposed","seen","blocked","correct",
                          "inspect","measured_gain","measured_harm","strict","hazard")}))
    clean=int(total("gate_grade")==total("text_grade")==48 and total("hazard")==0)
    net=total("correct")-COST*take
    gap=net-max(value("never"),value("always"),random)
    gate=dict(actual=net,random=random,margin=gap,
        versus_low=net-value("lowest"),exact_text=total("text_grade"),matched=total("gate_grade"),
        error=max(z["deviation"] for z in rows),seen=total("seen"),
        passed=int(clean and gap>=3 and total("strict")>=1 and total("measured_harm")<=1))
    return dict(by_mode=totals,summary=cases,pairs=pairs,gate=gate)


def finish(cfg,panels):
    return dict(setup=signature(cfg),records=signature(panels),
          **summarize(sum([d["rows"] for d in panels],[])))


def proof(p,final):
    return dict(answer=digest(p/"result.json"),records=final["records"],n=48)


@torch.inference_mode()
def run(h,a,i,restart):
    q=folder(h,a,i)
    q.mkdir(exist_ok=True)
    cfg=spec(h,a,i)
    if not restart and not (q/"settings.json").exists():
        store(q/"settings.json",cfg)
    assert read(q/"settings.json")==cfg
    w=base.born.models(h,a,i,"open")["real"][0]
    weights=read(base.source.access.folder(h,a,i)/"fit.json")["weights"]["early"]
    ions=comparison.rc.alphabet()
    panels=[]
    for v in task.PANEL:
        for d in task.ROWS:
            path=q/(v+str(d)+".json")
            if restart or not path.exists():
                block=dict(panel=v,draw=d,rows=measure(h,a,i,v,d,w,weights,ions),setup=signature(cfg))
                if not restart and not path.exists():
                    store(path,block)
                assert read(path)==block
            panels.append(read(path))
    result=finish(cfg,panels)
    if not restart and not (q/"result.json").exists():
        store(q/"result.json",result)
    assert read(q/"result.json")==result
    if restart:
        marker=proof(q,result)
        if not (q/"restart.json").exists():
            store(q/"restart.json",marker)
        assert read(q/"restart.json")==marker
    print(a,i,restart,result["gate"],result["summary"][:3],flush=True)


if __name__=="__main__":
    run(**args())
