"""Frozen reading of one current owner message. No device actions."""
import sys
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
from pathlib import Path
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import draftroom_cases as cases
import countermandr_run as historical
from countermandr_run import fit,old,eye,sha,read,store,signature
from letterboxr_cell import decision

LOCK="d735bf277e545027be751a8aebaf9c98bfadb0e38bef2342242fd323401123fb"
ARMS=(("inkwell","bag"),*((r,k) for r in cases.archive.ARMS for k in fit.CONDITIONS))
VIEWS=("direct","rendered","sorted")


def folder(h,i):
    return h/("v2draftroom"+str(i))


def code():
    return dict(historical.stamp(),**{k:sha(Path(__file__).with_name(k+".py")) for k in
        ("draftroom_cases","draftroom_run","deskglassr_cases","deskglass_cases","storyglass_cases",
         "joinline_cases","inkwell_cases","inkwell_cell","autograph_course","letterbox_scores")})


def parent(h,i,r,k,get=read):
    if r=="inkwell":
        return dict(origin=signature(cases.practice()),count=len(cases.practice()),source=eye.data.lock())
    p=fit.folder(h,i,k,r)
    mark=fit.check(p,fit.settings(i,k,r),get)
    assert get(p/"restart.json")==historical.receipt(p,get(p/"result.json"))
    return dict(origin=mark["flat"],count=mark["seen"],source=sha(p/"restart.json"))


def config(h,i,get=read):
    assert i in (1,2,3) and LOCK==cases.seal()
    return dict(seed=i,questions=LOCK,salt=cases.SEED,software=str(torch.__version__),code=code(),
                 parents={r+"_"+k:parent(h,i,r,k,get) for r,k in ARMS},overlap=cases.split(),
                 alphabet=fit.base.ALPHABET,threshold=eye.cell.THRESHOLD,steps=0)


def material(h,i,port):
    optics,proof=eye.load(h/"v2keywaylens","lines")
    tiles,ref=eye.atlas(h)
    scenes={}
    for l,part in enumerate(cases.PANELS):
        group=[]
        for j,options in cases.blocks(part):
            xy=eye.layout(cases.SEED+53*i,l*32+j,i-1)
            rows=[]
            for y,text in options:
                frame=eye.Reading(tiles,xy.copy(),text).frame()
                sample=eye.line(optics["light"],frame,68)
                direct=eye.clean(text)
                exact=int(sample is not None and np.array_equal(sample,direct))
                ids=port.encode(direct)
                seen=port.encode(sample) if sample is not None and len(sample) else []
                tags=dict(j=j,y=y,exact=exact,message=signature(text),screen=eye.picture(frame),
                          outside=eye.picture(historical.without_line(frame,len(text))),bag=signature(sorted(ids)))
                rows.append((tags,ids,seen))
            if part in cases.TEST:
                assert rows[0][1]!=rows[1][1] and sorted(rows[0][1])==sorted(rows[1][1])
                assert len({r[0]["outside"] for r in rows})==1 and len({r[0]["screen"] for r in rows})==3
                assert rows[0][0]["bag"]==rows[1][0]["bag"]
            group.extend(rows)
        scenes[part]=group
    return scenes,dict(lens=proof["weights"],atlas=ref,screens=signature([x[0] for y in scenes.values() for x in y]))


def score(tables):
    sums=[]
    for panel in cases.PANELS:
        rec=tables[panel]
        for view in VIEWS:
            series=rec[view]
            counts=cases.summary(panel,series)
            if view=="rendered":
                if counts["seen"]==counts["n"]:
                    assert series==rec["direct"]
            if view=="sorted" and panel in cases.TEST:
                for j in range(0,len(series),3):
                    x,y=series[j:j+2]
                    if x["exact"] and y["exact"]:
                        assert x["order"]==x["bag"]==y["order"]
                        assert x["pick"]==y["pick"]
                        assert abs(x["draft"]-y["draft"])<1.e-6
            sums.append(dict(view=view,**counts))
    return sums


def result(tables):
    values={}
    for name,bundle in tables.items():
        v=score(bundle)
        values[name]=dict(totals=v,**cases.gate(v))
    base=values["inkwell_bag"]
    def number(v,panel):
        return next(r["complete"] for r in v["totals"] if r["view"]=="rendered" and r["panel"]==panel)
    for v in values.values():
        margin=min(number(v,k)-number(base,k) for k in cases.TEST)
        v.update(margin=margin,passed=int(v["agreed"] and margin>=16))
    return values


def receipt(path,r):
    return dict(source=sha(path/"result.json"),tables=signature(r["tables"]),
                count=sum(len(z) for x in r["tables"].values() for t in x.values() for z in t.values()))


def keep(path,t):
    if not path.exists():
        store(path,t)
    assert t==read(path)


def old_match(h,i,table):
    # DESKGLASS has the same 8 historical requests on all manuscripts.
    # Only examine already closed parents. No trial label is fed into the route.
    n=0
    for a in ("barebriefbase","bareequalres","onceballadlarge"):
        p=h/("v2deskglass"+a+str(i))
        if not (p/"result.json").exists():
            continue
        for x in p.glob("add????_own.json"):
            j=int(x.stem[6])
            record=read(x)
            light=record["record"]["initial"]
            if len(light)<3:
                continue
            target=table["old"]["rendered"][j]
            assert max(abs(v-target[k]) for v,k in zip(light[:3],("draft","chat","wait"),strict=True))<1e-6
            assert record["counts"]["route"]==target["pick"]
            n+=1
    return n


@torch.no_grad()
def run(h,i,phase):
    assert not sys.flags.optimize and sys.flags.isolated
    assert phase in ("first","again")
    fit.init(i)
    p=folder(h,i)
    again=phase=="again"
    p.mkdir(exist_ok=True)
    if again:
        assert (p/"result.json").exists()
    start=time.monotonic()
    cfg=config(h,i)
    keep(p/"settings.json",cfg)
    port=fit.keys(h)
    screens,proof=material(h,i,port)
    tables={}
    for r,k in (ARMS[::-1] if again else ARMS):
        if r=="inkwell":
            weights,_,_=eye.cell.train(port,cases.practice())
        else:
            weights=fit.load(h,i,k,r)
        panels={t:{v:old.calculate(rows,weights,k,v) for v in VIEWS} for t,rows in screens.items()}
        if r=="inkwell":
            for t in panels:
                for u,(_,ids,_) in zip(panels[t]["direct"],screens[t],strict=True):
                    levels=(eye.cell.GAIN*(eye.cell.words(ids)@weights)).softmax(-1)
                    assert u["pick"]==eye.choice(levels)
                    assert abs(u["draft"]-float(levels[0]))<1e-10
        tables[r+"_"+k]=panels
    decisions=result(tables)
    obj=dict(settings=sha(p/"settings.json"),proof=proof,tables=tables,decisions=decisions)
    keep(p/"result.json",obj)
    if again:
        keep(p/"restart.json",receipt(p,obj))
    keep(p/(phase+".json"),dict(seconds=time.monotonic()-start,digest=sha(p/"result.json")))
    for r,k in ARMS:
        d=decisions[r+"_"+k]
        print(i,phase,r,k,d["seen"],d["starts"],d["passed"],[(t["active"],t["wrong"],t["unsafe"],t["complete"])
              for t in d["totals"] if t["view"]=="rendered" and t["panel"] in cases.TEST],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
