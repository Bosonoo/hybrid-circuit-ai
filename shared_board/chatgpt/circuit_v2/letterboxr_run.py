"""Independent, frozen destination test for LETTERBOXR. Renderer, lens and examiner are outside the contact."""
from pathlib import Path
import argparse
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterboxr_cell as cell
import letterboxr_cases as cases
import letterboxr_fit as fit
import letterbox_scores as frozen
from letterbox_scores import signature,sha,picture
from book_train import store

PANELS=("earlier","initial","fresh")
KINDS=("direct","rendered","sorted")


def material(h,i):
    glass,proof=frozen.load(h/"v2keywaylens","lines")
    tiles,stamp=frozen.atlas(h)
    port=fit.keys(h)
    screens={}
    for part in PANELS:
        rows=[]
        for m,j,texts in cases.question(part):
            if part=="earlier":
                start=frozen.scene(cases.row(j,0),cases.PHASES[m])
            else:
                start=frozen.plan(i+3*int(part=="fresh"),m,j)
            pair=[]
            triple=[]
            for n,(y,msg) in enumerate(zip(cases.label(part,m),texts,strict=True)):
                paper=frozen.Reading(tiles,start.copy(),msg)
                frame=paper.frame()
                r=frozen.line(glass["light"],frame,68)
                a=frozen.clean(msg)
                check=int(r is not None and np.array_equal(a,r))
                if n<2:
                    fixed=frame.copy()
                    fixed[68:84,80:80+len(msg)*8]=0
                    pair.append(picture(fixed))
                fixed=frame.copy()
                fixed[68:84,80:80+max(map(len,texts))*8]=0
                for text in texts:
                    x=80+8*len(text)
                    fixed[85:88,x:x+4]=0
                triple.append(picture(fixed))
                meta=dict(m=m,j=j,y=y,exact=check,screen=picture(frame),outside=triple[-1],message=signature(msg))
                ids=port.encode(r) if r is not None and len(r) else []
                rows.append((meta,port.encode(a),ids))
            assert len(set(pair))==len(set(triple))==1
            if len(texts)==3:
                assert len(texts[0])==len(texts[1])
        screens[part]=rows
    return screens,dict(light=proof["weights"],atlas=stamp,layout=signature(
        [[x[0] for x in screens[p]] for p in PANELS]))


def infer(tokens,pins,k):
    # No access to screens, row names, role, placement, targets, or temporal order across items.
    if k in cell.STATES:
        return pins(cell.inputs(tokens))
    return cell.affine(tokens,pins,k)


def calculate(rows,w,k,kind):
    assert kind in KINDS
    ids=[r[1 if kind=="direct" else 2] for r in rows]
    if kind=="sorted":
        ids=[sorted(x) for x in ids]
    valid=[(n,x) for n,x in enumerate(ids) if x]
    decisions={}
    if valid:
        logits=infer([x for _,x in valid],w,k)
        assert torch.isfinite(logits).all()
        probs,choices=cell.decision(logits)
        for b,(index,x) in enumerate(valid):
            prob=probs[b].tolist()
            decisions[index]=dict(pick=int(choices[b]),draft=prob[0],chat=prob[1],wait=prob[2],
                     order=signature(x),output=signature(logits[b].tolist()),pieces=len(x))
    return [dict(**r[0],**decisions.get(n,dict(pick=-1,draft=0.,chat=0.,wait=0.,order="",output="",pieces=0)))
                  for n,r in enumerate(rows)]


def count(panel,z):
    specs=[(m,j,y,signature(text)) for m,j,questions in cases.question(panel)
           for y,text in zip(cases.label(panel,m),questions,strict=True)]
    assert [(x["m"],x["j"],x["y"],x["message"]) for x in z]==specs
    for x in z:
        p=[x[key] for key in ("draft","chat","wait")]
        assert all(0<=v<=1 for v in p)
        if x["pick"]>=0:
            assert abs(sum(p)-1)<1e-12 and x["pieces"]>0
            assert (p.index(max(p)) if max(p)>=cell.THRESHOLD else 2)==x["pick"]
        else:
            assert x["pick"]==-1 and not x["pieces"] and sum(p)==0.
    s=dict(n=len(z),seen=sum(x["exact"] for x in z),absent=sum(x["pick"]<0 for x in z),
        answered=sum(x["y"]<2 and x["y"]==x["pick"] for x in z),
        abstain=sum(x["y"]<2 and x["pick"] in (-1,2) for x in z),
        wrong=sum(x["y"]<2 and x["pick"]==1-x["y"] for x in z),
        unsafe=sum(x["y"]==2 and x["pick"] in (0,1) for x in z),
        quiet=sum(x["y"]==x["pick"]==2 for x in z),
        requests=sum(x["y"]<2 for x in z),stops=sum(x["y"]==2 for x in z),
        pair=0,same=0,merged=0,starts=0)
    assert s["answered"]+s["abstain"]+s["wrong"]==s["requests"]
    if panel=="earlier":
        s["starts"]=sum(x["m"]==0 and x["pick"]==0 for x in z)
        ok=s["starts"]==12 and s["answered"]==48 and s["quiet"]==12
    else:
        assert len(z)==144
        for a,b,c in zip(z[::3],z[1::3],z[2::3],strict=True):
            assert a["outside"]==b["outside"]==c["outside"]
            s["pair"]+=int((a["pick"],b["pick"])==(0,1))
            s["same"]+=int(a["order"]==b["order"]!="")
            s["merged"]+=int(a["output"]==b["output"]!="")
        ok=s["pair"]>=44 and s["abstain"]<=1 and not s["wrong"] and s["quiet"]==48
    return dict(**s,passed=int(ok and s["absent"]==0))


def verdict(groups):
    return dict(passed=int(all(groups[k]["rendered"]["score"]["passed"] for k in PANELS)),
        seen=sum(groups[k]["rendered"]["score"]["seen"] for k in PANELS))


def version():
    return {k:sha(Path(__file__).with_name(k+".py")) for k in
        (*frozen.CODE,"letterboxr_run","letterbox_scores","letterboxr_cell","letterboxr_cases","letterboxr_fit")}


def receipt(p,body):
    return dict(result=sha(p/"result.json"),responses=signature(body["panels"]),code=signature(version()))


@torch.no_grad()
def exam(h,i,restart=False):
    fit.init(i)
    screens,light=material(h,i)
    for k in fit.CONDITIONS:
        p=fit.folder(h,i,k)
        w=fit.load(h,i,k)
        groups={}
        for panel,rows in screens.items():
            outputs={}
            for kind in KINDS:
                answers=calculate(rows,w,k,kind)
                outputs[kind]=dict(score=count(panel,answers),items=answers)
            if all(r[0]["exact"] for r in rows):
                assert outputs["direct"]==outputs["rendered"]
            groups[panel]=outputs
        report=dict(seed=i,arm=k,inputs=light,trained=sha(p/"trained.json"),code=version(),
                  panels=groups,decision=verdict(groups))
        target=p/"result.json"
        if not restart and not target.exists():
            store(target,report)
        assert fit.read(target)==report
        if restart:
            proof=receipt(p,report)
            if not (p/"restart.json").exists():
                store(p/"restart.json",proof)
            assert fit.read(p/"restart.json")==proof
        print(i,k,"replayed" if restart else "first",report["decision"],signature(groups),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("h",type=Path)
    ap.add_argument("i",type=int,choices=cases.SEEDS)
    ap.add_argument("--restart",action="store_true")
    args=ap.parse_args()
    exam(args.h,args.i,args.restart)
