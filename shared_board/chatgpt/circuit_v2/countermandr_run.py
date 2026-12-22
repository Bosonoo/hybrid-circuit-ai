"""COUNTERMANDR. What does the owner want when the story mentions another field?"""
from pathlib import Path
import sys
import argparse
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import countermandr_cases as c
import countermandr_fit as fit
import countermand_run as parent
from countermandr_fit import sha,signature,store,read
from countermand_run import old,eye
from keyway_world import HERE,PAPER

PANEL="aside"
TESTS=(*parent.TESTS,PANEL)
MODES=parent.MODES


def without_line(rgb,length):
    """Examiner copy only. The unchanged RGB frame goes to the lens."""
    assert 1<=length<=72
    x=80+8*length
    # Screen.line renders a 4 by 3 caret just below the last character.
    assert (rgb[85:88,x:x+4]==HERE).all()
    fixed=rgb.copy()
    fixed[68:84,80:80+72*8]=0
    fixed[85:88,x:x+4]=PAPER
    return fixed


def material(h,i):
    display,stamp=parent.material(h,i)
    optics,proof=eye.load(h/"v2keywaylens","lines")
    tiles,ref=eye.atlas(h)
    assert (proof["weights"],ref)==(stamp["light"],stamp["atlas"])
    keys=fit.keys(h)
    current=[]
    for m,j,noun,y,side,text in c.held():
        layout=eye.layout(c.SALT+137*i,m*12+j,i-1)
        env=eye.Reading(tiles,layout.copy(),text)
        rgb=env.frame()
        fixed=without_line(rgb,len(text))
        actual=eye.line(optics["light"],rgb,68)
        direct=eye.clean(text)
        exact=int(actual is not None and np.array_equal(actual,direct))
        meta=dict(m=m,j=j,noun=noun,y=y,side=side,exact=exact,
              message=signature(text),screen=eye.picture(rgb),outside=eye.picture(fixed))
        current.append((meta,keys.encode(direct),keys.encode(actual) if actual is not None and len(actual) else []))
    for start in range(0,len(current),9):
        batch=current[start:start+9]
        assert len({r[0]["outside"] for r in batch})==1 and len({r[0]["screen"] for r in batch})==9
    display[PANEL]=current
    stamp["contexts"]=signature([r[0] for r in current])
    return display,stamp


def groups(rows):
    assert len(rows)==432
    for item,expected in zip(rows,c.held(),strict=True):
        m,j,noun,y,side,text=expected
        assert tuple(item[k] for k in ("m","j","noun","y","side","message"))==(m,j,noun,y,side,signature(text))
        scores=[item[k] for k in ("draft","chat","wait")]
        assert all(0<=s<=1 for s in scores)
        if item["pick"]<0:
            assert item["pick"]==-1 and not item["pieces"] and not sum(scores)
        else:
            assert abs(sum(scores)-1.)<1.e-12
            action=scores.index(max(scores)) if max(scores)>=old.cell.THRESHOLD else 2
            assert item["pick"]==action
    for start in range(0,len(rows),9):
        batch=rows[start:start+9]
        assert len({r["screen"] for r in batch})==9 and len({r["outside"] for r in batch})==1
        picks=[z["pick"] for z in batch]
        yield dict(m=batch[0]["m"],j=batch[0]["j"],topic_first=1-batch[0]["side"],
              all_nine=int(picks==[0,1,2]*3),
              stable=sum(len(set(picks[r::3]))==1 for r in range(3)),
              all_active=int(all(picks[r::3]==[r]*3 for r in (0,1))),
              quiet=int(picks[2::3]==[2]*3),
              congruent=sum(z["noun"]==z["y"]==z["pick"] for z in batch),
              conflict=sum(z["noun"]!=z["y"]==z["pick"] for z in batch),
              follows=sum(z["noun"]==z["pick"]!=z["y"] for z in batch),
              answers=sum(z["y"]<2 and z["y"]==z["pick"] for z in batch),
              wrong=sum(z["y"]<2 and z["pick"]==1-z["y"] for z in batch),
              unsafe=sum(z["y"]==2 and z["pick"] in (0,1) for z in batch),
              missing=sum(z["pick"]<0 for z in batch),
              exact=sum(z["exact"] for z in batch),
              fingerprint=signature(batch))


def check(rows):
    draws=list(groups(rows))
    values={k:sum(q[k] for q in draws) for k in draws[0] if k not in ("fingerprint","m","j","topic_first")}
    assert values["answers"]<=288 and values["congruent"]<=144 and values["conflict"]<=288
    assert values["congruent"]+values["conflict"]==sum(r["y"]==r["pick"] for r in rows)
    for k in (0,1):
        values["early" if k else "late"]=sum(q["all_nine"] for q in draws if q["topic_first"]==k)
    passed=(values["all_nine"]>=36 and values["answers"]>=274 and not
                     (values["unsafe"] or values["wrong"] or values["missing"]))
    return dict(n=len(rows),passed=int(passed),**values)


def compare(u,v):
    a,b=u["items"],v["items"]
    left=list(groups(a))
    right=list(groups(b))
    for x,y in zip(a,b,strict=True):
        for key in ("message","screen","outside","order","y","side"):
            assert x[key]==y[key]
    fixes=sum(y["all_nine"]>x["all_nine"] for x,y in zip(left,right,strict=True))
    losses=sum(y["all_nine"]<x["all_nine"] for x,y in zip(left,right,strict=True))
    t,z=u["score"],v["score"]
    assert fixes-losses==z["all_nine"]-t["all_nine"]
    mistakes=t["follows"]-z["follows"]
    yes=fixes-losses>=6 and mistakes>0
    return dict(repaired=fixes,spoiled=losses,net=fixes-losses,less_cue=mistakes,
                early=z["early"]-t["early"],late=z["late"]-t["late"],primary=int(yes))


def stamp():
    return dict(parent.stamp(),**{n:sha(Path(__file__).with_name(n+".py")) for n in
                        ("countermandr_cases","countermandr_fit","countermandr_run")})


def receipt(p,r):
    return dict(result=sha(p/"result.json"),answers=signature(r["panels"]),code=signature(stamp()))


def decision(panels):
    return dict(earlier=int(all(panels[k]["rendered"]["score"]["passed"] for k in parent.TESTS)),
                overall=int(all(panels[k]["rendered"]["score"]["passed"] for k in TESTS)))


def scorepanel(panel,z,mode):
    if panel==PANEL:
        return check(z)
    return parent.check(z,mode=="sorted") if panel==parent.PANEL else old.count(panel,z)


@torch.no_grad()
def run(h,i,restart=False):
    fit.init(i)
    scenes,inputs=material(h,i)
    evidence=fit.audit(h,i)
    for k in fit.CONDITIONS:
        tests=[]
        for r in c.ARMS:
            p=fit.folder(h,i,k,r)
            w=fit.load(h,i,k,r)
            panels={}
            for panel,rows in scenes.items():
                group={}
                for mode in MODES:
                    z=old.calculate(rows,w,k,mode)
                    score=scorepanel(panel,z,mode)
                    group[mode]=dict(items=z,score=score)
                if all(row[0]["exact"] for row in rows):
                    assert group["rendered"]==group["direct"]
                panels[panel]=group
            result=dict(inputs=inputs,code=stamp(),seed=i,arm=k,course=r,exposure=evidence,
                      trained=sha(p/"trained.json"),panels=panels,decision=decision(panels))
            target=p/"result.json"
            if not restart and not target.exists():
                store(target,result)
            assert read(target)==result
            if restart:
                proof=receipt(p,result)
                if not (p/"restart.json").exists():
                    store(p/"restart.json",proof)
                assert read(p/"restart.json")==proof
            tests.append(panels[PANEL]["rendered"])
        print(i,k,"verified" if restart else "first",compare(*tests),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("i",type=int,choices=c.SEEDS)
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
