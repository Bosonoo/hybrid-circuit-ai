"""Check LIGHTBOXR with the original fixed actors and a new practice mix."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from almanac_scores import grade,labels,proof,have
from almanac_run import ACTIONS,TASKS,Pad,LIMIT
from lightboxr_fit import ADDED,inputs,signature,config,directory,digest,mark,STEPS,BATCH,WIRES
from lightbox_scores import fit as old_fit,replay
from lightboxr_run import EYES,OLD,SCENES,ACTUATED,setup,cases,images,FAMILIES


def fit(t,i):
    folder=directory(Path("."),i)
    if not have(folder/"settings.json"):
        return
    cfg=report.read(folder/"settings.json")
    assert cfg=={k:config(i,k) for k in WIRES}
    out={}
    same=set()
    for wire in WIRES:
        base=dict(seed=i,wire=wire)
        c=cfg[wire]
        t["settings"].append(dict(**{k:v for k,v in c.items() if k!="programs"},**c["programs"]))
        f=folder/(wire+".json")
        if not have(f):
            continue
        r=report.read(f)
        assert r["config"]==signature(c) and r["repeated"]==10
        assert r["sha"]==digest(report.DATA/folder/(wire+".f32"))
        log=r["updates"]
        assert list(range(1,STEPS+1))==[v["step"] for v in log] and r["through"]==STEPS
        for v in log:
            assert 0<=v["correct"]<=BATCH and np.isfinite(list(v.values())).all()
            t["updates"].append(dict(**base,**report.subset(v,"step lr loss norm correct")))
        t["fits"].append(dict(**base,**report.subset(r,"sha practice through seconds repeated"),
            first=log[0]["loss"],last=log[-1]["loss"],seen=STEPS*BATCH,weights=c["count"]))
        out[wire]=r["sha"]
        same.add(r["practice"])
    assert len(same)<=1
    return out if len(out)==2 else None


def benefit(graded,physical,prior):
    familiar=graded["local","familiar"]
    miss=graded["old","familiar"]["lines"]-familiar["lines"]
    lost=graded["old","familiar"]["all_six"]-familiar["all_six"]
    gap={s:min(graded["local",s]["lines"]-graded[w,s]["lines"] for w in (OLD,"scrambled"))
            for s in SCENES[1:]}
    gain={s:graded["local",s]["lines"]-graded["former",s]["lines"] for s in SCENES}
    minimum=min(graded["local",k]["all_six"] for k in SCENES)
    unsafe=max(physical[k]["bad"]-prior[k] for k in prior)
    return dict(minimum=minimum,familiar_lost=lost,lines_lost=miss,**gap,
        **{"gain_"+s:x for s,x in gain.items()},
        harm=unsafe,better=int(min(gap.values())>=25 and miss<=1),
        effect=int(min(gain[k] for k in ACTUATED)>=25 and gain["familiar"]>=-1 and gain["small"]>=-5 and unsafe<=0),
        language=int(minimum>=40 and lost<=2))


def inspect(t,family,i,weights,bank):
    origin=Path("v2almanac"+family+str(i))
    earlier=Path("v2lightbox"+family+str(i))
    folder=Path("v2lightboxr"+family+str(i))
    if not have(folder/"settings.json"):
        return
    evidence=report.read(earlier/"complete.json")
    parent=report.read(origin/"settings.json")
    p=report.read(folder/"settings.json")
    assert p==setup(parent,weights)
    cfg=report.read(Path("v2almanacfit"+family+str(i))/"settings.json")
    assert parent["fit"]==signature(cfg)
    base=dict(seed=i,family=family)
    t["actors"].append(dict(**base,source=signature(p),parent=p["prior"],**p["source"]))
    hashes={}
    graded={}
    physical={}
    exact_eyes=[]
    for wire in EYES:
        key=folder/(wire+"_glyphs.json")
        if not have(key):
            continue
        hashes[key.stem]=proof(key)
        grades=report.read(key)
        assert grades["setup"]==signature(p) and grades["eye"]==wire and len(grades["scores"])==10
        for j,g in enumerate(grades["scores"]):
            assert len(set(g["errors"]))==len(g["errors"])==95-g["exact"] and set(g["errors"])<=set(range(95))
            if wire=="local":
                exact_eyes.append(g["exact"])
            t["glyphs"].append(dict(**base,wire=wire,face=j,correct=g["exact"],total=95,identity=g["identity"],
                                     errors=" ".join(str(k+32) for k in g["errors"])))
        for scene in SCENES:
            path=folder/(wire+"_"+scene+".json")
            if not have(path):
                continue
            hashes[path.stem]=proof(path)
            doc=report.read(path)
            sense=doc["sense"]
            assert doc["setup"]==signature(p) and doc["panel"]==scene and doc["eye"]==wire
            assert sense["course"]==p["folders"][scene] and sense["restored"]==288
            if wire==OLD and scene in ("familiar","font"):
                prior=report.read(origin/(scene+".json"))
                assert doc["replay"]==288 and sense==prior["sense"]
                assert doc["answer"]==prior["receipts"]["across"]["answer"]
            if wire in ("former",OLD) and scene!="another":
                former=earlier/(("local" if wire=="former" else OLD)+"_"+scene+".json")
                assert proof(former)==evidence[former.stem]
                old=report.read(former)
                assert all(old[k]==doc[k] for k in ("sense","answer","states","control"))
            truth=labels(cfg["alphabet"],cases(scene)).numpy().reshape(48,6,6)
            r=np.asarray(sense["reads"],dtype=bool)
            assert r.shape==(48,7) and int(r.sum())==sense["optical"]
            meta=dict(**base,wire=wire,scene=scene)
            z,hit=grade(doc["answer"],truth,r)
            cut,_=grade(doc["control"],truth,r)
            row=dict(**meta,**z,lines=sense["optical"],miss_after_read=z["read"]-z["all_six"],
                without_links=cut["all_six"],reference=doc["replay"],seconds=doc["seconds"],
                **report.subset(sense,"course start after images history restored rail"))
            t["panels"].append(row)
            graded[wire,scene]=row
            for j in range(48):
                t["items"].append(dict(**meta,number=j,opened=int(r[j,0]),lines=int(r[j].sum()),
                                   all_six=int(hit[j].all()),**dict(zip(TASKS,map(int,hit[j]),strict=True))))
            pad=folder/("pad_"+scene+".json")
            if wire=="local" and scene in ACTUATED and have(pad):
                trial=report.read(pad)
                assert trial["setup"]==signature(p) and trial["name"]==scene
                hashes[pad.stem]=proof(pad)
                physical[scene]=replay(t,meta,pad,cfg,doc,bank,hit,trial,cases(scene))
    if have(folder/"complete.json"):
        assert len(hashes)==27 and hashes==report.read(folder/"complete.json")
        prior={}
        for scene in ACTUATED[:2]:
            old=earlier/("pad_"+scene+".json")
            assert proof(old)==evidence[old.stem]
            rows=report.read(old)["rows"]
            prior[scene]=sum(int(r["raw"] or r["motion"]) for r in rows[1::2])
        c=benefit(graded,physical,prior)
        optical=int(min(exact_eyes)==95 and all(graded["local",k]["lines"]==336 for k in SCENES))
        act=min(physical[k]["success"] for k in ACTUATED)
        t["decisions"].append(dict(**base,**c,glyph_floor=min(exact_eyes),optical=optical,pad=act,
              integrated=act*c["language"],passed=act*c["language"]*c["better"]*optical*c["effect"]))


def emit():
    t=defaultdict(list)
    bank=images(report.DATA)
    learn=(inputs(report.DATA).numpy()*255.).round().astype(np.uint8)
    for group,key,offset in (("practice","v2lightboxrpractice",-1),("extra","v2lightboxrheld",8),
                            ("earlier","v2lightboxfaces",6)):
        info=report.read(Path(key)/"settings.json")
        a=np.load(report.DATA/key/"faces.npy",allow_pickle=False)
        assert mark(a.tobytes())==info["sha256"]
        if group=="practice":
            assert np.array_equal(learn[3::2],np.tile(a,(3,1,1,1))) and info["sha256"]==ADDED
        for j,r in enumerate(info["sources"]):
            t["fonts"].append(dict(group=group,number=j,face=j+offset if offset>=0 else "",
                    **r,**report.subset(info,"anchor row pillow numpy"),array=info["sha256"]))
    samples={a.tobytes():set() for a in learn.reshape(-1,16,8)}
    for a in learn:
        for j,pattern in enumerate(a):
            samples[pattern.tobytes()].add(j)
    for j in range(10):
        keys=[samples.get(v.tobytes(),set()) for v in bank[j]]
        same=[int(v in found) for v,found in enumerate(keys)]
        other=[int(any(w!=v for w in found)) for v,found in enumerate(keys)]
        t["overlap"].append(dict(face=j,same=sum(same),elsewhere=sum(other),
             seen_nonblank=sum(same[1:]),unseen_nonblank=94-sum(same[1:]),letters=" ".join(
             str(v+32) for v in range(1,95) if same[v])))
    for i in (1,2,3):
        proof=fit(t,i)
        if proof:
            proof['former']=old_fit(defaultdict(list),i)['local']
            for family in FAMILIES:
                inspect(t,family,i,proof,bank)
    for i in (1,2,3):
        for wire in EYES:
            for face in range(10):
                assert len({d["identity"] for d in t["glyphs"] if
                       d["wire"]==wire and d["face"]==face and d["seed"]==i})<=1
    print("LIGHTBOXR",len(t["fits"]),len(t["panels"]),len(t["pad"]),len(t["decisions"]))
    for k,rows in t.items():
        if k in ("updates","items","actions"):
            for j in range(0,len(rows),1800):
                report.output("lightboxr_"+k+"_"+str(1+j//1800).zfill(2)+".csv",rows[j:j+1800])
        elif rows:
            report.output("lightboxr_"+k+".csv",rows)


if __name__=="__main__":
    emit()
