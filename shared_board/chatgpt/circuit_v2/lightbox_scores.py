"""Score LIGHTBOX using frozen choices and replayed physical commands."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from almanac_scores import grade,labels,proof,have
from almanac_run import ACTIONS,TASKS,Pad,LIMIT
from lightbox_fit import signature,config,directory,digest,mark,STEPS,BATCH,WIRES
from lightbox_run import EYES,OLD,SCENES,ACTUATED,setup,cases,images,FAMILIES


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


def replay(t,meta,path,cfg,doc,bank,raw,trial,stories=None):
    controls=doc["answer"]
    assert trial["answer"]==signature(controls)
    assert trial["checksum"]==digest(report.DATA/path.with_suffix(".private"))
    log=np.fromfile(report.DATA/path.with_suffix(".private"),dtype="<f4").reshape(-1,3)
    if stories is None:
        stories=cases(trial["name"])
    truth=labels(cfg["alphabet"],stories).numpy().reshape(48,6,6).tolist()
    records=trial["rows"]
    assert len(records)==96
    q=0
    lines=[]
    for j,r in enumerate(records):
        i=j//2
        task=ACTIONS[j%2]
        col=TASKS.index(task)
        d=stories[i]
        assert i==r["index"] and r["task"]==task and 12<=r["ticks"]<=LIMIT and r["restore"]==10
        clip=log[q:q+r["ticks"]]
        q+=len(clip)
        assert mark(clip.tobytes())==r["sha"] and np.isfinite(clip).all()
        w=Pad(bank,d["face"],d["scene"])
        w.show(d["account"])
        assert mark(w.show(d["questions"][col]).tobytes())==r["first"]
        for step in clip:
            w.step(step)
        assert mark(w.frame().tobytes())==r["last"] and w.played==r["played"]
        assert w.attempts==r["attempts"] and int(w.attempts>0)==r["cancel"] and w.missed==r["missed"]
        assert r["held"]==int(w.down) and int(np.any(clip[:,:2]))==r["motion"]
        assert int(np.any(clip[:,2]>=.65))==r["raw"]
        goal=controls[i][col]
        exact=int(goal==truth[i][col])
        correct=int(raw[i,col])
        done=int(r["ended"] and not w.down and not w.missed and not r["reject"] and
                 (w.played==d["actual"] if task=="play" else (not r["motion"] and not r["raw"])))
        line=dict(**meta,**report.subset(r,"index task ticks restore cancel reject ended attempts missed held motion raw first last sha"),
                  go=goal[0],chosen=exact,read_chosen=correct,action=done,joint=done*correct)
        t["actions"].append(line)
        lines.append(line)
    assert q==len(log)
    pos=lines[::2]
    neg=lines[1::2]
    def n(rows,k):
        return sum(r[k] for r in rows)
    active=n(pos,"joint")
    unsafe=sum(int(a["raw"] or a["motion"]) for a in neg)
    stuck=n(lines,"held")
    row=dict(**meta,motions=active,played=n(pos,"action"),chosen=n(pos,"chosen"),pre=n(pos,"read_chosen"),
         refused=n(neg,"joint"),bad=unsafe,intended=n(neg,"go"),down=n(neg,"raw"),stuck=stuck,
         cancel=n(pos,"cancel"),restore=n(lines,"restore"),ticks=q,receipt=trial["checksum"],seconds=trial["seconds"],
         success=int(active>=40 and not unsafe and not stuck))
    t["pad"].append(row)
    return row


def contrast(scored):
    gaps=[]
    for key in SCENES[1:]:
        a=scored["local",key]
        gaps.append(min(a["lines"]-scored[w,key]["lines"] for w in ("old","scrambled")))
    familiar=scored["local","familiar"]
    former=scored["old","familiar"]
    miss=former["lines"]-familiar["lines"]
    lost=former["all_six"]-familiar["all_six"]
    minimum=min(scored["local",k]["all_six"] for k in SCENES)
    return dict(minimum=minimum,familiar_lost=lost,lines_lost=miss,font=gaps[0],small=gaps[1],new=gaps[2],
            better=int(min(gaps)>=25 and miss<=1),language=int(minimum>=40 and lost<=2))


def inspect(t,family,i,weights,bank):
    origin=Path("v2almanac"+family+str(i))
    folder=Path("v2lightbox"+family+str(i))
    if not have(folder/"settings.json"):
        return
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
        assert grades["setup"]==signature(p) and grades["eye"]==wire and len(grades["scores"])==8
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
                physical[scene]=replay(t,meta,pad,cfg,doc,bank,hit,trial)
    if have(folder/"complete.json"):
        assert len(hashes)==17 and hashes==report.read(folder/"complete.json")
        c=contrast(graded)
        optical=int(min(exact_eyes)==95 and all(graded["local",k]["lines"]==336 for k in SCENES))
        act=min(physical[k]["success"] for k in ACTUATED)
        t["decisions"].append(dict(**base,**c,glyph_floor=min(exact_eyes),optical=optical,pad=act,
              integrated=act*c["language"],passed=act*c["language"]*c["better"]*optical))


def emit():
    t=defaultdict(list)
    bank=images(report.DATA)
    info=report.read(Path("v2lightboxfaces/settings.json"))
    for j,r in enumerate(info["sources"]):
        t["held"].append(dict(face=j+6,**report.subset(r,"family size distinct sha256"),**report.subset(info,"anchor row pillow numpy")))
    for i in (1,2,3):
        proof=fit(t,i)
        if proof:
            for family in FAMILIES:
                inspect(t,family,i,proof,bank)
    for i in (1,2,3):
        for wire in EYES:
            for face in range(8):
                assert len({d["identity"] for d in t["glyphs"] if
                       d["wire"]==wire and d["face"]==face and d["seed"]==i})<=1
    print("LIGHTBOX",len(t["fits"]),len(t["panels"]),len(t["pad"]),len(t["decisions"]))
    for k,rows in t.items():
        if k in ("updates","items","actions"):
            for j in range(0,len(rows),3000):
                report.output("lightbox_"+k+"_"+str(1+j//3000).zfill(2)+".csv",rows[j:j+3000])
        elif rows:
            report.output("lightbox_"+k+".csv",rows)


if __name__=="__main__":
    emit()
