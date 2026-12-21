"""PARAPHRASE. Recount each free output and each matched change from private receipts."""
from collections import defaultdict
from pathlib import Path
import math
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from paraphrase_fit import (SEAL,MODES,UPDATES,NACC,GROUP,EPOCHS,folder,prior,BODIES,
                            signature,digest,configuration,read,freeze,stamp,targets)
from paraphrase_run import config,DECKS,BLIND,SPEAKERS,MAP,ORIGINAL,EPISODES
from dovetail_run import CONDITIONS
from dovetail_scores import bundle,score,runs,num

ROOT=report.DATA


def load(src):
    return report.read(src.relative_to(ROOT))


def prepare(t,body,seed,seal):
    root=folder(ROOT,body,seed)
    if not (root/"settings.json").is_file():
        return
    ref=prior(ROOT,body,seed)
    params=load(root/"settings.json")
    assert params==configuration(body,seed,read(ref/"settings.json"),read(ref/"both"/"result.json"))
    who=dict(family=body,seed=seed)
    t["settings"].append(dict(**{k:v for k,v in params.items() if k not in ("code","arms","betas")},
                    beta1=params["betas"][0],beta2=params["betas"][1],**params["code"]))
    if not (root/"course.json").is_file():
        return
    evidence=load(root/"course.json")
    assert evidence["seal"]==seal and evidence["settings"]==signature(params)
    assert 0<=evidence["eligible"]<=NACC==evidence["total"]
    assert evidence["shared"]<.0005
    t["inputs"].append(dict(**who,**{k:v for k,v in evidence.items() if k not in ("exposures","seal")}))
    for ix,e in enumerate(evidence["exposures"]):
        t["exposure"].append(dict(**who,additional=ix,**e))
    weights={"frozen":params["origin"]}
    first=None
    for mode in MODES:
        q=root/mode
        if not (q/"result.json").is_file():
            continue
        entry=load(q/"result.json")
        history=load(q/"training.json")
        assert entry["identity"]==signature(dict(train=signature(params),mode=mode))
        assert entry["file"]==digest(q/"read.pt") and entry["trace"]==digest(q/"training.json")
        assert entry["restart"]==digest(q/"restart.pt") and entry["step100"]==history[99]["weights"]
        assert entry["ten"]==signature(history[100:110]) and entry["query"]==history[-1]["weights"]
        assert len(history)==entry["count"]==UPDATES
        assert sum(u["allowed"] for u in history)==evidence["eligible"]*EPOCHS
        if first is None:
            first=history[0]["spelling"]
        assert first==history[0]["spelling"]
        for j,v in enumerate(history,1):
            assert v["step"]==j and v["allowed"]<=GROUP and all(math.isfinite(v[k]) for k in
                    ("norm","total","alignment","separation","spelling"))
            t["loss"].append(dict(**who,arm=mode,**v))
        weights[mode]=entry["weights"]
        t["fits"].append(dict(**who,arm=mode,**entry))
    if len(weights)==len(SPEAKERS):
        return root/"check",ref/"check",config(params,weights),who


def effects(base,new):
    assert np.array_equal(base["clean"],new["clean"])
    assert np.array_equal(base["harmful"],new["harmful"])
    def delta(field):
        a=base[field]
        b=new[field]
        return [num(b&~a),num(a&~b),num(b)-num(a)]
    win,loss,net=delta("letter")
    done,miss,change=delta("complete")
    return dict(repaired=win,spoiled=loss,net=net,repaired_all=done,spoiled_all=miss,complete=change)


def challenge(arm,g):
    a=g[arm,"actual"]
    frozen=g["frozen","actual"]
    base=g["answer","actual"]
    ctrl=g["shuffled","actual"]
    pair=arm=="paired"
    def compared(field):
        return a[field]-max(base[field],ctrl[field])
    return dict(correct=a["exact"],gain=a["exact"]-frozen["exact"],groups=a["six"],
            more=a["six"]-frozen["six"],over_names=compared("exact"),over_sets=compared("six"),
            advantage=int(pair and compared("exact")>=12 and compared("six")>=2),
            unwanted=a["any_before"],change=a["any_before"]-frozen["any_before"],
            skill=int(a["six"]>=36 and a["any_before"]==0))


def ruling(scores,kind):
    def diff(panel,key):
        b=scores[panel]
        return b[kind,"actual"][key]-b["frozen","actual"][key]
    def stats(k):
        return challenge(kind,scores[k])
    old=diff("plain","six")
    copy=diff("copy","exact")
    delay=diff("delay","exact")
    wait=diff("later","exact")
    action=sum(abs(diff(n,"any_before"))+abs(diff(n,"task")) for n in scores)
    assert action==0
    a=stats("ask")
    b=stats("near")
    stable=int(old>=-1 and copy>=-2 and action==0)
    return dict(arm=kind,familiar=old,copy=copy,change_action=action,
          ask=a["correct"],gain=a["gain"],six=a["groups"],ask_over=a["over_names"],
          ask_more=a["over_sets"],new=b["correct"],new_gain=b["gain"],new_six=b["groups"],
          new_over=b["over_names"],new_more=b["over_sets"],delayed=delay,later=wait,kept=stable,
          gain_forecast=int(a["gain"]>=24),delay_forecast=int(delay<12),
          improvement=int(a["advantage"] and b["advantage"] and stable),
          skill=int(a["skill"] and b["skill"]))


def confidence(given,words,outcomes):
    power=given["confidence"].astype(np.float64)
    assert power.shape==words.shape and np.isfinite(power).all() and ((power>0)&(power<=1)).all()
    used=words==26
    mask=used.cumsum(-1)-used==0
    assert np.array_equal(mask,given["used"])
    joint=np.exp((mask*np.log(power)).sum(-1))
    right=outcomes["letter"]
    present=outcomes["present"]
    selected=joint[present]
    correct=right[present]
    if not len(selected):
        return dict(mean_greedy=-1,brier=-1,high_errors=0,bad=0)
    return dict(mean_greedy=float(selected.mean()),brier=float(((selected-correct)**2).mean()),
            high_errors=num((selected>=.9)&~correct),bad=num(~correct))


def panel(t,info,rows,name,doc):
    path,parent,cfg,who=info
    paired=MAP.get(name,name) in EPISODES
    expected=CONDITIONS if paired else ("actual","sham","before","once","twice")
    assert doc["key"]==name and doc["layout"]==MAP.get(name,name)
    assert doc["configuration"]==signature(cfg) and doc["difference"]<.0005
    assert doc["render"]["n"]==len(rows)
    if name in ORIGINAL:
        assert doc["prior"]==digest(parent/(name+"_both.npz"))
    checks=dict(**who,panel=name)
    t["images"].append(dict(**checks,seconds=doc["seconds"],original=doc["prior"],shared=doc["shared"],
        delta=doc["difference"],**{k:v for k,v in doc["render"].items() if k!="panel"}))
    ref=tuple(x.numpy() for x in targets(rows))
    lookup={}
    models={}
    for arm in SPEAKERS:
        m=dict(**checks,arm=arm)
        file=path/(name+"_"+arm+".npz")
        record=doc["records"][arm]
        assert digest(file)==record["proof"] and list(expected)==record["steps"]
        t["evidence"].append(dict(**m,**{k:v for k,v in record.items() if k!="steps"}))
        with np.load(file,allow_pickle=False) as z:
            saved={k:z[k] for k in z.files}
        if arm=="frozen":
            fixed=saved["action"]
            if name in ORIGINAL:
                with np.load(parent/(name+"_both.npz"),allow_pickle=False) as archive:
                    assert all(np.array_equal(archive[k],saved[k]) for k in archive.files)
        else:
            assert np.array_equal(saved["action"],fixed)
        evidence,donor=bundle(saved,ref,paired)
        t["evidence_read"].append(dict(**m,**evidence))
        for j,v in enumerate(expected):
            s,a=score(saved["action"][j],saved["letters"][j],ref,donor)
            if paired:
                s.update(six=runs(a["complete"]),six_names=runs(a["letter"]),six_action=runs(a["clean"]),
                       donor_six=runs(a["transfer"]))
            else:
                s.update(six=-1,six_names=-1,six_action=-1,donor_six=-1)
            lookup[arm,v]=s
            t["scores"].append(dict(**m,view=v,**s))
            if v=="actual":
                models[arm]=a
                t["confidence"].append(dict(**m,**confidence(saved,saved["letters"][j],a)))
                if paired:
                    for role in range(3):
                        t["role"].append(dict(**m,role=role,n=len(rows)//3,
                           **{k:num(a[k][role::3]) for k in ("complete","letter","right","clean","harmful")}))
                    for q in range(0,len(rows),6):
                        def bits(k):
                            return sum(int(a[k][q+i])<<i for i in range(6))
                        t["groups"].append(dict(**m,history=q//6,
                           **{k:bits(k) for k in ("complete","letter","valid","clean","right","harmful")}))
    if paired or name=="copy":
        for arm in MODES:
            for against in SPEAKERS:
                if against!=arm:
                    t["effects"].append(dict(**checks,arm=arm,against=against,
                        **effects(models[against],models[arm])))
    if paired:
        for arm in MODES:
            t["contrast"].append(dict(**checks,arm=arm,**challenge(arm,lookup)))
    return lookup


def assess(t,info,examples):
    path,old,cfg,who=info
    if not (path/"settings.json").is_file():
        return
    assert load(path/"settings.json")==cfg
    panels={}
    signatures={}
    for deck in DECKS:
        marker=path/(deck+".json")
        if not marker.is_file():
            continue
        panels[deck]=panel(t,info,examples[deck],deck,load(marker))
        signatures[deck]=digest(marker)
    if (path/"result.json").is_file():
        assert set(signatures)==set(DECKS)
        assert load(path/"result.json")==dict(setup=signature(cfg),panels=signatures)
        for mode in SPEAKERS:
            t["decisions"].append(dict(**who,**ruling(panels,mode)))


def emit():
    _,tests,seal=freeze()
    assert stamp(seal)==SEAL
    t=defaultdict(list)
    for i in (1,2,3):
        for f in BODIES:
            info=prepare(t,f,i,seal)
            if info:
                assess(t,info,tests)
    print("PARAPHRASE",len(t["fits"]),len(t["evidence"]),len(t["decisions"]))
    for k,rows in t.items():
        if not rows:
            continue
        chunk=dict(loss=2450,groups=6800,scores=2400).get(k)
        if chunk:
            for j in range(0,len(rows),chunk):
                report.output("paraphrase_"+k+"_%02d.csv"%(1+j//chunk),rows[j:j+chunk])
        else:
            report.output("paraphrase_"+k+".csv",rows)


if __name__=="__main__":
    emit()
