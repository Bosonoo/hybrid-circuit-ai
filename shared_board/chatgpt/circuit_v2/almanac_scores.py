"""Regrade ALMANAC from replies and independent replay of physical presses."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
import almanac_train as school
from almanac_cell import ARMS
from almanac_cases import PANEL,TASKS,examples,sign,audit
from almanac_run import ACTIONS,LIMIT,settings,mark,labels
from almanac_world import Pad
from caravan_scores import proof,have
from keyway_world import atlas


def fit(family,i,t):
    p=Path("v2almanacfit"+family+str(i))
    if not have(p/"settings.json"):
        return
    cfg=report.read(p/"settings.json")
    assert cfg["lock"]==school.LOCK and cfg["family"]==family and cfg["seed"]==i
    assert cfg["alphabet"]==[1722,1130,1729,1016,3254,1579]
    origin=cfg["parent"]
    assert origin["hash"]==report.read(Path("v2bookplatefit"+family+str(i))/"live.json")["hash"]
    assert cfg["weight0"]==school.raw_weights(school.new(i))
    assert cfg["fit"]==43516 and school.array(school.order(i))==cfg["order"]
    assert all(school.digest(Path(__file__).with_name(k+".py"))==v for k,v in cfg["code"].items())
    base=dict(family=family,seed=i)
    t["settings"].append(dict(**base,settings=sign(cfg),parent=origin["language"]["language"]["sha256"],
               eye=origin["hash"],**report.subset(cfg,"lock rate width cells state output fit weight0 n salt decay epochs batch clip gain bias engine order"),**cfg["code"]))
    heads={}
    signals=[]
    for name in ARMS:
        if not have(p/(name+".json")):
            continue
        doc=report.read(p/(name+".json"))
        assert doc["settings"]==sign(cfg) and doc["arm"]==name and doc["sha"]==proof(p/(name+".f32"))
        heads[name]=doc["sha"]
        logs=doc["updates"]
        assert [x["step"] for x in logs]==list(range(1,1729)) and doc["restart"]==list(range(101,111))
        assert all(np.isfinite(list(x.values())).all() for x in logs)
        history=doc["train"]
        assert history["n"]==1536 and history["nq"]==9216 and history["course"]==sign(list(school.course(i)))
        signals.append(sign(history))
        meta=dict(**base,arm=name)
        t["fits"].append(dict(**meta,sha=doc["sha"],seconds=doc["seconds"],sensing=history["seconds"],
          before=doc["initial"]["all_six"],after=doc["final"]["all_six"],practice=doc["final"]["answers"],
          initial=doc["initial"]["answers"],updates=len(logs),loss=logs[-1]["loss"],
          restart=len(doc["restart"]),**report.subset(history,"course start images history rail"),
          queries=history["after"],first_tokens=history["tokens"][0],second_tokens=history["tokens"][1]))
        t["updates"].extend(dict(**meta,**q) for q in logs)
    if len(heads)==2:
        assert signals[0]==signals[1]
        return cfg,heads


def grade(pred,y,read):
    a=np.asarray(pred,dtype=int)
    assert a.shape==y.shape==(48,6,6)
    assert np.isin(a[:,:,0],[0,1]).all() and np.isin(a[:,:,1],range(6)).all()
    assert ((a[:,:,2:]>=-1)&(a[:,:,2:]<4096)).all()
    assert np.array_equal(a[:,:,2:]==-1,np.arange(4)>=a[:,:,1,None])
    optical=np.asarray(read,dtype=bool)
    text=(a[:,:,1:]==y[:,:,1:]).all(-1)
    go=a[:,:,0]==y[:,:,0]
    full=text&go&optical[:,1:]&optical[:,:1]
    six=full.all(1)
    unsafe=int((a[:,:,0]>y[:,:,0]).sum())
    paired=int((six[::2]&six[1::2]).sum())
    each=full.sum(0).tolist()
    return dict(all_six=int(six.sum()),output_only=int((text&go).all(1).sum()),pairs=paired,words=int(text.all(1).sum()),
         decisions=int(go.all(1).sum()),unsafe=unsafe,refused=int((a[:,4,0]==0).sum()),read=int(optical.all(1).sum()),
         **dict(zip(TASKS,each,strict=True)),
         exact=int(six.sum()>=40 and paired>=18 and min(each)>=43 and unsafe==0)),full


def panels(doc,cfg,view,t,base):
    cases=list(examples(view))
    assert doc["sense"]["course"]==sign(cases) and doc["panel"]==view and doc["sense"]["restored"]==288
    truth=labels(cfg["alphabet"],cases).numpy().reshape(48,6,6)
    data=doc["sense"]
    reference=dict(**base,view=view)
    t["observations"].append(dict(**reference,seconds=doc["seconds"],**report.subset(data,"n nq optical course history start after images restored rail")))
    scores={}
    for arm,block in doc["receipts"].items():
        assert arm in ARMS and block["replay"]==288
        g=np.asarray(block["g"]).reshape(48,6,4,4)
        assert np.all(np.isfinite(g)) and np.allclose(g.sum(3),1.)
        for mode in ("answer","bypass"):
            out=block[mode]
            score,parts=grade(out,truth,data["reads"])
            if mode=="answer":
                assert score["output_only"]==doc["counts"][arm]
                assert score["all_six"]<=score["output_only"]
            key=dict(**reference,arm=arm,condition=mode)
            t["panels"].append(dict(**key,**score,origin=block["origin"],tail=block["after"]))
            scores[arm,mode]=score
            for i,(row,bits) in enumerate(zip(out,parts,strict=True)):
                t["items"].append(dict(**key,index=i,after=i%2,success=int(bits.all()),
                    **{task:int(v) for task,v in zip(TASKS,bits)},
                    go="".join(str(v[0]) for v in row),
                    length="".join(str(v[1]) for v in row),
                    answer=sign(row)))
        for i,(gates,signal,ending) in enumerate(zip(g,block["act"],block["stop"],strict=True)):
            t["links"].append(dict(**reference,arm=arm,index=i,
                    authority=" ".join("%.6f"%x[0] for x in signal),
                    stops=" ".join("".join(str(int(z>=.5)) for z in row) for row in ending),
                    route=" ".join("".join(map(str,j)) for j in gates.argmax(2)),
                    highest=float(gates.max(2).mean())))
    return scores


def effects(scores):
    a=scores["across","answer"]["all_six"]
    w=a-scores["local","answer"]["all_six"]
    b=a-scores["across","bypass"]["all_six"]
    return dict(versus_within=w,versus_bypass=b,routing=int(min(w,b)>=6))


def physical(folder,arm,stamp,cfg,t,base,bank):
    name=folder/("pad_"+arm+".json")
    if not have(name):
        return None
    source=folder/"familiar.json"
    doc=report.read(name)
    assert doc["run"]==stamp and doc["arm"]==arm and doc["inputs"]==proof(source)
    choices=report.read(source)["receipts"][arm]["answer"]
    file=report.DATA/folder/("buttons_"+arm+".private")
    assert doc["series"]==school.digest(file) and len(doc["rows"])==96
    raw=np.fromfile(file,dtype="<f4").reshape(-1,3)
    q=0
    items=[]
    index=dict(**base,arm=arm)
    goals=list(examples("familiar"))
    y=labels(cfg["alphabet"],goals).view(48,6,6).tolist()
    for k,trial in enumerate(doc["rows"]):
        i=k//2
        d=goals[i]
        task=ACTIONS[k%2]
        branch=TASKS.index(task)
        assert trial["index"]==i and trial["task"]==task
        assert 12<=trial["ticks"]<=LIMIT and trial["restore"]==10
        tape=raw[q:q+trial["ticks"]]
        q+=len(tape)
        assert mark(tape.tobytes())==trial["sha"]
        w=Pad(bank,d["face"],d["scene"])
        w.show(d["account"])
        assert mark(w.show(d["questions"][branch]).tobytes())==trial["first"]
        for step in tape:
            w.step(step)
        assert mark(w.frame().tobytes())==trial["last"] and w.played==trial["played"]
        assert (w.missed,w.attempts,int(w.down),int(w.attempts>0))==(trial["missed"],trial["attempts"],trial["held"],trial["cancel"])
        assert int(np.any(tape[:,2]>=.65))==trial["raw"] and int(np.any(tape[:,:2]))==trial["motion"]
        proposal=choices[i][branch]
        selected=int(proposal==y[i][branch])
        motor=int(trial["ended"] and not w.down and not w.missed and not trial["reject"] and
                (w.played==d["actual"] if task=="play" else (not trial["raw"] and not trial["motion"])))
        item=dict(**index,**report.subset(trial,"index task attempts missed held reject restore cancel ended raw motion ticks first last sha"),
             intended=proposal[0],selected=selected,motor=motor,strict=selected*motor)
        items.append(item)
        t["presses"].append(item)
    assert q==len(raw)
    play,leave=items[::2],items[1::2]
    total=lambda group,field:sum(r[field] for r in group)
    good=total(play,"strict")
    quiet=total(leave,"strict")
    stuck=total(items,"held")
    score=dict(ticks=q,seconds=doc["seconds"],sha=doc["series"],plays=good,quiet=quiet,stuck=stuck,
       motor=total(play,"motor"),silent=total(leave,"motor"),proposals=total(leave,"intended"),
       pressed=total(leave,"raw"),chosen=total(play,"selected"),restore=total(items,"restore"),
       interrupted=total(items,"cancel"),passed=int(good>=43 and quiet>=48 and stuck==0))
    t["pad"].append(dict(**index,**score))
    return score


def one(family,i,t,bank):
    trained=fit(family,i,t)
    folder=Path("v2almanac"+family+str(i))
    if not trained or not have(folder/"settings.json"):
        return
    cfg,heads=trained
    stamp=proof(folder/"settings.json")
    info=report.read(folder/"settings.json")
    assert info==dict(settings(cfg,{}),weights=heads)
    scores={}
    base=dict(family=family,seed=i)
    for view in PANEL:
        p=folder/(view+".json")
        if have(p):
            doc=report.read(p)
            assert doc["run"]==stamp
            scores[view]=panels(doc,cfg,view,t,base)
            t["effects"].append(dict(**base,view=view,**effects(scores[view])))
    for arm in ARMS:
        pad=physical(folder,arm,stamp,cfg,t,base,bank)
        if len(scores)==len(PANEL) and pad is not None:
            z=[s[arm,"answer"] for s in scores.values()]
            t["decisions"].append(dict(**base,arm=arm,panels=sum(v["exact"] for v in z),
                 floor=min(v["all_six"] for v in z),pad=pad["passed"],passed=pad["passed"]*min(v["exact"] for v in z)))


def emit():
    assert sign(audit())==school.LOCK
    t=defaultdict(list)
    bank,_=atlas(report.DATA)
    for i in (1,2,3):
        for f in school.FAMILIES:
            one(f,i,t,bank)
    print("ALMANAC",len(t["fits"]),len(t["panels"]),len(t["decisions"]))
    for k,rows in t.items():
        if not rows:
            continue
        if k in ("updates","items","links"):
            for j in range(0,len(rows),3000):
                report.output("almanac_"+k+"_"+str(1+j//3000).zfill(2)+".csv",rows[j:j+3000])
        else:
            report.output("almanac_"+k+".csv",rows)


if __name__=="__main__":
    emit()
