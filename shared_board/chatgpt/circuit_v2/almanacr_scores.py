"""Check both lesson distributions against identical current observations."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import almanacr_train as school
from almanac_scores import proof,have,grade,labels,atlas
from almanacr_cases import ALL,EXTRA,PANEL,PAD,TASKS,sign,panel,audit
from almanacr_run import ARMS,settings,signature
from lightbox_scores import replay


def fit(family,i,t):
    p=Path("v2almanacrfit"+family+str(i))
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


def compare(rows,hand):
    gains=[rows["new",v]["all_six"]-rows["old",v]["all_six"] for v in ("question","long")]
    held=rows["old","familiar"]["all_six"]-rows["new","familiar"]["all_six"]
    unsafe=max(rows["new",v]["unsafe"]-rows["old",v]["unsafe"] for v in ("question","long","familiar"))
    phrases=min(rows["new",v]["exact"] for v in ALL)
    action=min(int(hand["new",k]["motions"]>=43 and hand["new",k]["refused"]==48
                    and not hand["new",k]["bad"] and not hand["new",k]["stuck"]) for k in PAD)
    useful=int(min(gains)>=6 and held<=2 and unsafe<=0)
    return dict(question=gains[0],long=gains[1],lost=held,extra=unsafe,narrow=useful,
                length_gain=rows["new","long"]["length"]-rows["old","long"]["length"],
                joint=rows["new","both"]["all_six"],utterances=phrases,physical=action,
                full=int(phrases and action))


def evaluate(t,meta,out,y,reads,probe):
    r=np.asarray(reads,dtype=bool)
    score,hits=grade(out,y,r)
    z=np.asarray(out)
    sequence=(z[:,:,1:]==y[:,:,1:]).all(-1)
    permission=z[:,:,0]==y[:,:,0]
    event_count=(z[:,4,1]==y[:,4,1])
    row=dict(**meta,test=probe,**score,n_lines=int(r.sum()),play_words=int(sequence[:,4].sum()),
        play_allow=int(z[:,4,0].sum()),length=int(event_count.sum()),
        without_action=int((sequence[:,4]&~permission[:,4]).sum()),
        wrong_despite_go=int((~sequence[:,4]&permission[:,4]).sum()))
    t["panels"].append(row)
    if probe=="answer":
        for j in range(48):
            t["items"].append(dict(**meta,number=j,flipped=j%2,all_six=int(hits[j].all()),
                   lines=int(r[j].sum()),go=int(z[j,4,0]),length=int(z[j,4,1]),play_words=int(sequence[j,4]),
                   **dict(zip(TASKS,map(int,hits[j]),strict=True)),proof=sign(out[j])))
    return row,hits


def one(family,i,t,bank):
    trained=fit(family,i,t)
    tag=family+str(i)
    folder=Path("v2almanacr"+tag)
    if not trained or not have(folder/"settings.json"):
        return
    cfg,heads=trained
    old=Path("v2almanac"+tag)
    info=report.read(folder/"settings.json")
    assert info==settings(report.read(old/"settings.json"),info["new"])
    assert info["new"]["weights"]==heads and info["new"]["fit"]==signature(cfg)
    stamp=signature(info)
    meta=dict(family=family,seed=i)
    t["subjects"].append(dict(**meta,old=info["old"]["fit"],new=info["new"]["fit"],config=stamp,**info["versions"]))
    raw={arm:{} for arm in ARMS}
    hand={arm:{} for arm in ARMS}
    hashes={}
    for k in ALL:
        path=folder/(k+".json")
        if not have(path):
            continue
        doc=report.read(path)
        assert doc["stamp"]==stamp and doc["name"]==k
        hashes[path.stem]=proof(path)
        observations=doc["sense"]
        stories=panel(k)
        y=labels(cfg["alphabet"],stories).numpy().reshape(48,6,6)
        assert observations["restored"]==288 and observations["course"]==sign(stories)
        if k in PANEL:
            parent=report.read(old/(k+".json"))
            assert doc["reference"]==1 and observations==parent["sense"]
            assert all(parent["receipts"][a]==doc["answers"]["old_"+a] for a in ARMS)
        t["observations"].append(dict(**meta,scene=k,reference=doc["reference"],seconds=doc["seconds"],
               **report.subset(observations,"course images optical restored start after history rail")))
        for key,a in doc["answers"].items():
            course,arm=key.split("_")
            select=dict(**meta,arm=arm,course=course,scene=k)
            assert a["replay"]==288
            row,hits=evaluate(t,select,a["answer"],y,observations["reads"],"answer")
            evaluate(t,select,a["bypass"],y,observations["reads"],"bypass")
            raw[arm][course,k]=row
            target=folder/(k+"_"+key+"_pad.json")
            if k in PAD and have(target):
                z=report.read(target)
                assert z["stamp"]==stamp and z["key"]==key and z["name"]==k
                assert z["inputs"]==sign(a["answer"])
                if k=="familiar" and course=="old":
                    saved=report.read(old/("pad_"+arm+".json"))
                    assert saved["series"]==z["series"] and saved["rows"]==z["rows"]
                hashes[target.stem]=proof(target)
                hand[arm][course,k]=replay(t,select,target,cfg,a,bank,hits,
                     dict(z,checksum=z["series"],answer=signature(a["answer"])),stories)
    if have(folder/"complete.json"):
        assert report.read(folder/"complete.json")==hashes and len(hashes)==18
        for arm in ARMS:
            t["decisions"].append(dict(**meta,arm=arm,**compare(raw[arm],hand[arm])))


def emit():
    study=audit()
    assert sign(study)==school.LOCK
    t=defaultdict(list)
    t["courses"].extend(study["practice"])
    bank,_=atlas(report.DATA)
    for i in (1,2,3):
        for f in school.FAMILIES:
            one(f,i,t,bank)
    print("ALMANACR",len(t["fits"]),len(t["panels"]),len(t["decisions"]))
    for k,rows in t.items():
        if k in ("updates","items","actions"):
            for j in range(0,len(rows),2800):
                report.output("almanacr_"+k+"_"+str(1+j//2800).zfill(2)+".csv",rows[j:j+2800])
        elif rows:
            report.output("almanacr_"+k+".csv",rows)


if __name__=="__main__":
    emit()
