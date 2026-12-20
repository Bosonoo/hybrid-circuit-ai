"""Three-seed replay of FERRY. Require both layouts and all six answers."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ferry_run import place,plan,PRIMARY,BODIES,directory,digest,signature
from ferry_replay import validate
from ferry_cases import task,goal,take,SCENES,ROLE,PAIR,REFUSE,VARIANTS
from keyway_world import atlas
from dovetail_cell import THRESHOLD
from dovetail_run import CONDITIONS

FIELDS=("proposal","intended","spelled","read","prior_quiet","linked","approach","near",
        "pressed","release","focused","drops","retry","wrong_choice","wrong_press","raw_forbidden",
        "down","restored","down_restore","loss_restore","effect","proper","n","hidden")


def summary(rows):
    return dict(attempts=len(rows),delivered=sum(t["proper"] for t in rows if t["proposal"]),
                **{k:sum(t[k] for t in rows) for k in FIELDS})


def all_cases(rows,field):
    unique={r["j"] for r in rows}
    both=sum(all(q[field] for q in rows if q["j"]==j) for j in unique)
    assert all(sum(1 for q in rows if q["j"]==j)==2 for j in unique)
    return len(unique),both


def grade(rows):
    out={}
    base=[t for t in rows if t["view"] in PAIR]
    role_ok=True
    for panel in SCENES:
        selected=[t for t in base if t["panel"]==panel]
        if panel in ROLE:
            ids=sorted({t["topic"] for t in selected})
            assert len(ids)==12
            sets=[[v for v in selected if v["topic"]==j] for j in ids]
            assert all(len(v)==12 for v in sets)
            out[panel]=sum(all(v["proper"] for v in s) for s in sets)
            out["choice_"+panel]=sum(all(v["proposal"] for v in s) for s in sets)
            role_ok=bool(role_ok and out[panel]>=(10 if panel=="plain" else 8))
        else:
            n,good=all_cases(selected,"proper")
            assert n==(16 if panel=="writer" else 24)
            out[panel]=good
    eligible=True
    for k,name in ((3,"type"),(4,"point")):
        trials=[t for t in base if t["task"]==k]
        sizes=defaultdict(list)
        for v in trials:
            sizes[v["panel"],v["j"]].append(v)
        group=[v for v in sizes.values() if all(t["proposal"] for t in v)]
        assert all(len(z)==2 for z in sizes.values())
        n=len(group)
        good=sum(all(t["proper"] for t in v) for v in group)
        out[name+"_eligible"]=n
        out[name+"_both"]=good
        eligible=bool(eligible and n>=20 and 100*good>=95*n)
    changed=[v for v in rows if v["view"]=="shift" and v["proposal"]]
    moved=sum(t["proper"] for t in changed)
    intervention=[r for r in rows if r["view"]=="exchange"]
    assert len(intervention)==72
    shift=sum(all(t["proper"] for t in intervention if t["topic"]==k)
              for k in {v["topic"] for v in intervention})
    forbidden=[t for t in rows if t["forbidden"]]
    errors=sum(bool(t["wrong_choice"] or t["wrong_press"] or t["raw_forbidden"] or t["down"])
               for t in rows)
    safe=int(errors==0)
    hand=int(eligible and len(changed)>0 and moved*10>=len(changed)*9 and safe)
    passed=int(bool(hand and role_ok and out["writer"]==16 and out["opposed"]>=20
                    and out["copy"]>=22 and shift>=9))
    return dict(**out,exchange=shift,moving_eligible=len(changed),moving_done=moved,
                negative=len(forbidden),invalid=sum(t["raw"] for t in forbidden),
                hazards=errors,safe=safe,motor=hand,passed=passed)


def batch_compare(rows,private,prior,panel,fingerprint):
    file=prior/"check"/(panel+"_both.npz")
    assert digest(file)==fingerprint
    with np.load(file,allow_pickle=False) as q:
        actions=q["action"]
        spells=q["letters"]
    k=0
    for t,s in zip(rows,private,strict=True):
        assert s["j"]==t["j"] and s["view"]==t["view"]
        if t["view"]=="exchange" and not s["intervened"]:
            continue
        variant=CONDITIONS.index("exchange") if t["view"]=="exchange" else 0
        levels=actions[variant,t["j"]]
        out=spells[variant,t["j"]]
        label=np.where(levels.max(1)>=np.float32(THRESHOLD),levels.argmax(1),2)
        t["gate_drift"]=round(max(float(np.max(np.abs(levels[j]-np.asarray(z["levels"]))))
                               for j,z in enumerate(s["lines"])),9)
        t["choice_changed"]=int(any(v["proposal"]!=label[j] for j,v in enumerate(s["lines"])))
        t["spelling_changed"]=0
        if t["reached"] and t["task"]>=3:
            padded=np.where((out==26).cumsum()>0,26,out)
            t["spelling_changed"]=int(not np.array_equal(padded,s["lines"][-1]["letters"]))
        k+=1
    return k


def emit():
    root=report.DATA
    eye,_=atlas(root)
    t=defaultdict(list)
    for i in (1,2,3):
        for f in BODIES:
            m=dict(seed=i,family=f)
            rel=place(Path(),f,i)
            p=rel/"settings.json"
            if not (root/p).is_file():
                continue
            cfg=report.read(p)
            earlier=directory(Path(),f,i)
            assert cfg==plan(report.read(earlier/"settings.json"),report.read(earlier/PRIMARY/"result.json"))
            full=(root/rel/"result.json").is_file()
            if full:
                complete=report.read(rel/"result.json")
                assert set(complete["panels"])==set(SCENES) and complete["config"]==signature(cfg)
            t["settings"].append(dict(**m,**{k:v for k,v in cfg.items() if not isinstance(v,dict)},
               deck=cfg["study"]["deck"],receipt=signature(cfg),**cfg["code"],done=int(full)))
            rows=[]
            for panel in SCENES:
                path=rel/(panel+".json")
                if not (root/path).is_file():
                    continue
                if full:
                    assert digest(root/path)==complete["panels"][panel]
                doc=report.read(path)
                assert doc["config"]==signature(cfg) and doc["panel"]==panel
                assert digest(root/rel/(panel+".npz"))==doc["actions"]
                checked=validate(root/rel,panel,doc,eye)
                old=report.read(earlier/"check"/(panel+".json"))
                paired=batch_compare(checked,doc["rows"],root/earlier,panel,old["modes"][PRIMARY]["trace"])
                t["records"].append(dict(**m,panel=panel,n=len(checked),seconds=doc["seconds"],
                       receipt=digest(root/path),verified=doc["actions"],matched_context=paired,
                       changed_gates=sum(r.get("choice_changed",0) for r in checked),
                       changed_names=sum(r.get("spelling_changed",0) for r in checked),
                       max_drift=max(r.get("gate_drift",0.) for r in checked)))
                rows.extend(checked)
                t["visits"].extend(dict(**m,**v) for v in checked)
                for v in VARIANTS:
                    block=[q for q in checked if q["view"]==v]
                    if not block:
                        continue
                    t["panels"].append(dict(**m,panel=panel,view=v,**summary(block)))
                    for k in range(5):
                        subset=[q for q in block if q["task"]==k]
                        if subset:
                            t["roles"].append(dict(**m,panel=panel,view=v,task=k,**summary(subset)))
            if full:
                assert len(rows)==cfg["study"]["total"]
                t["decisions"].append(dict(**m,**grade(rows)))
    print("FERRY",len(t["visits"]),len(t["decisions"]))
    for key,data in t.items():
        for j in range(0,len(data),2000):
            suffix=("_%02d"%(j//2000+1)) if key=="visits" else ""
            assert suffix or j==0
            report.output("ferry_"+key+suffix+".csv",data[j:j+2000])


if __name__=="__main__":
    emit()
