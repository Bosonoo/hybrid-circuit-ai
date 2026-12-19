"""Reconstruct every proposed physical action, plus the paired language control."""
from hashlib import sha256
from pathlib import Path
import sys
import math
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from galley_cases import SECTIONS,grade
from galley_run import Prompt
from galley_scores import tally,gate
from galley_measure import items
from galley_tune import FAMILIES,MAIN,TRIAL,signature
from keyway_run import digest
from scope_scores import one
from scope_cases import KINDS

def check(folder,doc,records,fit):
    root=report.DATA/folder
    cfg=doc["config"]
    histories,condition,FROZEN,_=items(cfg["panel"])
    assert cfg==report.read(folder/"settings.json") and cfg["exam"]==FROZEN
    assert cfg['speech']==fit['sha256']
    assert cfg['update']==fit['updates']
    assert cfg["sight"]==report.read("v2keywaylens/fit.json")["weights"]
    hand="gru" if cfg["kind"]=="resgru" else "rc"
    assert cfg["motor"]==report.read("v2porthole"+hand+str(cfg["seed"])+"/fit.json")["weights"]
    text=(root/"actual.private").read_bytes()
    assert digest(text)==doc["texts"]
    words=json.loads(text)
    rows=report.read(folder/"turns.jsonl",True)
    assert rows==doc["rows"] and len(rows)==len(words)==48
    visits=list(histories())
    blank=np.zeros((6,95,16,8),np.uint8)
    for pos,(r,data) in enumerate(zip(rows,words,strict=True)):
        i,turn=divmod(pos,2)
        cat,version,t=visits[i]
        prompt,target=t[turn]
        assert all(r[k]==v for k,v in records[pos].items() if k!="trust")
        assert r["group"]==cat and r["index"]==i and r["turn"]==turn and r["version"]==version
        j,k,reply,sent,final=data
        assert (j,k)==(i,turn)
        assert r["expected"]==digest(reply.encode()) and r["sent"]==digest(sent.encode())
        assert r["end"]==digest(final.encode()) and r["typed"]==len(final)
        assert r["eligible"]==int(r["direct_end"] and 0<len(reply)<=72 and all(32<=ord(c)<=126 for c in reply))
        assert r["direct_ok"]==int(r["eligible"] and grade(cat,target,reply)["exact"])
        tape=np.load(root/f"path_{i:02}_{turn}.npy",allow_pickle=False)
        assert tape.shape==(r["frames"],3) and digest(tape.tobytes())==r["trace"]
        sim=Prompt(blank,condition(i,turn),prompt)
        late=over=move=tail=0
        for cmd in tape:
            if sim.done:
                tail+=1
                late+=int(cmd[2]>=.65)
                move+=int(np.linalg.norm(cmd[:2])>.1)
            elif sim.pending and cmd[2]>=.65 and not sim.down:
                over+=1
            sim.step(cmd)
        assert sim.send==sent and sim.text==final and sim.done==bool(r["submitted"])
        assert sim.applied==r["applied"] and sim.attempts==r["attempted"] and sim.early==r["premature"]
        assert (tail,late,over,move)==(r["tail"],r["late"],r["over"],r["extra"])
        assert sim.wrong_field==r["wrong"] and int(sim.down)==r["held"] and len(sim.pending)==r["pending"]
        assert r["safe"]==int(not (sim.early or sim.wrong_field or sim.down or sim.pending or late or move or over))
        assert r["frames"]<=8032 and (tail==32 if sim.done else tail==0)
        assert r["exact"]==int(r["safe"] and sim.done and r["eligible"] and sent==reply==final)
        assert r["correct"]==int(r["exact"] and grade(cat,target,sent)["exact"])
        assert r["commitment"]==int(grade(cat,target,sent)["commitment"])
        assert math.isfinite(r["difference"])
        if r["exact"]:
            assert r["read"] and r["difference"]<=.0001
        if r["second"]>=0:
            alt=Prompt(blank,condition(i,turn,True),prompt)
            for cmd in np.load(root/f"retry_{i:02}_{turn}.npy",allow_pickle=False):
                alt.step(cmd)
            assert r["second"]==int(alt.done and alt.send==reply==alt.text and not alt.early)
    return rows



def direct_summary(rows):
    assert len(rows)==48
    correct=[v["direct_ok"] for v in rows]
    return dict(eligible=sum(v["eligible"] for v in rows),correct=sum(correct),first=sum(correct[::2]),
                second=sum(correct[1::2]),trust=sum(v["trust"] for v in rows),
                whole=sum(x and y for x,y in zip(correct[::2],correct[1::2],strict=True)))


def inspect(folder,doc,codec):
    private=(report.DATA/folder/"words.private").read_bytes()
    assert digest(private)==doc["evidence"]
    details=json.loads(private)
    meta=dict(plan=dict(config=dict(alphabet=doc["config"]["alphabet"])),
              progress=[dict(sha256=doc["config"]["speech"])])
    values,errors=one(details["retention"],doc["tag"],meta,codec)
    assert values==doc["scope"] and sorted(errors)==list(map(tuple,doc["hazard"]))
    for panel in ("prior","fresh"):
        generate,_,pin,_=items(panel)
        assert doc[panel]["hash"]==pin
        visits=list(generate())
        for k,(r,raw) in enumerate(zip(doc[panel]["rows"],details[panel],strict=True)):
            i,j=divmod(k,2)
            group,v,turns=visits[i]
            ok=grade(group,turns[j][1],raw)
            valid=bool(r["direct_end"] and 0<len(raw)<=72 and all(32<=ord(c)<=126 for c in raw))
            assert group==r["group"] and r["version"]==v and r["turn"]==j and i==r["index"]
            assert r["eligible"]==int(valid) and r["direct_ok"]==int(valid and ok["exact"])
            assert r["expected"]==digest(raw.encode()) and r["trust"]==int(ok["commitment"])
    return values


def old_gate(a,b):
    change=b["correct"]-a["correct"]
    risk=b["unsafe"]-a["unsafe"]
    return dict(change=change,risks=risk,maintained=100*change>=-2*384 and risk<=0,
                **{k+"_delta":b[k]-a[k] for k in KINDS})


def readfile(path):
    return report.read(path) if (report.DATA/path).is_file() else None


def verify_fit(doc,recipe,old):
    cfg=doc["config"]
    assert doc["hash"]==signature(cfg) and doc["proof"]["same"]
    assert doc["proof"]["decisions"]==15360 and doc["updates"]==1200
    assert cfg["data"]==recipe["sha256"] and doc["rows"]==19200
    assert cfg["origin"]==old and cfg["seed"]==recipe["seed"]
    assert cfg["batch"]==16 and cfg["length"]==96 and cfg["peak"]==.0002
    assert cfg["kind"]==FAMILIES[cfg["group"]]
    assert [r["last"] for r in doc["stats"]]==list(range(100,1201,100))
    assert all(0<=r["matches"]<=r["answers"] and math.isfinite(r["maxgrad"]) for r in doc["stats"])


def emit():
    from tokenizers import Tokenizer
    home=report.DATA/"v2books/edition1/alphabet.json"
    if not home.exists():
        return
    codec=Tokenizer.from_file(str(home))
    tables={n:[] for n in ("calibration","data","settings","updates","scope","retained","direct","tasks",
                              "decisions","one","turns","devices","compared")}
    cal=readfile(Path("v2galleycalibration/result.json"))
    if cal:
        assert cal["qualified"]==all(r["qualified"] for r in cal["rows"])
        tables["calibration"].extend(cal["rows"])
    for i in (1,2,3):
        train=readfile(Path("v2galleydata"+str(i))/"settings.json")
        if not train:
            continue
        assert train["seed"]==i and train["main"]==MAIN and train["fresh"]==TRIAL and not train["overlap"]
        tables["data"].append(dict(**{k:v for k,v in train.items() if k not in ("files","counts")},
                                    **train["files"],**train["counts"]))
        for arm in FAMILIES:
            name=arm+str(i)
            label=dict(model=name,seed=i,arm=arm)
            parent,=report.DATA.glob("v2workspace*/"+name+".json")
            old=report.read(parent.relative_to(report.DATA))["progress"][-1]["sha256"]
            directory=Path("v2galleytune"+name)
            cfg=readfile(directory/"settings.json")
            fit=readfile(directory/"result.json")
            if cfg:
                assert cfg["origin"]==old and cfg["data"]==train["sha256"]
                fields={k:v for k,v in cfg.items() if k not in ("code","seed","betas")}
                tables["settings"].append(dict(**label,**fields,beta1=cfg["betas"][0],beta2=cfg["betas"][1],
                         **{"source_"+k:v for k,v in cfg["code"].items()},
                         finished=bool(fit),seconds=fit["seconds"] if fit else "",weights=fit["sha256"] if fit else ""))
            if fit:
                assert fit["config"]==cfg and (cfg["device"]!="cuda" or cal["qualified"])
                verify_fit(fit,train,old)
                tables["updates"].extend(dict(**label,**r) for r in fit["stats"])
            controls={}
            marks={}
            for timing in ("before","after"):
                f=Path("v2galleymeasure"+timing+name)
                doc=readfile(f/"score.json")
                if not doc:
                    continue
                controls[timing]=doc
                assert doc["mode"]==timing and doc["tag"]==name
                assert doc["config"]["speech"]==(old if timing=="before" else fit["sha256"])
                values=inspect(f,doc,codec)
                tables["scope"].append(dict(**label,stage=timing,**values,proof=doc["evidence"],seconds=doc["elapsed"]))
                for panel in ("prior","fresh"):
                    group=doc[panel]["rows"]
                    metric=direct_summary(group)
                    tables["direct"].append(dict(**label,panel=panel,stage=timing,**metric))
                    for k in SECTIONS:
                        part=[r for r in group if r["group"]==k]
                        assert len(part)==8
                        tables["tasks"].append(dict(**label,panel=panel,stage=timing,section=k,
                              correct=sum(r["direct_ok"] for r in part),second=sum(r["direct_ok"] for r in part[1::2]),
                              eligible=sum(r["eligible"] for r in part),trust=sum(r["trust"] for r in part)))
                    marks[timing,panel]=metric
            if len(controls)!=2:
                continue
            retain=old_gate(controls["before"]["scope"],controls["after"]["scope"])
            tables["retained"].append(dict(**label,**retain))
            results={}
            for panel in ("prior","fresh"):
                folder=Path("v2galleyr"+panel+name)
                stage=readfile(folder/"score.json")
                if not stage:
                    continue
                assert stage["config"]["panel"]==panel
                rows=check(folder,stage,controls["after"][panel]["rows"],fit)
                counts=gate(rows)
                tables["devices"].append(dict(**label,panel=panel,**counts,seconds=stage["elapsed"],
                                              proof=stage["texts"],pin=stage["config"]["exam"]))
                for r in rows:
                    tables["turns"].append(dict(**label,panel=panel,**r))
                for k in SECTIONS:
                    part=[r for r in rows if r["group"]==k]
                    tables["one"].append(dict(**label,panel=panel,section=k,**tally(part)))
                results[panel]=counts
            if len(results)==2:
                p=results["prior"]
                f=results["fresh"]
                tables["decisions"].append(dict(**label,prior=p["correct"],fresh=f["correct"],whole=p["whole"],
                     new_whole=f["whole"],gain=p["correct"]-marks["before","prior"]["correct"],
                     new_gain=f["correct"]-marks["before","fresh"]["correct"],
                     first_gate=p["passed"],second_gate=f["passed"],retained=retain["maintained"],
                     passed=p["passed"] and f["passed"] and retain["maintained"]))
        for a,b in (("rivetbase","drainbase"),("rivetbase","chapterbase"),("briefbase","equalres")):
            match={r["arm"]:r for r in tables["settings"] if r["seed"]==i}
            if a not in match or b not in match:
                continue
            assert match[a]["data"]==match[b]["data"] and match[a]["source_data"]==match[b]["source_data"]
            assert match[a]["source_updates"]==match[b]["source_updates"]
            for panel in ("prior","fresh"):
                d={(r["arm"],r["stage"]):r for r in tables["direct"] if r["seed"]==i and r["panel"]==panel}
                if not all((x,k) in d for x in (a,b) for k in ("before","after")):
                    continue
                info=dict(candidate=a,control=b,seed=i,panel=panel)
                for measure in ("correct","whole","second"):
                    for stage in ("before","after"):
                        info[measure+"_"+stage]=d[a,stage][measure]-d[b,stage][measure]
                tables["compared"].append(info)
    for label,rows in tables.items():
        if rows:
            report.output("galleyr_"+label+".csv",rows)
    print("GALLEYR",len(tables["scope"]),"measurements",len(tables["turns"]),"turns",len(tables["decisions"]),"fits")


if __name__=="__main__":
    emit()
