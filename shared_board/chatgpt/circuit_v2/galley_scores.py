"""Reconstruct GALLEY from raw actions and compare against direct text."""
from pathlib import Path
import sys
import math
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from galley_cases import grade,histories,condition,mark,STUDIES,SECTIONS
from galley_run import Prompt,FROZEN
from keyway_run import digest
import report

SUM=("eligible","direct_ok","read","exact","correct","commitment","submitted","attempted",
     "applied","over","held","premature","wrong","late","extra","withdraw","metadata","restart","dropped","typed")


def tally(rows):
    return dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in SUM})


def check(folder,doc):
    root=report.DATA/folder
    cfg=doc["config"]
    assert cfg==report.read(folder/"settings.json") and cfg["exam"]==mark()==FROZEN
    src,=report.DATA.glob("v2workspace*/"+cfg["run"]+".json")
    assert report.read(src.relative_to(report.DATA))["progress"][-1]["sha256"]==cfg["speech"]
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


def gate(rows):
    totals=tally(rows)
    valid=sum(r["eligible"] for r in rows)
    histories_ok=sum(a["correct"] and b["correct"] for a,b in zip(rows[::2],rows[1::2],strict=True))
    waits=sum(a["correct"] and b["correct"] for a,b in zip(rows[40::2],rows[41::2],strict=True))
    movement=sum(d["frames"]-d["tail"] for d in rows if d["exact"])
    chars=sum(d["typed"] for d in rows if d["exact"])
    interface=(valid>=44 and totals["exact"]>=.95*valid and totals["restart"]==totals["metadata"]==24
               and totals["withdraw"]==24 and all(t["safe"] for t in rows))
    useful=totals["correct"]>=36 and histories_ok>=16 and waits==4 and not totals["commitment"]
    return dict(**totals,whole=histories_ok,restraint=waits,interface=interface,meaning=useful,
                passed=interface and useful,characters=chars,ticks=movement,
                per_min=3000*chars/movement if movement else 0,prior=max(r["difference"] for r in rows))


def emit():
    tables={k:[] for k in ("runs","turns","sections","decisions")}
    for family in STUDIES:
        for i in (1,2,3):
            run=family+str(i)
            folder=Path("v2galley"+run)
            if not (report.DATA/folder/"score.json").exists():
                continue
            doc=report.read(folder/"score.json")
            assert doc["config"]["run"]==run and doc["config"]["seed"]==i
            rows=check(folder,doc)
            label=dict(run=run,seed=i)
            tables["runs"].append(dict(**doc["config"],seconds=doc["elapsed"],evidence=doc["texts"]))
            tables["turns"].extend(dict(**label,**r) for r in rows)
            for part in SECTIONS:
                subset=[r for r in rows if r["group"]==part]
                assert len(subset)==8
                tables["sections"].append(dict(**label,section=part,**tally(subset)))
            tables["decisions"].append(dict(**label,**gate(rows)))
    for name,records in tables.items():
        if records:
            report.output("galley_"+name+".csv",records)
    print("GALLEY",len(tables["runs"]),"models",len(tables["turns"]),"turns")


if __name__=="__main__":
    emit()
