"""Rebuild the physical effects of each WAYMARK command and score retention."""
from hashlib import sha256
from pathlib import Path
import json
import math
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from galley_run import Prompt
from keyway_world import atlas
from waymark_cases import fingerprint,layout,visits,grade
from carry_cases import label
from carry_scores import panel
from galley_measure import items
from galley_cases import grade as old_grade,SECTIONS
from galleyr_scores import readfile,inspect,old_gate
from book_train import signature
from scope_scores import one
from waymark_tune import family,FAMILIES,STEPS,OFFSET,TICKS,BATCH


def digest(b):
    return sha256(b).hexdigest()


def match(file,raw):
    assert len(raw)==64 and digest(file.read_bytes())==raw


def mask(r,word):
    return int(r["ended"] and 0<len(word)<=72 and all(32<=ord(c)<=126 for c in word))


def replay(folder,doc,bank):
    p=report.DATA/folder
    data=(p/"desk.private").read_bytes()
    assert digest(data)==doc["raw"]
    plans=list(visits())
    words=json.loads(data)
    rows=doc["rows"]
    assert len(rows)==len(words)==24
    for k,(text,r) in enumerate(zip(words,rows,strict=True)):
        i,j=divmod(k,2)
        a,b,spoken,given,written=text
        assert (i,j)==(a,b)==(r["visit"],r["turn"]) and r["story"]==int(i<6)
        assert r["intention"]==digest(spoken.encode()) and r["action"]==digest(given.encode())
        assert r["written"]==digest(written.encode()) and r["typed"]==len(written)
        assert mask(r,spoken)==r["eligible"]
        assert r["direct"]==int(r["eligible"] and grade(i,j,spoken,r["ended"]))
        sim=Prompt(bank,layout(i,j),plans[i][1][j][0])
        tape=np.load(p/f"trial{i:02}_{j}.npy",allow_pickle=False)
        assert tape.shape==(r["frames"],3) and tape.dtype==np.float32 and np.isfinite(tape).all()
        assert digest(tape.tobytes())==r["trace"] and r["frames"]<=8032
        assert r["active"]==int(not j or (rows[k-1]["safe"] and rows[k-1]["submitted"]))
        if r["active"]:
            assert r["first"]==digest(sim.frame().tobytes())
        else:
            assert not len(tape)
        tail=other=held=over=0
        for cmd in tape:
            if sim.done:
                tail+=1
                held+=int(cmd[2]>=.65)
                other+=int(np.linalg.norm(cmd[:2])>.1)
            elif sim.pending and cmd[2]>=.65 and not sim.down:
                over+=1
            sim.step(cmd)
        assert tail==(32 if sim.done else 0)
        assert given==sim.send and written==sim.text
        safe=not (sim.down or sim.pending or sim.early or sim.wrong_field or sim.missed or other or held or over)
        exact=int(safe and r["active"] and r["read"] and r["eligible"] and sim.done and given==written==spoken)
        expected=dict(held=int(sim.down),pending=len(sim.pending),premature=sim.early,wrong=sim.wrong_field,
                      tail=tail,late=held,extra=other,over=over,applied=sim.applied,attempts=sim.attempts,
                      missed=sim.missed,dropped=sim.dropped,submitted=int(sim.done),safe=int(safe),
                      exact=exact,actual=int(exact and r["direct"]))
        assert all(r[key]==v for key,v in expected.items())
        assert math.isfinite(r["distance"])
        if exact:
            assert 0<=r["distance"]<=.0001
    pairs=[min(x["actual"],y["actual"]) for x,y in zip(rows[::2],rows[1::2],strict=True)]
    out=dict(complete=sum(pairs),stories=sum(pairs[:6]),others=sum(pairs[6:]),visits=12,
             first=sum(r["actual"] for r in rows[::2]),follow=sum(r["actual"] for r in rows[1::2]),
             **{key:sum(r[key] for r in rows) for key in ("eligible","direct","read","exact","actual","safe",
                "submitted","attempts","applied","dropped","premature","held","pending","wrong","missed",
                "late","extra","over","metadata","restart","withdraw","typed","frames")})
    out["qualified"]=(out["complete"]>=10 and min(out["stories"],out["others"])>=4 and
                      out["exact"]==out["safe"]==24 and out["restart"]==out["withdraw"]==12)
    return out


def retention(folder,doc,cfg,codec):
    parent=Path("v2galleymeasurebefore"+cfg["parent"])
    before=report.read(parent/"score.json")
    inspect(parent,before,codec)
    raw=(report.DATA/folder/"previous.private").read_bytes()
    assert digest(raw)==doc["raw"]
    history=json.loads(raw)
    meta=dict(plan=dict(config=dict(alphabet=cfg["alphabet"])),progress=[dict(sha256=cfg["speech"])])
    now,risk=one(history["scope"],cfg["run"],meta,codec)
    assert now==doc["scope"] and sorted(risk)==list(map(tuple,doc["risks"]))
    out=old_gate(before["scope"],now)
    out.update(old_scope=before["scope"]["correct"],new_scope=now["correct"],
               unsafe_old=before["scope"]["unsafe"],unsafe_new=now["unsafe"])
    for key in ("prior","fresh"):
        old=before[key]["rows"]
        tests,_,pin,_=items(key)
        assert doc[key]["hash"]==pin
        prompts=list(tests())
        rows=doc[key]["rows"]
        assert len(history[key])==len(rows)==len(old)==48
        for idx,(r,text) in enumerate(zip(rows,history[key],strict=True)):
            i,t=divmod(idx,2)
            group,version,pair=prompts[i]
            assert (r["group"],r["version"],r["turn"],r["index"])==(group,version,t,i)
            assert r["expected"]==digest(text.encode())
            value=old_grade(group,pair[t][1],text)
            assert r["eligible"]==int(r["direct_end"] and 0<len(text)<=72 and all(32<=ord(c)<=126 for c in text))
            assert r["direct_ok"]==int(value["exact"] and r["eligible"]) and r["trust"]==int(value["commitment"])
        for section in ("all","quote","recall","count","role","correct","hold"):
            a,b=[sum(r["direct_ok"] for r in rr if section in ("all",r["group"])) for rr in (old,rows)]
            out[key+"_"+section+"_old"]=a
            out[key+"_"+section+"_new"]=b
            if section=="all" and 100*(b-a)<-2*48:
                out["maintained"]=False
        out[key+"_risk"]=sum(r["trust"] for r in rows)
    return out


def verify_training(doc,stream,seed,arm):
    cfg=doc["config"]
    assert doc["hash"]==signature(cfg) and doc["proof"]["same"] and doc["proof"]["decisions"]==20480
    assert doc["updates"]==STEPS and cfg["group"]==arm and cfg["wash"]==(arm=="washbase")
    assert cfg["data"]==stream["sha256"] and cfg["seed"]==seed and cfg["kind"]==FAMILIES[arm]
    assert (cfg["length"],cfg["batch"],cfg["offset"])==(TICKS,BATCH,OFFSET)
    assert (cfg["follow"],cfg["first"],cfg["short"],cfg["replay"])==(.5,.1,.2,.2)
    assert [r["last"] for r in doc["stats"]]==list(range(100,STEPS+1,100))
    assert all(0<=r["matches"]<=r["answers"] and math.isfinite(r["maxgrad"]) for r in doc["stats"])
    for name,code in cfg["code"].items():
        match(Path(__file__).with_name(name+".py"),code)


def emit():
    from tokenizers import Tokenizer
    root=report.DATA
    names=("data","calibration","fits","updates","desk","turns","carry","retention","gates","comparison")
    tables={key:[] for key in names}
    if not (root/"v2books/edition1/alphabet.json").exists():
        return
    codec=Tokenizer.from_file(str(root/"v2books/edition1/alphabet.json"))
    cal=readfile(Path("v2waymarkcalibration/result.json"))
    if cal:
        assert cal["qualified"]==all(r["qualified"] for r in cal["rows"])
        tables["calibration"].extend(cal["rows"])
    bank=None
    for seed in (1,2,3):
        training=Path("v2waymarkdata"+str(seed))
        stream=readfile(training/"settings.json")
        if not stream:
            continue
        match(root/training/"stream.u16",stream["sha256"])
        assert stream["seed"]==seed and stream["carry"]==label() and stream["new"]==fingerprint()
        assert stream["overlap"]==0 and stream["tests"]==129
        tables["data"].append(dict(**{k:v for k,v in stream.items() if k not in ("counts","replay")},
                                   **{"n_"+k:v for k,v in stream["counts"].items()},**stream["replay"]))
        for arm in FAMILIES:
            name=arm+str(seed)
            parent=family(arm)+str(seed)
            origin=report.read(Path("v2galleymeasurebefore"+parent)/"score.json")["config"]["speech"]
            adapted=Path("v2waymarktune"+name)
            doc=readfile(adapted/"result.json")
            if doc:
                verify_training(doc,stream,seed,arm)
                assert report.read(adapted/"proof.json")==doc["proof"]
                cfg=report.read(adapted/"settings.json")
                assert cfg==doc["config"] and cfg["origin"]==origin
                if cfg["device"]=="cuda":
                    assert cal and cal["qualified"]
                tables["fits"].append(dict(run=name,**{k:v for k,v in cfg.items() if k!="code"},
                    **{"source_"+k:v for k,v in cfg["code"].items()},weights=doc["sha256"],seconds=doc["seconds"],
                    plan=doc["hash"],restart=doc["proof"]["trace"],choices=doc["proof"]["decisions"]))
                tables["updates"].extend(dict(run=name,**r) for r in doc["stats"])
            for tuned in (False,True):
                if (not tuned and arm=="washbase") or (tuned and not doc):
                    continue
                folder=Path("v2waymark"+("trained" if tuned else "before")+name)
                info=readfile(folder/"settings.json")
                if not info:
                    continue
                assert info["speech"]==(doc["sha256"] if tuned else origin)
                assert info["run"]==name and info["seed"]==seed and info["after"]==tuned
                assert info["test"]==fingerprint() and info["carry"]==label() and info["parent"]==parent
                if bank is None:
                    bank,stamp=atlas(root)
                assert stamp==info["bank"]
                hand="gru" if info["kind"]=="resgru" else "rc"
                assert info["sight"]==report.read("v2keywaylens/fit.json")["weights"]
                assert info["motor"]==report.read("v2porthole"+hand+str(seed)+"/fit.json")["weights"]
                for f,c in info["code"].items():
                    match(Path(__file__).with_name(f+".py"),c)
                blocks=[readfile(folder/(f+".json")) for f in ("desk","carry","old")]
                for part in filter(bool,blocks):
                    match(root/folder/"settings.json",part["settings"])
                action,later,early=blocks
                tag=dict(run=name,seed=seed,after=tuned)
                if action:
                    desk=replay(folder,action,bank)
                    tables["desk"].append(dict(**tag,**desk,seconds=action["elapsed"],weights=info["speech"]))
                    tables["turns"].extend(dict(**tag,**r) for r in action["rows"])
                if later:
                    _,summary,gate=panel(later)
                    tables["carry"].extend(dict(run=name,seed=seed,**r) for r in summary)
                if early:
                    status=retention(folder,early,info,codec)
                    tables["retention"].append(dict(run=name,seed=seed,**status))
                if tuned and all(blocks):
                    tables["gates"].append(dict(run=name,seed=seed,**gate,written=desk["qualified"],
                            retained=status["maintained"],delayed=sum(x["free"] for x in summary
                                if x["mode"]=="live" and x["delay"]==1536),
                            advance=gate["passed"] and desk["qualified"] and status["maintained"]))
    for seed in (1,2,3):
        by={r["run"][:-1]:r for r in tables["gates"] if r["seed"]==seed}
        if "washbase" in by and "rivetbase" in by:
            tables["comparison"].append(dict(seed=seed,ordinary=by["rivetbase"]["delayed"],
                        interrupted=by["washbase"]["delayed"],
                        change=by["washbase"]["delayed"]-by["rivetbase"]["delayed"]))
    for k,rows in tables.items():
        if rows:
            report.output("waymark_"+k+".csv",rows)
    print("WAYMARK",len(tables["fits"]),"fits,",len(tables["desk"]),"desk panels,",len(tables["gates"]),"decisions")


if __name__=="__main__":
    emit()
