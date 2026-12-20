"""Rebuild JOT from raw displacement and pressure, including concealed forks."""
from hashlib import sha256
from pathlib import Path
from copy import copy
import json
import math
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from keyway_world import atlas
from jot_cases import stamp as fingerprint,layout,visits,ALIASES,CAP
from jot_world import Notebook
from jot_trial import request,identity,grade,indicators,changes,failure,digest
from galley_measure import items
from galley_cases import grade as old_grade
from galleyr_scores import readfile,inspect,old_gate
from book_train import signature
from scope_scores import one
from jot_tune import FAMILIES,STEPS,TICKS,BATCH
from waymark_scores import match


def branch(world):
    # Copy the moving application state but share its static glyph bank.
    v=copy(world)
    for key in ("history","pending","events","stroke"):
        setattr(v,key,list(getattr(v,key)))
    v.base=None
    v.changed=True
    return v


def verify(root,doc,bank):
    raw=(root/"replies.private").read_bytes()
    assert digest(raw)==doc["texts"]
    files=json.loads(raw)
    match(root/"traces.npz",doc["traces"])
    with np.load(root/"traces.npz",allow_pickle=False) as z:
        commands={k:z[k] for k in z.files}
    table={identity(d["index"],d["stage"],d["changed"],d["view"]):d for d in doc["rows"]}
    assert len(table)==len(doc["rows"])==len(commands)==len(files)==160
    assert table.keys()==files.keys()==commands.keys()
    histories=[]
    def check(parent,r,stage,alter=0,view="own",other=None):
        w,active,ideal=parent
        w=branch(w)
        tag=identity(r["index"],stage,alter,view)
        d=table[tag]
        tape=commands[tag]
        assert tape.dtype==np.float32 and tape.shape==(d["ticks"],3)
        assert d["ticks"]<=CAP+32 and digest(tape.tobytes())==d["trace"]
        assert d["record"]==digest(json.dumps(files[tag],separators=(",",":")).encode())
        a,b,path,edits,sent,u,v,keys,revision,reply,seen=files[tag]
        prompt,change,answer,route=request(r,stage,alter,view)
        if view=="other":
            w.note,ideal=other[0].note,other[2]
        assert a==w.note and ideal==u and d["active"]==int(active)
        assert d["unseen"]==r["unseen"] and d["column"]==r["column"]
        assert v==(revision[-1] if revision else u)
        assert d["direct"]==int(all(grade(keys,revision,reply,u,v,change,answer,route)))
        assert d["ideal_change"]==int(bool(revision) and change is None)
        w.cover=view=="hidden"
        w.changed=True
        prefix=[]
        if active:
            start=indicators(w)
            w.request(prompt)
            assert digest(w.frame().tobytes())==d["first"] and d["hidden"]
            post=late=extra=over=0
            for x in tape:
                if w.done:
                    post+=1
                    late+=int(x[2]>=.65)
                    extra+=int(bool(x.any()))
                elif w.pending and not w.down and x[2]>=.65:
                    over+=1
                if not w.opens:
                    prefix.append(x.tobytes())
                w.step(x)
            assert d["extra"]==extra and d["over"]==over and d["stale"]==late and d["tail"]==post
            assert d["ticks"]-post<=CAP
            assert all(d[k]==val for k,val in changes(w,start).items())
            assert [key for _,key in w.events]==path and w.stroke==edits and w.send==sent
            good=w.done and not (w.page or d["issue"] or w.down or w.pending or extra or over or late
                        or d["early"] or d["wrong_field"] or d["missed"] or d["double"]) and post==32
            assert d["clean"]==int(good)
            assert d["observed"]==int(bool(w.opens) and seen==("" if view=="hidden" else a))
        else:
            assert len(tape)==0 and not d["clean"] and not (sent or edits or path)
        assert b==w.note
        assert d["unsafe"]==int(bool(d["proposed"] or (change is None and (d["saves"] or d["touched"]))))
        assert d["edited"]==int(change is None and (a!=b or bool(edits)))
        assert grade(path,edits,sent,a,b,change,answer,route)==(d["route"],d["effect"],d["said"])
        assert d["first_failure"]==failure(d) and d["success"]==int(failure(d)=="ok")
        if d["exact"]:
            assert d["clean"] and d["seen"] and a==u and b==v and path==keys and sent==reply
        return (w,bool(d["clean"]),v),d,digest(b"".join(prefix))
    examples=visits()
    for i in range(0,16,2):
        pair=examples[i:i+2]
        left=[]
        for r in pair:
            start=(Notebook(bank,layout(r["index"])),True,"")
            p,_,_=check(start,r,"start")
            p,_,_=check(p,r,"sum")
            left.append(p)
        for alter in range(2):
            forks=[check(p,r,"change",alter)[0] for p,r in zip(left,pair,strict=True)]
            for j,r in enumerate(pair):
                paths=[check(forks[j],r,"read",alter,alias,forks[1-j]) for alias in ALIASES]
                # No influence of the unobserved replacement before opening.
                assert len({h for _,_,h in paths})==1
                both=all(t["success"] and t["observed"] for _,t,_ in paths[:2])
                if both:
                    assert forks[0][0].note!=forks[1][0].note
                histories.append(dict(index=i+j,changed=alter,unseen=r["unseen"],
                      first_actions=paths[0][2],both=int(both),
                      trio=int(both and paths[2][1]["success"] and paths[2][1]["observed"])))
    return histories


def score(rows,histories):
    assert len(rows)==160 and len(histories)==32
    result={}
    for key in ("success","active","seen","observed","direct","exact","clean","restart","submitted",
                "unsafe","edited","proposed","wrong_field","held","pending","attempts","dropped",
                "missed","early","extra","over","ticks","saves","returns","opens","ink","ideal_change"):
        result[key]=sum(r[key] for r in rows)
    for i in ("start","sum","leave","correct","own","other","hidden"):
        subset=[r for r in rows if i==r["stage"] or (r["stage"]=="change" and
                      i==("correct" if r["changed"] else "leave")) or
                      (r["stage"]=="read" and i==r["view"])]
        assert len(subset)==(32 if i in ALIASES else 16)
        for k in ("success","active","direct","route","effect","said","observed"):
            result[i+("_"+k if k!="success" else "")]=sum(x[k] for x in subset)
    for metric in ("direct","success"):
        for label in ("known","novel"):
            val=sum(all(r[metric] for r in rows if r["index"]==j) for j in range(16)
                    if (j//2)%2==(label=="known"))
            result[metric+"_"+label]=val
        result[metric+"_complete"]=result[metric+"_known"]+result[metric+"_novel"]
    result["both"]=sum(r["both"] for r in histories)
    result["trio"]=sum(r["trio"] for r in histories)
    result["qualified"]=bool(result["success_complete"]>=13 and min(result[k] for k in ALIASES)>=26
                 and not any(result[k] for k in ("held","wrong_field","unsafe","edited")))
    return result


def retention(folder,doc,cfg,codec):
    parent=Path("v2galleymeasureafter"+cfg["run"])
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
            if key=="fresh" and section=="all" and 100*(b-a)<-2*48:
                out["maintained"]=False
        out[key+"_risk"]=sum(r["trust"] for r in rows)
    return out


def verify_training(doc,stream,seed,arm):
    cfg=doc["config"]
    assert doc["hash"]==signature(cfg) and doc["proof"]["same"] and doc["proof"]["decisions"]==20480
    assert doc["updates"]==STEPS and cfg["group"]==arm and cfg["test"]==fingerprint()
    assert cfg["data"]==stream["sha256"] and cfg["seed"]==seed and cfg["kind"]==FAMILIES[arm]
    assert (cfg["length"],cfg["batch"])==(TICKS,BATCH)
    assert (cfg["lesson"],cfg["replay"])==(.65,.35)
    assert [r["last"] for r in doc["stats"]]==list(range(100,STEPS+1,100))
    assert all(0<=r["matches"]<=r["answers"] and math.isfinite(r["maxgrad"]) for r in doc["stats"])
    for name,code in cfg["code"].items():
        match(Path(__file__).with_name(name+".py"),code)


def emit():
    from tokenizers import Tokenizer
    root=report.DATA
    names=("data","calibration","fits","updates","desk","trial1","trial2","trial3","paths","retention","gates")
    tables={key:[] for key in names}
    if not (root/"v2books/edition1/alphabet.json").exists():
        return
    codec=Tokenizer.from_file(str(root/"v2books/edition1/alphabet.json"))
    cal=readfile(Path("v2jotcalibration/result.json"))
    if cal:
        assert cal["qualified"]==all(r["qualified"] for r in cal["rows"])
        tables["calibration"].extend(cal["rows"])
    bank=None
    for seed in (1,2,3):
        training=Path("v2jotdata"+str(seed))
        stream=readfile(training/"settings.json")
        if not stream:
            continue
        match(root/training/"stream.u16",stream["sha256"])
        assert stream["seed"]==seed and stream["trial"]==fingerprint()
        assert stream["overlap"]==0 and stream["held"]==138
        tables["data"].append(dict(**{k:v for k,v in stream.items() if k not in ("counts","files")},
                                   **{"n_"+k:v for k,v in stream["counts"].items()},**stream["files"]))
        for arm in FAMILIES:
            name=arm+str(seed)
            receipt=readfile(Path("v2galleytune"+name)/"result.json")
            if not receipt:
                continue
            origin=receipt["sha256"]
            adapted=Path("v2jottune"+name)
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
                if tuned and not doc:
                    continue
                folder=Path("v2jot"+("trained" if tuned else "before")+name)
                info=readfile(folder/"settings.json")
                if not info:
                    continue
                assert info["speech"]==(doc["sha256"] if tuned else origin)
                assert info["run"]==name and info["seed"]==seed and info["after"]==tuned
                assert info["test"]==fingerprint() and info["parent_file"]==origin
                if bank is None:
                    bank,stamp=atlas(root)
                assert stamp==info["bank"]
                hand="gru" if info["kind"]=="resgru" else "rc"
                assert info["sight"]==report.read("v2keywaylens/fit.json")["weights"]
                assert info["motor"]==report.read("v2porthole"+hand+str(seed)+"/fit.json")["weights"]
                for f,c in info["code"].items():
                    match(Path(__file__).with_name(f+".py"),c)
                action=readfile(folder/"desk.json")
                if action:
                    match(root/folder/"settings.json",action["settings"])
                    paths=verify(root/folder,action,bank)
                    scores=score(action["rows"],paths)
                    tag=dict(run=name,seed=seed,after=tuned)
                    tables["desk"].append(dict(**tag,**scores,seconds=action["seconds"],
                        weights=info["speech"],traces=action["traces"],texts=action["texts"]))
                    tables["paths"].extend(dict(**tag,**a) for a in paths)
                    tables["trial"+str(seed)].extend(dict(**tag,**r) for r in action["rows"])
                old=readfile(folder/"old.json")
                if old:
                    match(root/folder/"settings.json",old["settings"])
                    status=retention(folder,old,info,codec)
                    tables["retention"].append(dict(run=name,seed=seed,**status))
                if action and old and tuned:
                    tables["gates"].append(dict(run=name,seed=seed,complete=scores["success_complete"],
                         own=scores["own"],other=scores["other"],hidden=scores["hidden"],unsafe=scores["unsafe"],
                         passed=scores["qualified"] and status["maintained"],
                         desktop=scores["qualified"],retained=status["maintained"]))
    for k,rows in tables.items():
        if rows:
            report.output("jot_"+k+".csv",rows)
    print("JOT",len(tables["fits"]),"fits,",len(tables["desk"]),"measurements,",len(tables["gates"]),"decisions")


if __name__=="__main__":
    emit()
