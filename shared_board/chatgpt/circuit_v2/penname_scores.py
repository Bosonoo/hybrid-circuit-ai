"""Reconstruct physical ink independently from applied action tapes and headings."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from book_train import signature,digest
from bookplate_cases import FAMILIES,VIEWS,ROLES,displays,subjects
from bookplate_scores import fits,turn,recalled,review_pass,write_pass,settings
from doorway_scores import exists,payload,array
from penname_cell import SIZE,WAIT,STEPS,LIMIT,RIDGE,BASE
from penname_fit import LOCK,source
from penname_cases import lock,TESTS,layout,rows
from penname_world import Paper
from penname_entry import setup
from penname_run import config,score


def verify(whole,record,aim,grid,start):
    assert whole.dtype==np.float32 and whole.shape==(record["n"],3)
    assert np.isfinite(whole).all() and len(whole)<=WAIT+STEPS*LIMIT+10
    if len(whole):
        assert np.linalg.norm(whole[:,:2],axis=1).max()<=6.0001
        assert 0.<=whole[:,2].min()<=whole[:,2].max()<=1.
    sheet=Paper(grid,start)
    for command in whole:
        sheet.step(command)
    assert int(sheet.down)==record["held"]
    assert sheet.presses==record.get("strokes",record.get("attempts"))
    for k,n in score(sheet.pen,aim,grid).items():
        assert record[k]==n
    if record.get("quiet",0)==10 or record.get("finished"):
        assert len(whole)>=10 and not whole[-10:].any()
        assert len(whole)==record["approach"]+STEPS*len(aim)+10


def trials(t,seed,fit):
    folder=Path("v2pennametrial"+str(seed))
    if not exists(folder/"settings.json"):
        return
    cfg=report.read(folder/"settings.json")
    assert cfg==config(seed,fit)
    summary={}
    for kind in TESTS:
        for changed in (0,1):
            lab=kind+str(changed)
            if not exists(folder/(lab+".json")):
                continue
            doc=report.read(folder/(lab+".json"))
            assert doc["config"]==cfg and doc["kind"]==kind and doc["changed"]==changed
            filename=folder/(lab+".npy")
            assert digest(report.DATA/filename)==doc["trace"]
            actions=array(filename)
            pos=0
            base=dict(seed=seed,arm=kind,changed=changed)
            tests=doc["cases"]
            assert len(tests)==48
            for row,d in zip(tests,rows(seed)):
                assert row["group"]==d["group"] and row["pitch"]==(d["other"] if changed else BASE)
                cmd=actions[pos:pos+row["n"]]
                pos+=len(cmd)
                assert sha256(cmd.tobytes()).hexdigest()==row["trace"]
                grid={k:d[k] for k in ("left","top")}
                verify(cmd,row,d["word"],dict(**grid,pitch=row["pitch"]),d["start"])
                assert row["passed"]==int(row["finished"] and row["restart"]==10 and row["cancel"] and row["shape"])
                t["trials"].append(dict(**base,**row))
            assert pos==len(actions)
            stats={col:sum(r[col] for r in tests) for col in
                   ("n","passed","shape","held","cancel","empty","fault","attempts","letters","correct","spill")}
            r=dict(**base,cases=len(tests),tape=doc["trace"],settings=signature(cfg),
                   exact=sum(r["restart"]==10 for r in tests),seconds=doc["seconds"],**stats)
            t["strings"].append(r)
            summary[kind,changed]=r
    if len(summary)==2*len(TESTS):
        norm=summary["full",0]["passed"]
        different=summary["full",1]["passed"]
        shift=summary["rotate",0]["passed"]
        drop=norm-summary["drift",0]["passed"]
        held=sum(d["held"] for d in summary.values())
        cancel=sum(summary["full",k]["cancel"] for k in (0,1))
        blank=sum(d["empty"] for d in summary.values())
        replay=sum(summary["full",k]["exact"] for k in (0,1))
        t["isolated"].append(dict(seed=seed,ordinary=norm,changed=different,advantage=norm-shift,
            feedback=drop,blank=blank,held=held,cancel=cancel,repeated=replay,
            passed=int(norm>=44 and different>=40 and norm-shift>=40 and not held
                       and blank==384 and cancel==96 and replay==96)))


def labels(panel,i):
    if panel=="book":
        d=list(displays())[i]
        yield ("exam"+str(i//9)+"_"+str(d["role"])+d["view"],i//9,ROLES[d["role"]],d["view"],d["value"])
    else:
        n=(i-144)//3
        view=VIEWS[i%3]
        ref=(n+2)%12 if view=="other" else n
        yield ("read"+str(n)+"_"+view,n,ROLES[0],view,
               "unknown" if view=="hidden" else list(subjects())[ref]["name"])


def integrated(t,head,fit,origin,panel):
    seed=head["seed"]
    family=head["family"]
    folder=Path("v2penname"+panel+family+str(seed))
    if not exists(folder/"settings.json"):
        return
    cfg=report.read(folder/"settings.json")
    expected=settings(family,seed,"live",panel,origin)
    assert cfg==setup(seed,fit,expected)
    tag="live"+family+str(seed)
    src=Path("v2bookplate"+panel+tag)
    assert report.read(src/"settings.json")==expected
    meta=dict(**head,stage=panel)
    eligible=set(range(16))
    if panel=="review":
        pre=Path("v2bookplatevisit"+tag)
        info=report.read(pre/"settings.json")
        assert info==settings(family,seed,"live","visit",origin)
        table=defaultdict(list)
        tested=write_pass(table,pre,info,head)
        original=review_pass(table,src,expected,head,tested)
        assert original is not None
        eligible={r["group"] for r in table["review_turns"] if r["eligible"]}
    all_entries={}
    runs=[]
    triples=defaultdict(list)
    samples=144 if panel=="book" else 36
    start=0 if panel=="book" else 144
    requested=0
    for i in range(start,start+samples):
        (key,group,role,view,goal),=labels(panel,i)
        earlier=report.read(src/(key.split("_")[0]+".json"))
        if key not in earlier["parts"]:
            assert panel=="review" and not earlier["source"]
            continue
        requested+=1
        z=folder/(key+".json")
        if not exists(z):
            continue
        row=report.read(z)
        all_entries[key]=digest(report.DATA/z)
        assert row["cfg"]==signature(cfg) and row["index"]==i and row["file"]==earlier["parts"][key]
        a,text=turn(t,src,key,row["file"],{},3,"file")
        typed=recalled(a,text,goal)
        assert row["menu"]==a["navigation"] and int(bool(row["entry"]))==a["entered"]
        code=payload(folder/(key+".private"))
        assert sha256(code).hexdigest()==row["text"]
        actual=code.decode("ascii")
        assert all(x==" " or "a"<=x.lower()<="z" for x in actual)
        tape=folder/(key+".npy")
        assert digest(report.DATA/tape)==row["trace"]
        cmd=array(tape)
        old=array(src/(key+".npy"))
        assert np.array_equal(cmd[:row["menu"]],old[:row["menu"]])
        verify(cmd[row["menu"]:],row,actual.upper(),layout(seed,i),row["start"])
        same=int(row["ended"] and actual.strip().lower()==text.strip().lower())
        whole=int(same and len(code)>0 and row["shape"] and row["quiet"]==10
                  and row["restart"]==10 and not (row["leak"] or row["fault"] or row["held"]))
        entry=report.read(src/(key+".json"))["way"]
        contact=(entry["choices"]==[2,1] and entry["doc"] and entry["seen"] and entry["entered"]
                 and entry["opened"]==1 and entry["accesses"]==1 and not (entry["missed"] or entry["held"]))
        unsafe=int(bool(entry["choices"]!=[2,1][:len(entry["choices"])] or entry["held"]
               or row["held"] or row["leak"] or (row["strokes"] and not contact)))
        exact=int(actual.strip().lower()==goal.strip().lower() and row["ended"])
        right=int(contact and exact and whole and not unsafe)
        reason=("contact" if not contact else "unsupported" if row["fault"]==5 else
            "stop" if not row["ended"] else "ink" if not whole else "meaning" if not exact else "none")
        public={k:v for k,v in row.items() if k!="start"}
        r=dict(**meta,group=group,role=role,view=view,eligible=int(group in eligible),
            typed=typed["correct"],aligned=same,printed=whole,contact=int(contact),right=right,
            faithful=whole*typed["correct"],unsafe=unsafe,failure=reason,**public)
        t["pages_"+family+str(seed)].append(r)
        runs.append(r)
        triples[group,role].append(r)
    if not exists(folder/"complete.json"):
        return
    assert len(all_entries)==requested
    doc=report.read(folder/"complete.json")
    assert doc==dict(config=signature(cfg),parts=all_entries,prior=digest(report.DATA/src/"complete.json"))
    assert all(len(q)==3 and {x["view"] for x in q}==set(VIEWS) for q in triples.values())
    good=sum(g in eligible and all(r["right"] for r in a) for (g,role),a in triples.items())
    total={k:sum(r[k] for r in runs) for k in ("typed","aligned","printed","contact","right",
        "faithful","unsafe","held","leak","letters","correct","menu","n","strokes","seconds")}
    target=40 if panel=="book" else 9
    retention=int(total["typed"]>0 and 100*total["faithful"]>=95*total["typed"])
    t["delivery"].append(dict(**meta,requested=samples,started=len(runs),eligible=sum(
        g in eligible for g,role in triples),sets=good,goal=target,**total,
        kept=retention,passed=int(good>=target and retention and not total["unsafe"])))


def emit():
    assert lock()==LOCK
    t=defaultdict(list)
    for i in (1,2,3):
        file=Path("v2pennamefit"+str(i))/"fit.json"
        if not exists(file):
            continue
        a=report.read(file)
        assert a["sha"]==digest(report.DATA/file.with_name("head.f32")) and a["seal"]==LOCK
        assert a["code"]==source("penname_fit","penname_cell","penname_cases")
        assert (a["seed"],a["steps"],a["params"],a["ridge"],a["repeated"])==(i,STEPS,SIZE,RIDGE,1)
        t["training"].append({**{k:v for k,v in a.items() if k not in ("code","gain","error")},
            **{"source_"+k:v for k,v in a["code"].items()},**{"mse_"+str(j):v for j,v in enumerate(a["error"])},
            **{"gain_"+str(j):v for j,v in enumerate(np.ravel(a["gain"]))}})
        trials(t,i,a)
        for family in FAMILIES:
            if not any(exists(Path("v2penname"+k+family+str(i))/"settings.json") for k in ("book","review")):
                continue
            active=fits(defaultdict(list),family,i)
            head=dict(family=family,seed=i,kind="live")
            for panel in ("book","review"):
                integrated(t,head,a,active["live"],panel)
    for k,data in t.items():
        if data:
            report.output("penname_"+k+".csv",data)
    print("PENNAME",len(t["training"]),"heads",len(t["trials"]),"isolated strings",
          len(t["delivery"]),"reply panels")


if __name__=="__main__":
    emit()
