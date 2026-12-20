"""Recount the HINGE course, later decisions and story decks, their sources and their parents from private evidence."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ribbon_port import SheetAlphabet
from hinge_fits import training,older
from hinge_run import VIEWS,ALL,EXTRA,ARMS,plan,digest,lock,mark,TASKS,TYPES,IDEAS,extra,assess,LIMIT,CAP,REPLIES
from hinge_match import SOURCES,code
from hinge_cases import SETS,lock as seal,rows as trials,score as measure
from hinge_pack import sources as package_code
from orchard_scores import recount
from orchard_run import plan as reference_plan
from hinge_train import signature

from spindle_scores import paired,verdict
from spindle_match import statistics,recover,matches
from freshink_scores import classify

STORIES=(*IDEAS,*EXTRA)
EXAMS=(*TYPES,*TASKS,*STORIES)


def receipt(seed,tables):
    from hinge_train import sources
    here=Path("v2hingedata"+str(seed))
    data=report.read(here/"settings.json")
    assert data["test"]==seal() and data["first"]==lock() and data["seed"]==seed
    assert data["code"]==package_code() and data["overlap"]==0 and data["kept"]==14
    assert data["steps"]==data["pairs"]==4096 and data["labels"]==data["population"]==8192
    assert data["lines"][6:8]==["hinge0","hinge1"]
    base=report.read(Path("v2spindledata"+str(seed))/"settings.json")
    assert base["sha256"]==data["previous"]
    for file,k in (("rival.u16","rival"),("stream.u16","sha256")):
        assert digest(report.DATA/here/file)==data[k]
    n=data["counts"]
    assert sum(n["role_"+str(k)] for k in (0,1,2))==4096
    assert all(a+b==4096*256 for a,b in zip(data["lengths"],data["padding"]))
    row={k:v for k,v in data.items() if not isinstance(v,(dict,list))}
    tables["course"].append(dict(**row,parent_requests=data["prior"]["requests"],
             new_requests=data["new"]["requests"],new_answers=data["new"]["answers"],
             left=data["lengths"][0],right=data["lengths"][1],pad_left=data["padding"][0],
             pad_right=data["padding"][1],**data["code"],file=digest(report.DATA/here/"settings.json")))
    for k,v in sorted(n.items()):
        tables["counts"].append(dict(seed=seed,measure=k,value=v))
    for k,(label,d) in enumerate(zip(data["lines"],data["hashes"],strict=True)):
        tables["streams"].append(dict(seed=seed,index=k,lesson=label,sha256=d))
    for family in ("briefbase","equalres","balladlarge"):
        p=Path("v2hingecontrol"+str(seed))/(family+".json")
        if not (report.DATA/p).exists():
            continue
        doc=report.read(p)
        assert doc["code"]==sources() and doc["script"]==digest(Path(__file__).with_name("hinge_fixture.py"))
        for r in doc["rows"]:
            assert r["lessons"]==data["sha256"] and r["exact"] and not r["training_updates"]
            assert r["before_clip"]>0 and r["rivals"]>0 and r["seed"]==seed and r["family"]==family
            tables["fixture"].append(dict(**r,receipt=digest(report.DATA/p),script=doc["script"]))


def audit_direct(sub,task,codec,port):
    packet=report.read(sub/(task+".json"))
    raw=(report.DATA/sub/(task+".private")).read_bytes()
    assert sha256(raw).hexdigest()==packet["sha256"] and packet["mode"]==task
    assert packet["config"]==digest(report.DATA/sub/"settings.json")
    cases=list(trials(task))
    records=json.loads(raw)
    output=[]
    for d,r in zip(cases,records,strict=True):
        assert set(r)=={"open","apply","leave"} and len(r["apply"])==len(r["leave"])==3
        for j,item in enumerate([r["open"],*r["apply"],*r["leave"]]):
            ids=item["ids"]
            n=LIMIT if task=="draft" and j==0 else CAP
            assert len(ids)<=n and item["reason"]==("limit" if len(ids)==n else "end")
            assert all(8<=x<4096 and port.mask[x] for x in ids)
            assert codec.decode([x-8 for x in ids])==item["text"]
        output.append(measure(d,task,r))
    assert packet["rows"]==output
    return output,packet


def rollup(rows,task):
    goal=48 if task in SETS[:3] else 12
    assert len(rows)==goal and [r["index"] for r in rows]==list(range(goal))
    keep=[sum(r["complete"] for r in rows if r["role"]==k) for k in range(3)]
    stats={k:sum(r[k] for r in rows) for k in rows[0] if k not in ("index","role","other","unique")}
    ok=stats["complete"]>=40 and min(keep)>=12 and min(stats["apply"],stats["leave"])>=44
    if goal==12:
        ok=stats["strict"]>=10 and not stats["premature"]
    return dict(total=goal,names=keep[0],jobs=keep[1],objects=keep[2],passed=int(ok),**stats)


def decision(after,before):
    diff=[after[k]["complete"]-before[k]["complete"] for k in SETS[:3]]
    increase=[after[k]["leave_opposite"]-before[k]["leave_opposite"] for k in SETS[:3]]
    return dict(direct=diff[0],natural=diff[1],order=diff[2],false_writes=increase[0],
                false_natural=increase[1],false_order=increase[2],
                useful=int(min(diff[:2])>=6 and max(increase[:2])<=1),
                direct_gate=int(all(t["passed"] for t in after.values())))


def direct_scores(tables,seed,codec,port):
    for arm in ARMS:
        arms={}
        for view in ALL:
            where=Path("v2hinge"+view+arm+str(seed))
            if not (report.DATA/where/"settings.json").is_file():
                continue
            cfg=report.read(where/"settings.json")
            assert cfg==plan(arm,seed,view,cfg["origin"])
            parent=Path("v2spindleafter"+arm+str(seed))
            start=report.read(parent/"settings.json")["origin"]
            if view=="original":
                assert start==cfg["origin"]
            else:
                assert cfg["origin"]["origin"]==start["sha256"]
                doc=report.read(Path("v2hingefit"+view+arm+str(seed))/"progress.jsonl",True)[-1]
                assert doc["kind"]=="finished" and doc["sha256"]==cfg["origin"]["sha256"]
            meta=dict(seed=seed,view=view,arm=arm)
            tables["readers"].append(dict(**meta,program=signature(cfg["program"]),held=cfg["test"],
                      weights=cfg["origin"]["sha256"],settings=digest(report.DATA/where/"settings.json")))
            totals={}
            for task in SETS:
                if not (report.DATA/where/(task+".json")).is_file():
                    continue
                rows,pkt=audit_direct(where,task,codec,port)
                totals[task]=rollup(rows,task)
                tables["intents"].append(dict(**meta,panel=task,**totals[task],seconds=pkt["seconds"],
                       receipt=pkt["sha256"]))
                tables["histories_"+str(seed)].extend(dict(**meta,panel=task,**r) for r in rows)
            if len(totals)==len(SETS):
                arms[view]=totals
        for a,b in (("plain","original"),("rival","original"),("rival","plain")):
            if a in arms and b in arms:
                tables["changed"].append(dict(seed=seed,arm=arm,now=a,base=b,**decision(arms[a],arms[b])))


def verified(seed,panels,tables):
    found={}
    for course in SOURCES:
        src=Path("v2hingematch"+str(seed))/(course+".json")
        if not (report.DATA/src).is_file():
            continue
        doc=report.read(src)
        cfg=doc["plan"]
        expected={"_".join((v,a,k)):panels[v,a,k]["receipt"] for v in ALL for a in ARMS for k in STORIES}
        assert cfg["receipts"]==expected and cfg["seed"]==seed
        assert cfg["test"]==lock() and cfg["reserve"]==mark() and cfg["views"]==list(ALL)
        assert cfg["code"]==code()
        assert cfg["source"]==report.read(Path("v2"+course+"data"+str(seed))/"settings.json")["sha256"]
        assert set(doc["rows"])=={p+"_"+str(j) for p in expected for j in range(12)}
        found[course]=doc["rows"]
        tables["scans"].append(dict(seed=seed,course=course,turns=doc["turns"],words=doc["total"],
                  seconds=doc["seconds"],source=cfg["source"],receipt=digest(report.DATA/src),**code()))
    return found


def examine(r,seq,key,course):
    n=r["nwords"]
    # SPINDLE's scorer keys the just-trained row as spindle. Relabel after the check.
    both=statistics(n,{"spindle":seq[course][key],"refrain":seq["refrain"][key]})
    z=classify(dict(r,mode=r["mode"].removeprefix("x")),both)
    z={k.replace("spindle_","immediate_"):v for k,v in z.items()}
    all_sources=[recover(seq[u][key],n) for u in SOURCES]
    all_hits=matches(list(map(max,*all_sources)))
    z["strict"]=r["through"]*int(n>0 and all_hits["longest"]<32 and all_hits["match8"]*100<=15*n)
    other=matches(all_sources[0 if course=="spindle" else 2])
    return dict(index=r["index"],nwords=n,through=r["through"],**z,third8=other["match8"],
                third_longest=other["longest"],all8=all_hits["match8"],all_longest=all_hits["longest"])


def completed(panel,rows,seq,prefix,course):
    hits=[examine(r,seq,prefix+str(r["index"]),course) for r in rows]
    panel["empty"]=sum(r["nwords"]==0 for r in rows)
    panel["at1200"]=sum(r["nwords"]>=1200 for r in rows)
    panel["end1200"]=sum(r["nwords"]>=1200 and r["stopped_reply"] for r in rows)
    for flag in ("screen","strict"):
        panel[flag]=sum(r[flag] for r in hits)
        panel[flag+"_pairs"]=paired(hits,flag)
    for tag,k in (("union","union8"),("immediate","immediate_match8"),("all","all8")):
        panel[tag+"8"]=sum(r[k] for r in hits)
        panel[tag+"_pct"]=100*panel[tag+"8"]/panel["nwords"] if panel["nwords"] else ""
    return hits


def comparison(seed,arm,view,after,reference,old):
    claim=verdict(arm[4:]+str(seed),arm[:4],after,reference,old)
    c,b=after["long"],reference["long"]
    x=after["xlong"]
    change=c["strict"]-b["strict"]
    reused=b["immediate_pct"]-c["immediate_pct"] if c["nwords"] and b["nwords"] else ""
    novel=x["strict"]>=9 and x["strict_pairs"]>=4 and after["xshort"]["strict"]>=9 and after["xshort"]["strict_pairs"]>=4
    central=claim["numeric_only"] and c["strict"]>=9 and c["strict_pairs"]>=4
    return dict(arm=arm,view=view,**claim,through=c["through"],strict=c["strict"],
               strict_pairs=c["strict_pairs"],strict_delta=change,
               strict_gain_kept=change>=2 and old["retained"],
               earlier_visits=b["screen"],earlier_strict=b["strict"],on_new=x["strict"],
               before_new=reference["xlong"]["strict"],new_short=after["xshort"]["through"],
               at1200=c["at1200"],end1200=c["end1200"],length_delta=c["at1200"]-b["at1200"],
               item=c["get_item"],item_delta=c["get_item"]-b["get_item"],new_item=x["get_item"],
               removed_pct=reused,overlap_gain=reused!="" and reused>=30,
               required=central,transfer=novel,both=central and novel)


def narrow(a,b):
    assert a["view"]=="rival" and b["view"]=="plain" and a["seed"]==b["seed"] and a["arm"]==b["arm"]
    gain=a["strict"]-b["strict"]
    return dict(arm=a["arm"],seed=a["seed"],rival=a["strict"],plain=b["strict"],
                benefit=gain>=2 and a["retained"],delta=gain,fresh=a["on_new"]-b["on_new"],
                item=a["item"]-b["item"],fresh_item=a["new_item"]-b["new_item"],
                required=a["both"] and gain>=2 and a["strict_gain_kept"])


def emit():
    if not any(report.DATA.glob("v2hingedata*/settings.json")):
        return
    from tokenizers import Tokenizer
    vocab=report.DATA/"v2books/edition1/alphabet.json"
    codec=Tokenizer.from_file(str(vocab))
    port=SheetAlphabet(vocab)
    tables=defaultdict(list)
    for seed in (1,2,3):
        if not (report.DATA/("v2hingedata"+str(seed))/"settings.json").is_file():
            continue
        receipt(seed,tables)
        direct_scores(tables,seed,codec,port)
        panels={}
        drafts={}
        prior={}
        for view in ("original",*VIEWS):
            for arm in ARMS:
                tag=arm[4:]+str(seed)
                suffix=arm+str(seed)
                source=Path(("v2spindleafter" if view=="original" else "v2hinge"+view)+suffix)
                if view!="original":
                    fit=training(arm,seed,view,tables)
                    if fit is None:
                        continue
                if not (report.DATA/source/"settings.json").exists():
                    continue
                cfg=report.read(source/"settings.json")
                meta=dict(view=view,arm=arm,seed=seed)
                if view!="original":
                    assert plan(arm,seed,view,cfg["origin"])==cfg
                    assert cfg["origin"]["sha256"]==fit["final"] and cfg["origin"]["fit"]==fit["settings"]
                    assert cfg["origin"]["origin"]==fit["origin"]
                    assert cfg["origin"]["alphabet"]==digest(vocab)
                    pre=report.read(Path("v2spindleafter"+suffix)/"settings.json")
                    for k in ("model","version","seed","choices","raw","temp","limit","cap","salt"):
                        assert cfg[k]==pre[k]
                    tables["settings"].append(dict(**meta,raw=cfg["raw"],weights=fit["final"],
                              test=lock(),proof=digest(report.DATA/source/"settings.json"),**cfg["program"]))
                    if (report.DATA/source/"earlier.json").is_file():
                        hist=older(source,tag,arm[:4],fit["final"],codec)
                        prior[view,arm]=hist
                        tables["previous"].append(dict(**meta,**hist))
                main=source
                additional=Path(("v2orchard" if view=="original" else "v2hinge")+view+suffix)
                if view=="original" and (report.DATA/additional/"settings.json").is_file():
                    extra_cfg=report.read(additional/"settings.json")
                    assert reference_plan(arm,seed,view,cfg["origin"])==extra_cfg
                    tables["reference"].append(dict(**meta,raw=cfg["raw"],weights=cfg["origin"]["sha256"],
                              test=lock(),proof=digest(report.DATA/additional/"settings.json"),**extra_cfg["program"]))
                for task in EXAMS:
                    source=additional if task in EXTRA else main
                    if not (report.DATA/source/(task+".json")).exists():
                        continue
                    rows,metrics=recount(source,task,codec,port)
                    panels[view,arm,task]=metrics
                    if task in STORIES:
                        drafts[view,arm,task]=rows
                        for flag in ("needed","ok","through"):
                            metrics[flag+"_pairs"]=paired(rows,flag)
                        tables["drafts_"+str(seed)].extend(dict(**meta,**r) for r in rows)
                    else:
                        tables["panels"].append(dict(**meta,**metrics))
                        if view!="original":
                            tables["detail_"+view+str(seed)].extend(dict(**meta,**r) for r in rows)
        matches=verified(seed,panels,tables)
        for (v,a,k),rows in drafts.items():
            observation=panels[v,a,k]
            meta=dict(view=v,arm=a,seed=seed)
            seq=matches
            if len(seq)==len(SOURCES):
                prefix=v+"_"+a+"_"+k+"_"
                hits=completed(observation,rows,seq,prefix,"spindle" if v=="original" else "hinge")
                tables["reuse_"+str(seed)].extend(dict(**meta,mode=k,**x) for x in hits)
                tables["stories"].append(dict(**meta,**observation))
            else:
                tables["pending"].append(dict(**meta,**observation))
        for a in ARMS:
            done={}
            for v in VIEWS:
                if (v,a) not in prior:
                    continue
                if not all((t,a,k) in panels for t in (v,"original") for k in EXAMS):
                    continue
                x,y=({k:panels[t,a,k] for k in EXAMS} for t in (v,"original"))
                if any("screen" not in group[k] for group in (x,y) for k in STORIES):
                    continue
                done[v]=comparison(seed,a,v,x,y,prior[v,a])
                tables["decisions"].append(done[v])
            if len(done)==2:
                tables["contrasts"].append(narrow(done["rival"],done["plain"]))
    print("HINGE",len(tables["fits"]),"fit stages",len(tables["decisions"]),"decisions")
    for key,data in tables.items():
        if data:
            report.output("hinge_"+key+".csv",data)


if __name__=="__main__":
    emit()
