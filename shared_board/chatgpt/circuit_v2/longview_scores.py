"""LONGVIEW. Recount unrevised output from the private evidence. Never emit text."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ribbon_port import SheetAlphabet
from longview_receipts import audit,fixture,fit,proof,older,have,ALPHABET
from longview_run import (ALL,ARMS,VIEWS,SETS,TYPES,TASKS,MODES,assessment,
                          check_intervention,DECIDE,plan,REPLIES)
from longview_match import SOURCES,STORIES,conditions,plan as scan_plan,source
from hinge_scores import audit_direct,rollup,decision,paired,comparison,LIMIT,CAP,recount
from spindle_match import statistics,recover,matches
from freshink_scores import classify

EXAMS=(*TYPES,*TASKS,*STORIES)


def verify_names(sub,k,codec,port):
    path=sub/(k+".json")
    pkt=report.read(path)
    assert pkt["config"]==proof(sub/"settings.json") and pkt["mode"]==k
    raw=(report.DATA/sub/(k+".private")).read_bytes()
    assert sha256(raw).hexdigest()==pkt["sha256"]
    answers=json.loads(raw)
    assert len(answers)==12
    for sample in answers:
        assert set(sample)=={"draft",*REPLIES}
        for key,r in sample.items():
            cap=LIMIT if key=="draft" else CAP
            ids=r["ids"]
            assert len(ids)<=cap and all(8<=j<len(port.mask) and port.mask[j] for j in ids)
            assert r["reason"]==("limit" if len(ids)==cap else "end")
            assert 0<=r["blocked"]<=min(cap,len(ids)+1)
            assert r["text"]==codec.decode([j-8 for j in ids])
    rows=assessment(k,answers)
    assert rows==pkt["rows"]
    c=pkt["control"]
    if k!="untouched":
        normal=json.loads((report.DATA/sub/"untouched.private").read_bytes())
        check_intervention(normal,answers,k)
        steps=sum(r["reached_swap"] for r in rows)
        if c:
            assert c["step"]==DECIDE and c["live"]==steps and c["different"]<=steps
            if k=="sham":
                assert not c["different"] and c["before"]==c["after"]
            else:
                assert c["before"]==report.read(sub/"sham.json")["control"]["before"]
        else:
            assert steps==0 and answers==normal
    else:
        assert not c
    flag=("nwords","early","late","job","use","ok","needed","switch","all_answers","through","blocked",
          "pieces","stopped_reply","reached_swap","mark","first100","after900","mentions","other","other_late",
          "donor_only","kept_only","object_late","overuse","varied",*("get_"+k for k in REPLIES))
    metrics=dict(mode=k,n=len(rows),seconds=pkt["seconds"],receipt=pkt["sha256"],
                 **{k:sum(r[k] for r in rows) for k in flag})
    metrics.update(mark_pairs=paired(rows,"mark"),early_pairs=paired(rows,"first100"),
                   late_pairs=paired(rows,"after900"),long_enough=sum(r["nwords"]>=1200 for r in rows))
    metrics.update(practical=int(metrics["mark"]>=9 and metrics["mark_pairs"]>=4))
    return rows,metrics,c


def verified(i,panels,t):
    found={}
    for course in SOURCES:
        src=Path("v2longviewmatch"+str(i))/(course+".json")
        if not have(src):
            continue
        doc=report.read(src)
        expected={f"{v}_{a}_{k}":panels[v,a,k]["receipt"]
                  for v in ALL for a in ARMS for k in conditions(v)}
        assert len(expected)==63
        key=report.read(Path("v2"+course+"data"+str(i))/"settings.json")["sha256"]
        assert doc["plan"]==scan_plan(i,expected,key)
        assert set(doc["rows"])=={p+"_"+str(j) for p in expected for j in range(12)}
        found[course]=doc["rows"]
        t["scans"].append(dict(seed=i,course=course,turns=doc["turns"],words=doc["total"],
                 seconds=doc["seconds"],source=key,receipt=proof(src),**doc["plan"]["code"]))
    return found


def overlap(r,seq,key,course,mode):
    n=r["nwords"]
    both=statistics(n,{"spindle":seq[course][key],"refrain":seq["refrain"][key]})
    z=classify(dict(r,mode=mode.removeprefix("x")),both)
    z={k.replace("spindle_","immediate_"):v for k,v in z.items()}
    source={u:recover(seq[u][key],n) for u in SOURCES}
    together=matches(list(map(max,*source.values())))
    within=int(n>0 and together["longest"]<32 and together["match8"]*100<=15*n)
    z["strict"]=r["through"]*within
    z.update(all8=together["match8"],all_longest=together["longest"],limit=within,
             clean_name=r.get("mark",0)*within)
    for u in ("hinge","orchard"):
        stat=matches(source[u])
        z[u+"_8"]=stat["match8"]
        z[u+"_max"]=stat["longest"]
    return dict(index=r["index"],nwords=n,through=r["through"],**z)


def complete(seq,rows,obs,tag):
    v,a,k=tag
    hits=[overlap(r,seq,f"{v}_{a}_{k}_"+str(r["index"]),
               "orchard" if v=="original" else "hinge",k) for r in rows]
    obs["empty"]=sum(r["nwords"]==0 for r in rows)
    obs["at1200"]=sum(r["nwords"]>=1200 for r in rows)
    obs["end1200"]=sum(r["nwords"]>=1200 and r["stopped_reply"] for r in rows)
    for flag in ("screen","strict","clean_name"):
        obs[flag]=sum(r[flag] for r in hits)
        obs[flag+"_pairs"]=paired(hits,flag)
    for label,k in (("union","union8"),("immediate","immediate_match8"),("all","all8")):
        obs[label+"8"]=sum(r[k] for r in hits)
        obs[label+"_pct"]=100*obs[label+"8"]/obs["nwords"] if obs["nwords"] else ""
    return hits


def side_effects(ordinary,sham,erase,swap):
    assert ordinary["receipt"]==sham["receipt"]
    switched=swap["donor_only"]-ordinary["donor_only"]
    erased=ordinary["after900"]-erase["after900"]
    return dict(ready=ordinary["reached_swap"],shifted=switched,removed=erased,
                transfer=int(switched>=4 and erased>=3))


def advantage(s,f):
    a,b=s["untouched"],f["untouched"]
    names=a["mark"]-b["mark"]
    pairs=a["mark_pairs"]-b["mark_pairs"]
    overuse=a["overuse"]-b["overuse"]
    old=s["long"]["through"]-f["long"]["through"]
    extra=s["xlong"]["through"]-f["xlong"]["through"]
    return dict(gain=names,pairs=pairs,excess=overuse,long=old,xlong=extra,
        benefit=int(names>=2 and pairs>=1 and overuse<=0 and min(old,extra)>=-1))


def collect(arm,i,view,info,codec,port,t,panels,drafts,prior,direct):
    folder=source(view,arm,i,"untouched")
    meta=dict(view=view,arm=arm,seed=i)
    original=view=="original"
    parent=Path("v2orchardplain"+arm+str(i))
    ready=have(folder/"settings.json")
    if ready:
        cfg=report.read(folder/"settings.json")
        assert cfg==plan(arm,i,view,cfg["origin"])
        if original:
            assert cfg["origin"]==info["origin"]
        else:
            r=cfg["origin"]
            assert r["sha256"]==info["final"] and r["fit"]==info["settings"]
            assert r["origin"]==info["origin"] and r["checkpoint"]==info["checkpoint"]
            if have(folder/"earlier.json"):
                prev=older(folder,arm[4:]+str(i),arm[:4],r["sha256"],codec)
                prior[view,arm]=prev
                t["previous"].append(dict(**meta,**prev))
        ref=report.read(parent/"settings.json")
        assert cfg["origin"]["alphabet"]==ALPHABET
        for k in ("model","version","seed","choices","raw","temp","limit","cap","salt","supplement"):
            assert cfg[k]==ref[k]
        t["actors"].append(dict(**meta,raw=cfg["raw"],weights=cfg["origin"]["sha256"],test=cfg["challenge"],
                proof=proof(folder/"settings.json"),**cfg["program"]))
        counts={}
        for task in SETS:
            if not have(folder/(task+".json")):
                continue
            rows,pkt=audit_direct(folder,task,codec,port)
            counts[task]=rollup(rows,task)
            t["intents"].append(dict(**meta,panel=task,**counts[task],seconds=pkt["seconds"],
                       receipt=pkt["sha256"]))
            t["histories"].extend(dict(**meta,panel=task,**r) for r in rows)
        if len(counts)==len(SETS):
            direct[view,arm]=counts
        for k in MODES[:1] if original else MODES:
            if not have(folder/(k+".json")):
                continue
            rows,obs,c=verify_names(folder,k,codec,port)
            drafts[view,arm,k]=rows
            panels[view,arm,k]=obs
            t["names"].append(dict(**meta,**obs,**c))
            t["named"].extend(dict(**meta,mode=k,**r) for r in rows)
    for k in EXAMS:
        src=parent if original else folder
        if not have(src/(k+".json")):
            continue
        assert ready or original
        rows,metrics=recount(src,k,codec,port)
        panels[view,arm,k]=metrics
        if k in STORIES:
            drafts[view,arm,k]=rows
            for field in ("needed","ok","through"):
                metrics[field+"_pairs"]=paired(rows,field)
            t["drafts"].extend(dict(**meta,**r) for r in rows)
        else:
            t["panels"].append(dict(**meta,**metrics))
            if not original:
                t["individual"].extend(dict(**meta,**r) for r in rows)


def decide(i,arm,panels,prior,direct,t):
    meta=dict(seed=i,arm=arm)
    by_view={v:{k:r for (w,b,k),r in panels.items() if v==w and b==arm} for v in ALL}
    f=by_view["fade"]
    s=by_view["steady"]
    benefit=None
    if all(k in group for group in (f,s) for k in ("untouched","long","xlong")):
        benefit=advantage(s,f)
        t["benefits"].append(dict(**meta,**benefit))
    for a,b in (("steady","original"),("fade","original"),("steady","fade")):
        if (a,arm) in direct and (b,arm) in direct:
            q=decision(direct[a,arm],direct[b,arm])
            t["changed"].append(dict(**meta,now=a,reference=b,**q))
    for v in VIEWS:
        p=by_view[v]
        if not all(k in p for k in MODES):
            continue
        effects=side_effects(*(p[k] for k in MODES))
        t["transfer"].append(dict(**meta,view=v,**effects))
        ref=by_view["original"]
        if (v,arm) not in prior or (v,arm) not in direct:
            continue
        if not all(k in group for group in (p,ref) for k in EXAMS):
            continue
        if not all("strict" in group[k] for group in (p,ref) for k in (*STORIES,"untouched")):
            continue
        grade=comparison(i,arm,v,p,ref,prior[v,arm])
        n=p["untouched"]
        names=n["practical"] and n["clean_name"]>=9 and n["clean_name_pairs"]>=4
        replies=n["strict"]>=9 and n["strict_pairs"]>=4
        edits=int(all(y["passed"] for y in direct[v,arm].values()))
        t["decisions"].append(dict(**grade,story_names=int(names),name_and_visit=int(replies),
               conversation=edits,integrated=int(grade["both"] and names and replies and edits)))


def seed(i,t,codec,port):
    record,stamp=audit(i,t)
    panels,drafts,prior,direct={},{},{},{}
    for a in ARMS:
        ref,checks=fixture(a,i,record,stamp,t)
        collect(a,i,"original",ref,codec,port,t,panels,drafts,prior,direct)
        for v,r in zip(VIEWS,checks,strict=True):
            entry=fit(a,i,v,ref,r,stamp,record,t)
            if entry:
                collect(a,i,v,entry,codec,port,t,panels,drafts,prior,direct)
    seq=verified(i,panels,t)
    for tag,rows in drafts.items():
        v,a,k=tag
        obs=panels[tag]
        meta=dict(view=v,arm=a,seed=i)
        if len(seq)==len(SOURCES):
            hits=complete(seq,rows,obs,tag)
            t["reuse"].extend(dict(**meta,mode=k,**z) for z in hits)
            t["stories"].append(dict(**meta,**obs))
        else:
            t["pending"].append(dict(**meta,**obs))
    for a in ARMS:
        decide(i,a,panels,prior,direct,t)


def emit():
    from tokenizers import Tokenizer
    vocab=report.DATA/"v2books/edition1/alphabet.json"
    if not any(report.DATA.glob("v2longviewcontrol*/*.json")):
        return
    assert proof("v2books/edition1/alphabet.json")==ALPHABET
    codec=Tokenizer.from_file(str(vocab))
    port=SheetAlphabet(vocab)
    tables=defaultdict(list)
    for i in (1,2,3):
        if all(have(Path("v2longviewcontrol"+str(i))/(arm+".json")) for arm in ARMS):
            seed(i,tables,codec,port)
    print("LONGVIEW",*(len(tables[k]) for k in ("fixtures","fits","names","intents","stories","decisions")))
    chunks={"named":720,"reuse":1700,"drafts":720,"histories":1500,"individual":2300,"progress":1200}
    for k,rows in tables.items():
        if not rows:
            continue
        if k in chunks:
            width=chunks[k]
            for j in range(0,len(rows),width):
                report.output(f"longview_{k}_{1+j//width:02}.csv",rows[j:j+width])
        else:
            report.output("longview_"+k+".csv",rows)


if __name__=="__main__":
    emit()
