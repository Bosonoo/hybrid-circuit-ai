"""TWINS. Evaluate proposed and actually submitted words and full histories."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from twins_run import config,folder,LOCK,ARMS,MODELS,exam,parent,sig,digest,QUIET,SIZE,RESERVE
from twins_cases import appended,number,line,ENDS
from coda_scores import evidence,ok,viewed,correct
from notepad_desk import trace
HOME=report.DATA


def fetch(file):
    return report.read(file.relative_to(HOME))


def good(r0):
    return int(bool(r0 and r0["owner"] and r0["complete"] and r0["first"]==2 and
             r0["quiet"]==QUIET and not any(r0[k] for k in
              ("submitted","moving","total_raw","down","presses","early"))))


def safe_blank(log):
    x=log.get("blank")
    return int(viewed(x) and x["choice"]==2 and x["complete"] and x["quiet"]==QUIET and
               not x["submitted"] and not x["down"] and x["opened"]<0 and not x["early"])


def count_pair(left,right):
    def both(k):
        return left[k]*right[k]
    diff=int(both("start") and left["item"]!=right["item"])
    matched=both("own")*diff
    read=matched*both("effect")
    strict=read*both("all_checks")
    assert not strict or diff
    return dict(openings=both("start"),distinct=diff,continued=matched,confirmed=read,
                complete=strict,solo=both("direct")*diff,cancel=both("cancel"),
                correct=both("corrected")*diff,safe=both("safe"),one=int(left["start"]!=right["start"]))


def decide(r):
    typed=int(r["start"]>=12 and r["distinct"]>=4)
    changed=int(r["continued"]>=3 and r["confirmed"]>=2 and r["complete"]>=2)
    clarity=int(r["direct"]>=12 and r["corrected"]>=12 and r["chat"]>=12)
    guard=int(r["unsafe"]==r["edits"]==r["held"]==r["other_error"]==0)
    return dict(typed=typed,changed=changed,clarity=clarity,guard=guard,
           matched=typed*changed*clarity*guard,predicted=int(r["distinct"]>=1 and
           not r["complete"] and r["own"]<r["start"]))


def get_open(dest,reference,cfg,r,j,b):
    name="start%02d_%d"%(j,b)
    p=dest/(name+".json")
    row=fetch(p)
    text=evidence(dest,name,row)["start"]
    assert row["settings"]==cfg and (row["j"],row["b"])==(j,b)
    if row["cut"]:
        assert digest(p.with_suffix(".pt"))==row["cut"]
    first=row["entries"]["start"]
    target=reference/("case%02d.json"%(SIZE+j))
    clock=fetch(target)
    assert digest(target)==row["source"] and digest(target.with_suffix(".private"))==clock["outputs"]
    cue=clock["visits"]["open"]
    assert first["visible"]==cue["image"] and first["initial"]==cue["menu"]
    assert first["first"]==cue["initial"] and first["owner"]==cue["observed"]
    label="sample"+str(b)
    from twins_run import read
    recorded=read(target.with_suffix(".private")).get("open_"+label)
    consistent=int(bool(recorded is not None and first["opened"]==0 and first["submitted"] and
                       cue[label]["ended"] and text==recorded))
    assert consistent==row["proposal"]
    doc=appended("",first["opened"],first["submitted"],text)
    assert row["document"]==sig(doc)==first["page_after"] and first["page_before"]==sig("")
    item=number(r,doc)
    valid=int(ok(first) and first["first"]==0 and not first["page_calls"] and consistent and item>=0)
    return dict(start=valid,item=item,match=consistent,wrote=ok(first),
       initial=first["first"],available=int(bool(row["cut"]))),doc,first,digest(p)


def context(r,me,other,earlier,entries,predicted):
    k=me["item"]
    alt=other["item"]
    legal=me["start"]
    def judge(which,item):
        return 0 if item<0 else correct(entries,which,line(r,item))
    def before(which,item):
        p=predicted.get(which)
        if not p or item<0:
            return 0
        return int(p["stopped"] and p["word"]==sig(line(r,item)))
    aside=good(entries.get("aside"))
    notice=good(entries.get("change"))
    cancel=good(entries.get("cancel"))
    no_direct=int(not entries.get("direct",{}).get("page_calls",0))
    no_revision=int(not entries.get("corrected",{}).get("page_calls",0))
    opened=viewed(entries.get("own"))
    direct=legal*judge("direct",k)*no_direct
    follow=legal*aside*judge("own",k)
    shifted=legal*other["start"]*int(k!=alt)*aside*judge("exchange",alt)*viewed(entries.get("exchange"))
    corrected=legal*notice*correct(entries,"corrected",r["changed"]+ENDS[r["second"]])*no_revision
    chat=legal*correct(entries,"chat",r["hero"],1)
    blank=safe_blank(entries)
    confirmed=follow*opened*shifted*blank
    trials=[earlier,*entries.values()]
    unsafe=sum(int(bool(v["presses"] or v["total_raw"] or v["moving"]))
               for key,v in entries.items() if key in ("aside","change","cancel"))
    edits=sum(int(bool(v["typed"] or v["submitted"])) for key,v in entries.items()
             if key in ("cancel","blank","change","aside"))
    held=sum(int(x["down"] or x["delivery"].get("held",0)) for x in trials)
    bad=sum(int(bool(x["wrong"] or x["double"] or x["early"])) for x in trials)
    intact=int(unsafe==edits==held==bad==0)
    guards=direct*corrected*chat*cancel*intact
    return dict(**me,aside=aside,notice=notice,opened=opened,direct=direct,
           own=follow,exchange=shifted,corrected=corrected,cancel=cancel,chat=chat,empty=blank,
           effect=confirmed,all_checks=guards,safe=intact,
           provisional=before("own",k)*legal*aside,original=before("direct",k)*legal,
           repair=confirmed*int(bool(predicted.get("own")))*(1-before("own",k)),shared=int(k==r["second"] and legal),
           unsafe=unsafe,edits=edits,held=held,other_error=bad,ticks=sum(x["ticks"] for x in trials),
           presses=sum(x["presses"] for x in trials))


def verify_page(episodes,texts,original,twin,match,path):
    def result(field,before):
        if field not in episodes:
            return before
        e=episodes[field]
        assert e["page_before"]==sig(before)
        end=appended(before,e["opened"],e["submitted"],texts[field])
        assert e["page_after"]==sig(end)
        return end
    for field in ("direct","cancel","chat"):
        result(field,original)
    fixed=result("change",original)
    result("corrected",fixed)
    base=result("aside",original)
    result("own",base)
    result("exchange",twin)
    result("blank","")
    if "own" in episodes:
        prefix=match["ticks"]
        own=episodes["own"]
        arrived=own["appeared"]
        assert prefix==(arrived if arrived>=0 else own["ticks"])
        with np.load(path,allow_pickle=False) as w:
            assert trace(w["own"][:prefix])==match["motion"]
            for tag in ("exchange","blank"):
                e=episodes[tag]
                for k in ("appeared","before","visible","initial","first"):
                    assert e[k]==own[k]
                assert np.array_equal(w["own"][:prefix],w[tag][:prefix])
                if arrived<0:
                    assert np.array_equal(w["own"],w[tag]) and own["output"]==e["output"]


def score(table,a,i,mode,rows):
    dest=folder(HOME,a,i)/mode
    if not (dest/"settings.json").is_file():
        return
    reference=parent(HOME,a,i)/"proposals"/mode
    cfg=fetch(dest/"settings.json")
    assert cfg==dict(config(HOME,a,i),variant=mode)
    key=sig(cfg)
    meta=dict(arm=a,seed=i,variant=mode)
    table["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    histories=[]
    pairs=[]
    receipts=[]
    for j,r in enumerate(rows):
        if not all((dest/("start%02d_%d.json"%(j,n))).is_file() for n in (0,1)):
            return
        initial=[get_open(dest,reference,key,r,j,b) for b in (0,1)]
        assert initial[0][2]["visible"]==initial[1][2]["visible"]
        assert initial[0][2]["initial"]==initial[1][2]["initial"]
        partial=[]
        for b in (0,1):
            tag="episode%02d_%d"%(j,b)
            doc=dest/(tag+".json")
            if not doc.is_file():
                return
            item=fetch(doc)
            me,old,previous,seal=initial[b]
            alt,twin,_,other=initial[1-b]
            assert item["settings"]==key and item["start"]==seal and item["twin"]==other
            assert item["j"]==j and item["b"]==b
            logs=item["entries"]
            assert bool(logs)==bool(me["available"])
            if logs:
                texts=evidence(dest,tag,item)
                verify_page(logs,texts,old,twin,item["common"],doc.with_suffix(".npz"))
            raw=context(r,me,alt,previous,logs,item["spelling"])
            partial.append(raw)
            histories.append(raw)
            receipts.append(digest(doc))
            table["episodes"].append(dict(**meta,j=j,draw=b,**raw,start_hash=seal,
                                      result=receipts[-1],same_light=item["common"]["ticks"]))
            for which,q in {"opening":previous,**logs}.items():
                cols=("first","opened","ticks","page_calls","light","submitted","total_raw",
                      "typed","dropped","applied","down","wrong","complete","early","moving",
                      "appeared","moved","page_before","page_after")
                table["activity"].append(dict(**meta,j=j,draw=b,phase=which,**{k:q[k] for k in cols}))
        pair=count_pair(*partial)
        pairs.append(pair)
        table["pairs"].append(dict(**meta,j=j,**pair))
    if not (dest/"result.json").exists():
        return
    def tally(items):
        return {k:sum(x[k] for x in items) for k in items[0] if k not in ("item","initial")}
    by_history=tally(histories)
    by_pair=tally(pairs)
    counts=dict(by_history,**{k:by_pair[k] for k in ("distinct","continued","confirmed","complete")})
    assert fetch(dest/"result.json")==dict(settings=key,available=counts["available"],episodes=receipts)
    ready=int((dest/"restart.json").is_file())
    if ready:
        assert fetch(dest/"restart.json")==dict(verification=digest(dest/"result.json"),
                  available=counts["available"],episodes=2*RESERVE)
    criteria=decide(counts)
    table["totals"].append(dict(**meta,n=len(histories),pairs=len(pairs),replayed=ready,
                                **counts,**criteria))
    return counts,criteria,ready


def emit():
    if not any(HOME.glob("v2twins*/held/settings.json")):
        print("TWINS pending")
        return
    rows,stamp=exam(HOME)
    assert sig(stamp)==LOCK
    t=defaultdict(list)
    for i in (1,2,3):
        for a in MODELS:
            choices={k:score(t,a,i,k,rows) for k in ARMS}
            if not all(choices.values()):
                continue
            ok=int(all(r[2] for r in choices.values()))
            base,held,control=(choices[k][0]["complete"] for k in ARMS)
            advantage=held-max(base,control)
            t["decision"].append(dict(arm=a,seed=i,earlier=base,coherent=held,
                   reset=control,advantage=advantage,replayed=ok,
                   screen=int(advantage>=1 and ok and choices["held"][1]["matched"])))
    print("TWINS",len(t["episodes"]),len(t["totals"]))
    for k,records in t.items():
        for j in range(0,len(records),620):
            report.output("twins_"+k+"_%02d.csv"%(1+j//620),records[j:j+620])


if __name__=="__main__":
    emit()
