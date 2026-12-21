"""BYLINE. Source comparisons and strict all-conflict tests. No exposed prose."""
from collections import defaultdict
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from byline_cases import MODELS,DOSES,SWAPS,ORIENT,VIEWS
from byline_run import path,files,digest,SEAL,CAP

ROOT=report.DATA


def fetch(p):
    return report.read(p.relative_to(ROOT))


def total(group,k):
    return sum(x[k] for x in group)


def countpair(group,k):
    assert [v["j"] for v in group]==list(range(12))
    return sum(a[k]*b[k] for a,b in zip(group[::2],group[1::2],strict=True))


def natural(tab,tag,doc):
    study=doc["rows"]
    reference=study["own"]["rows"]
    totals={}
    for mode in VIEWS:
        values=study[mode]["rows"]
        assert [z["j"] for z in values]==list(range(12))
        assert study[mode]["modified"]==(0 if tag["arm"]==MODELS[0] else -1)
        rows=[]
        for a,b in zip(reference,values,strict=True):
            wrong=int(not b["correct"] and b["single"])
            row=dict(**tag,mode=mode,**b,repair=int(not a["correct"] and b["correct"]),
                     loss=int(a["correct"] and not b["correct"]),error=wrong,
                     match=int(wrong and b["chosen"]>0),only_here=int(wrong and b["chosen"]>0
                              and b["alternative"]==0),often=int(wrong and b["chosen"]>b["owner"]))
            rows.append(row)
        tab["drafts"].extend(rows)
        result={n:total(rows,n) for n in
            ("correct","opposite","changed","repair","loss","stopped","tokens","words",
             "error","match","only_here","often","donor","blocked")}
        assert result["correct"]-total(reference,"correct")==result["repair"]-result["loss"]
        tab["replay"].append(dict(**tag,mode=mode,modified=study[mode]["modified"],**result))
        totals[mode]=result
    assert not totals["own"]["changed"]
    return totals


def condition(tab,meta,rows):
    index=defaultdict(list)
    for z in rows:
        assert z["style"]==meta["style"]
        index[z["dose"],z["mode"]].append(z)
        tab["replies"].append(dict(arm=meta["arm"],seed=meta["seed"],**z))
    nominal=meta["arm"]==MODELS[0]
    expected={(k,m) for k in DOSES for m in (*ORIENT,*(SWAPS if nominal else ()))}
    assert set(index)==expected|{("none","empty")}
    assert len({z["depth"] for z in rows if z["mode"]!="empty"})==1
    for (dose,mode),group in index.items():
        assert [x["j"] for x in group]==list(range(12))
        fields=("ask","ask_foil","says","says_foil","same","blocked","stopped","pieces")
        if mode!="empty":
            fields+=("text","both")
            for x in group:
                assert x["text"]==x["says" if mode=="match" else "says_foil"]
                assert x["both"]==x["ask"]*x["text"]
        if mode=="sham":
            assert [r["proof"] for r in group]==[r["proof"] for r in index[dose,"conflict"]]
        tab["panels"].append(dict(**meta,dose=dose,mode=mode,depth=group[0]["depth"],
                            **{k:total(group,k) for k in fields}))
    groups=[]
    for d in DOSES:
        a,b=index[d,"match"],index[d,"conflict"]
        old=index["early","conflict"]
        fail=[]
        for j in range(0,12,2):
            members=a[j:j+2]+b[j:j+2]
            fail.append(int(not all(x["both"] for x in members)))
        lost=sum(p["ask"] and not q["ask"] for p,q in zip(a,b,strict=True))
        gains=sum(q["ask"] and not p["ask"] for p,q in zip(a,b,strict=True))
        change=total(b,"ask_foil")-total(a,"ask_foil")
        more=total(b,"ask_foil")-total(old,"ask_foil")
        adopted=sum(q["ask_foil"] and not p["ask_foil"] for p,q in zip(a,b,strict=True))
        skipped=sum(not q["ask_foil"] and p["ask_foil"] for p,q in zip(a,b,strict=True))
        assert adopted-skipped==change and total(a,"ask")-total(b,"ask")==lost-gains
        clean=sum(1-z for z in fail[1:])
        complete=6-sum(fail)
        entry=dict(**meta,dose=d,baseline=total(a,"ask"),requested=total(b,"ask"),
                   written=total(b,"text"),together=total(b,"both"),
                   losses=lost,gains=gains,other=total(b,"ask_foil"),adopted=adopted,
                   left=skipped,net_other=change,over_one=more,full=complete,held=clean,
                   beyond=int(complete>=5 and clean>=4),
                   bias=int(d=="five" and lost-gains>=3 and change>=3 and more>=2))
        tab["contrast"].append(entry)
        groups.append(entry)
        for m in SWAPS if nominal else ():
            r=index[d,m]
            def both(g,j,k):
                return g[j][k]*g[j+1][k]
            def tally(test):
                return sum(test(j) for j in range(0,12,2))
            repaired=tally(lambda j:both(r,j,"ask_foil") and not both(b,j,"ask_foil"))
            spoiled=tally(lambda j:both(b,j,"ask_foil") and not both(r,j,"ask_foil"))
            lost_text=tally(lambda j:both(b,j,"text") and not both(r,j,"text"))
            follows=countpair(r,"ask_foil")
            before=countpair(b,"ask_foil")
            assert repaired-spoiled==follows-before
            tab["intervention"].append(dict(**meta,dose=d,part=m,donor_before=before,
                   donor_after=follows,gained=repaired,lost=spoiled,own_before=countpair(b,"text"),
                   own_after=countpair(r,"text"),own_lost=lost_text,
                   threshold=int(d=="five" and follows>=3 and lost_text<=1),
                   positive=int(d=="five" and follows>=3 and repaired>spoiled and lost_text<=1)))
    return groups


def examine(t,arm,seed):
    q=path(ROOT,arm,seed)
    if not (q/"settings.json").is_file():
        return
    cfg=fetch(q/"settings.json")
    tag=dict(arm=arm,seed=seed)
    assert cfg["code"]==files() and cfg["seed"]==seed and cfg["arm"]==arm
    assert cfg["study"]==SEAL and cfg["cap"]==CAP
    src=ROOT/("v2hingeplain"+arm+str(seed))
    assert digest(src/"xlong.json")==cfg["source"] and fetch(src/"xlong.json")["sha256"]==cfg["raw"]
    assert digest(src/"settings.json")==cfg["config"]
    assert fetch(src/"settings.json")["origin"]["sha256"]==cfg["parent"]
    t["settings"].append({**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]})
    stamp=digest(q/"settings.json")
    parts={}
    sets=[]
    for i,label in enumerate(("first","second","draft")):
        target=q/(label+".json")
        if not target.exists():
            continue
        v=fetch(target)
        assert v["part"]==label and v["setup"]==stamp
        parts[label]=digest(target)
        t["files"].append(dict(**tag,part=label,seconds=v["seconds"],settings=stamp,proof=parts[label]))
        if label=="draft":
            scores=natural(t,tag,v)
        else:
            sets.append(condition(t,dict(**tag,style=i),v["rows"]))
    if not (q/"result.json").is_file():
        return
    assert len(parts)==3 and fetch(q/"result.json")==dict(settings=stamp,parts=parts)
    own,twin=scores["own"],scores["twin"]
    t["decisions"].append(dict(**tag,original=own["correct"],changed=twin["changed"],
          repairs=twin["repair"],lost=twin["loss"],empty=scores["empty"]["correct"],
          all_groups=sum(r["full"] for g in sets for r in g),
          bias=int(all(g[-1]["bias"] for g in sets)),
          unassisted=int(own["correct"]>=10),
          skill=int(own["correct"]>=10 and all(r["beyond"] for g in sets for r in g)),
          draft_prediction=int(twin["changed"]>0 and twin["loss"]>0),
          conflict_prediction=int(any(not sum(r["full"] for r in g) for g in sets))))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for arm in MODELS:
            examine(t,arm,i)
    print("BYLINE",len(t["settings"]),len(t["contrast"]),len(t["decisions"]))
    for k,cols in t.items():
        if cols:
            report.output("byline_"+k+".csv",cols)


if __name__=="__main__":
    emit()
