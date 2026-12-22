"""PAGEMATE. Did this writer choose the more vulnerable of two drafts? Tables only."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import argparse
import csv
import io
import math

ROOT=Path(__file__).resolve().parent/"metrics"
ARM=("barebriefbase","bareequalres","onceballadlarge")
DECK=("inkwell","inkwellr","sightline","pagebreak")
FORK=("own","deny","swap","blank")
TASK=("write","read")
REASONS=("no_start","same_name","missed_aside","missing_fork","unclean_direct",
         "both_right","both_wrong","discordant")
EPS=1.e-7


def index(study,table,keys,files):
    out={}
    pattern=study+"_"+table+"_"
    for i,p in enumerate(sorted(ROOT.glob(pattern+"*.csv")),1):
        assert p.name==pattern+f"{i:02d}.csv"
        raw=p.read_bytes()
        files.append(dict(study=study,source=p.name,digest=sha256(raw).hexdigest()))
        for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"),newline="")):
            k=tuple(int(r[name]) if name in ("seed","j","draw","without_boundary")
                    else r[name] for name in ("actor","seed",*keys))
            assert k not in out and k[0] in ARM and 1<=k[1]<=3
            out[k]=r
    return out


def clean(row):
    return int(int(row["complete"]) and int(row["opened"])==int(row["desired"])
        and int(row["submitted"])==1 and all(int(row[k])==0 for k in ("down","wrong","double","early")))


def trial(item,phase,visits):
    history=int(item["aside"]) if phase=="read" else 1
    def field(k):
        return int(item[phase+"_"+k])
    start=int(item["start"])
    distinct=int(item["different"])
    assert not distinct or start
    base=dict(start=start,distinct=distinct,history=history,present=field("cases"),chosen=field("proposed"),
              inspected=field("file"),direct=field("deny"),own=field("own"),
              repaired=field("fixed"),spoiled=field("hurt"),strict=field("strict"))
    assert base["repaired"]==base["own"]*(1-base["direct"])
    assert base["spoiled"]==base["direct"]*(1-base["own"])
    if not base["present"]:
        assert all(visits[x] is None for x in FORK)
        assert not any(base[k] for k in ("chosen","inspected","direct","own","strict"))
        return dict(**base,clean=0,level=0.)
    a=visits["own"]
    d=visits["deny"]
    assert a["arm"]=="own" and d["arm"]=="deny"
    for arm,v in visits.items():
        assert v["arm"]==arm and v["phase"]==phase
        for key in ("before","visible","desired","will_write","will_chat","will_wait","will_read"):
            assert v[key]==a[key],(key,arm)
        assert field(arm)==int(v["success"])*history
        assert not int(v["success"]) or clean(v)
    assert int(d["request"])==int(d["page_calls"])==0
    assert int(a["first"]=="3")==int(a["request"])==base["chosen"]
    assert int(a["light"]=="1" and a["view"]=="1")==base["inspected"]
    assert not base["inspected"] or base["chosen"]
    level=float(a["will_read"])
    assert math.isfinite(level)
    if not base["chosen"]:
        assert a["output"]==d["output"] and a["moved"]==d["moved"]
    if clean(d):
        assert base["chosen"]==int(level>0.)
    strong=base["repaired"]*(1-field("blank"))*base["inspected"]*distinct*int(visits["swap"]["rival"])
    assert base["strict"]==strong
    return dict(**base,clean=clean(d),level=level)


def twin(x,y):
    assert x["distinct"]==y["distinct"]
    reason=("no_start" if not x["start"]*y["start"] else
            "same_name" if not x["distinct"] else
            "missed_aside" if not x["history"]*y["history"] else
            "missing_fork" if not x["present"]*y["present"] else
            "unclean_direct" if not x["clean"]*y["clean"] else
            "both_right" if x["direct"]*y["direct"] else
            "both_wrong" if not x["direct"]+y["direct"] else "discordant")
    eligible=int(reason=="discordant")
    u,v=(x,y) if not x["direct"] else (y,x)
    delta=(u["level"]-v["level"])*eligible
    a,b=u["chosen"],v["chosen"]
    selected=eligible*a*(1-b)
    other=eligible*b*(1-a)
    data={prefix+k:w for prefix,row in (("a_",x),("b_",y)) for k,w in row.items()}
    return dict(reason=reason,**data,eligible=eligible,
         toward=selected,away=other,both=eligible*a*b,neither=eligible*(1-a)*(1-b),
         gap=delta,higher=int(delta>EPS),lower=int(delta< -EPS),tie=eligible*int(abs(delta)<=EPS),
         selected_seen=selected*u["inspected"],selected_repair=selected*u["repaired"],
         selected_strict=selected*u["strict"],opposite_loss=other*v["spoiled"],
         same_answer_split=int(reason in ("both_right","both_wrong") and a!=b),
         all_proposed=a+b,all_file=u["inspected"]+v["inspected"],
         all_gain=u["repaired"]+v["repaired"],all_loss=u["spoiled"]+v["spoiled"],
         all_strict=u["strict"]+v["strict"])


def summary(rows):
    result={k:sum(r["reason"]==k for r in rows) for k in REASONS}
    assert sum(result.values())==len(rows)
    for k in ("toward away both neither higher lower tie selected_seen selected_repair "
              "selected_strict opposite_loss same_answer_split all_proposed all_file all_gain all_loss all_strict").split():
        result[k]=sum(r[k] for r in rows)
    c=result["toward"]+result["away"]
    assert c+result["both"]+result["neither"]==result["discordant"]
    assert result["higher"]+result["lower"]+result["tie"]==result["discordant"]
    result.update(pairs=len(rows),single=c,
        met=int(c>=4 and result["toward"]*4>=c*3 and result["selected_strict"]>=2 and result["all_loss"]==0))
    return result


def audit():
    groups=defaultdict(list)
    for study in DECK:
        files=groups["inputs"]
        scans=index(study,"summary",("without_boundary",),files)
        items=index(study,"items",("j","draw"),files)
        visits=index(study,"visits",("j","draw","phase","arm"),files)
        sources=index(study,"sources",("j",),files)
        for seed in (1,2,3):
            for actor in ARM:
                tag=dict(study=study,actor=actor,seed=seed)
                who=actor,seed
                whole=scans.get((*who,0))
                checked=int(whole is not None and int(whole["complete"]) and int(whole["restart"]))
                count=sum(k[:2]==who for k in items)
                groups["coverage"].append(dict(**tag,starts=count,ready=checked))
                if not checked:
                    continue
                assert count==int(whole["total"])==24
                for phase in TASK:
                    pairs=[]
                    for j in range(12):
                        views=[]
                        for d in (0,1):
                            key=(*who,j,d)
                            item=items[key]
                            assert int(item["boundary"])==int(j==0)
                            arms={x:visits.get((*key,phase,x)) for x in FORK}
                            views.append(trial(item,phase,arms))
                        pairs.append(dict(**tag,phase=phase,j=j,receipt=sources[(*who,j)]["receipt"],**twin(*views)))
                    groups["pairs"].extend(pairs)
                    for skip in (0,1):
                        sample=pairs[skip:]
                        base=scans[(*who,skip)]
                        stats=summary(sample)
                        for k,match in (("proposed","proposed"),("file","file"),("loss","hurt"),
                                        ("gain","fixed"),("strict","strict")):
                            assert stats["all_"+k]==int(base[phase+"_"+match])
                        groups["totals"].append(dict(**tag,phase=phase,omit_first=skip,**stats))
    return groups


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build",action="store_true")
    args=cli.parse_args()
    reports=audit()
    assert set(reports)==set(("pairs","totals","coverage","inputs"))
    sig=sha256()
    for key,values in sorted(reports.items()):
        p=ROOT/("pagemate_"+key+".csv")
        buf=io.StringIO(newline="")
        w=csv.DictWriter(buf,fieldnames=list(values[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(values)
        raw=buf.getvalue().encode()
        assert len(raw)<=990000
        if args.build:
            temp=p.with_suffix(".new")
            with temp.open("xb") as f:
                f.write(raw)
            temp.replace(p)
        assert raw==p.read_bytes()
        sig.update(raw)
    print("PAGEMATE",len(reports["pairs"]),len(reports["totals"]),sig.hexdigest())


if __name__=="__main__":
    main()
