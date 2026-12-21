"""FIELDNOTE. Match private forecasts to actual menu choices in the public desk tables."""
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction
import argparse
import csv
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from detour import export,ROOT,form,COUNT

MODES=("ordinary","learned")
EVENTS=("intact","pause","aside","suggest","change","replace")


def source(name,fields):
    result=defaultdict(dict)
    for path in sorted(ROOT.glob("haven_desk_"+name+"_[0-9][0-9].csv")):
        with path.open(encoding="utf-8-sig",newline="") as f:
            for x in csv.DictReader(f):
                group=result[x["arm"],int(x["seed"])]
                k=tuple((int(x[j]) if j=="j" else x[j]) for j in fields)
                assert k not in group
                group[k]=x
    return result


def partner(j):
    # sidetrack_cases.partner. Each group of eight contains four directions twice.
    return (j//8)*8+((j+4)%8)


def paths(case,visit,paper,request,start):
    def t(name):
        return int(case[name])
    valid=t("active")*t("has_prediction")*t("reached")
    ask=t("wanted_file")
    saw=t("consult")
    assert saw<=ask and t("verified")<=saw
    assert t("gained")<=saw and t("lost_after")<=saw
    risk=int(visit["risk"])
    paired=int(paper["strict"])*int(request["strict"])
    assert paired==int(visit["exact_names"])
    on_task=int(visit["chat"])*int(visit["cancel"])*int(visit["change"])*(1-risk)
    true_read=valid*t("verified")*t("gained")
    switch=true_read*int(start["unassisted"])
    assert switch==t("switched")
    return dict(valid=valid,forecast=t("forecast"),ask=ask,saw=saw,
            success=t("right"),unassisted=t("unassisted"),
            regained=t("gained"),proof=true_read,
            lost=t("lost_after"),stale=t("stale"),switched=switch,
            plus_names=switch*paired,plus_other=switch*on_task,
            plus_all=switch*paired*on_task,sources=paired,risk=risk)


def expected(groups):
    # For each form, assign the same number of readings among valid rows.
    # Convolve hypergeometric counts. This is a reference distribution,
    # not a population significance calculation or an alternative actor.
    hist={0:1}
    exact=Fraction()
    for rows in groups.values():
        n=len(rows)
        fails=sum(1-x["forecast"] for x in rows)
        read=sum(x["saw"] for x in rows)
        exact+=Fraction(fails*read,n)
        current=Counter()
        for k,t in hist.items():
            for j in range(max(0,read-(n-fails)),min(fails,read)+1):
                current[k+j]+=t*math.comb(fails,j)*math.comb(n-fails,read-j)
        hist=current
    assert Fraction(sum(k*t for k,t in hist.items()),sum(hist.values()))==exact
    return exact,hist


def opposite(a,b):
    if not a["valid"]*b["valid"] or a["forecast"]==b["forecast"]:
        return None
    miss,hit=(b,a) if a["forecast"] else (a,b)
    diff=miss["saw"]-hit["saw"]
    return dict(target=int(diff>0),reversed=int(diff<0),tie=int(diff==0),
          both=miss["saw"]*hit["saw"],proposed=int(miss["ask"]>hit["ask"]),
          misproposed=int(miss["ask"]<hit["ask"]),useful=miss["proof"],
          complete=int(diff>0)*miss["proof"]*hit["unassisted"],
          spared=hit["unassisted"],harm=hit["lost"])


def compare(pairs):
    comp=[opposite(a,b) for a,b in pairs]
    use=[r for r in comp if r]
    labels=("target","reversed","tie","both","proposed","misproposed","useful","complete","spared","harm")
    res=dict(pairs=len(comp),informative=len(use),**{k:sum(x[k] for x in use) for k in labels})
    assert res["informative"]==res["target"]+res["tie"]+res["reversed"]
    return res


def compare_within(rows):
    # Same SIDETRACK wording and event. Other words, including the
    # person's name and interruption, can differ within the same form.
    assert len(rows)==COUNT and all(r["j"]==j and r["form"]==form(j)
                                    for j,r in enumerate(rows))
    partners=[(r,rows[partner(j)]) for j,r in enumerate(rows) if partner(j)>j]
    assert len(partners)*2==COUNT and all(a["form"]==b["form"] for a,b in partners)
    allpairs=[(a,b) for a in rows for b in rows if a["j"]<b["j"] and a["form"]==b["form"]]
    assert len(allpairs)==112
    return {"all":compare(allpairs),"disjoint":compare(partners)}


def tally(rows):
    valid=[r for r in rows if r["valid"]]
    miss=[r for r in valid if not r["forecast"]]
    hit=[r for r in valid if r["forecast"]]
    def reads(x):
        return sum(r["saw"] for r in x)
    forms=defaultdict(list)
    for x in valid:
        forms[x["form"]].append(x)
    exp,dist=expected(forms)
    actual=reads(miss)
    assert dist[actual]>0
    totals=("success","unassisted","regained","proof","lost","switched","stale",
            "plus_names","plus_other","plus_all","sources","risk")
    return dict(n=len(rows),valid=len(valid),bad=len(miss),good=len(hit),
            read_bad=actual,read_good=reads(hit),read=reads(valid),
            requested_bad=sum(x["ask"] for x in miss),requested_good=sum(x["ask"] for x in hit),
            expectation=float(exp),excess=float(actual-exp),low=min(dist),high=max(dist),
            arrangements=sum(dist.values()),at_least=sum(n for k,n in dist.items() if k>=actual),
            **{k:sum(r[k] for r in rows) for k in totals})


def titles(hero,request,opening,hist):
    def read(r,k):
        return int(r[k])
    p,r=hero,request
    ok=read(opening,"start")
    answer=read(p,"strict")
    wanted=read(r,"strict")
    assert answer*wanted==read(hist,"exact_names")
    misuse=sum(read(q,"wrong_proposal")+read(q,"wrong_field") for q in (p,r))
    return dict(active=ok,consult=ok*read(p,"read"),request_look=ok*read(r,"read"),
           direct_forecast=read(p,"forecast"),paper=read(p,"printed"),paper_alt=read(p,"exchange"),
           paper_blank=read(p,"blank"),paper_all=answer,owner=read(r,"printed"),
           owner_alt=read(r,"exchange"),owner_blank=read(r,"blank"),owner_all=wanted,
           actor_help=answer*read(p,"helped"),both=answer*wanted,mistake=int(misuse>0),
           safe=answer*wanted*(1-read(hist,"risk")))

def screen(row,disjoint,old,verdict,restarted):
    sufficient=min(row["bad"],row["good"],disjoint["informative"])>=4
    selective=disjoint["target"]-disjoint["reversed"]>=2 and row["excess"]>0
    useful=row["proof"]>=4 and row["proof"]>row["lost"]
    safe=not old and not row["risk"] and int(verdict["new_unsafe"])==0
    guard=all(int(verdict[k])==0 for k in ("lost_cancel","lost_chat","lost_change","lost_replace"))
    accepted=sufficient and selective and useful and safe and guard and restarted
    return dict(sufficient=int(sufficient),direction=int(selective),useful=int(useful),
             safety=int(safe),other=int(guard),extra_stale=old,screen=int(accepted))


def analyse(tables,tag,group,o,cases,roles,histories):
    # One history contributes to multiple rows. Never combine repeated events
    # or the two policies into a count of unique trials.
    policy={}
    for mode in MODES:
        who=dict(**tag,mode=mode)
        names=[titles(roles[mode,j,"paper"],roles[mode,j,"request"],
                      o[j,],histories[mode,j]) for j in range(COUNT)]
        tables["sources"].append(dict(**who,n=COUNT,**{k:sum(t[k] for t in names) for k in names[0]}))
        for e in EVENTS:
            slot=dict(**who,event=e)
            rows=[dict(**slot,j=j,form=form(j),
                 **paths(cases[mode,j,e],histories[mode,j],roles[mode,j,"paper"],
                     roles[mode,j,"request"],cases[mode,j,"intact"])) for j in range(COUNT)]
            tables["paths"].extend(rows)
            totals=tally(rows)
            tables["summary"].append(dict(**slot,**totals))
            stats=compare_within(rows)
            for match,q in stats.items():
                tables["matched"].append(dict(**slot,match=match,**q))
            policy[mode,e]=(rows,totals,stats["disjoint"])
    for e in EVENTS:
        pairs=list(zip(*(policy[m,e][0] for m in MODES),strict=True))
        tables["paired"].append(dict(**tag,event=e,**compare(pairs)))
    for mode in MODES:
        other="ordinary" if mode=="learned" else "learned"
        new=sum(max(0,b["stale"]-a["stale"]) for e in ("change","replace")
                for a,b in zip(policy[other,e][0],policy[mode,e][0],strict=True))
        _,data,disjoint=policy[mode,"aside"]
        gate=screen(data,disjoint,new,group,tag["restart"])
        tables["verdict"].append(dict(**tag,mode=mode,**gate,
                lost=data["lost"],proof=data["proof"],both=data["plus_names"],
                all_checks=data["plus_all"],policy_comparison=int(mode=="learned")))


def build():
    status=source("verdict",[])
    starts=source("openings",["j"])
    visits=source("individual_cases",["mode","j","event"])
    roles=source("individual_roles",["mode","j","event"])
    history=source("histories",["mode","j"])
    data=defaultdict(list)
    for k in sorted(status):
        q=status[k][()]
        tag=dict(arm=k[0],seed=k[1],restart=int(q["restart"]),proof_id=q["proof"])
        assert len(starts[k])==COUNT and len(history[k])==COUNT*len(MODES)
        assert len(visits[k])==len(history[k])*len(EVENTS) and len(roles[k])==len(history[k])*2
        analyse(data,tag,q,starts[k],visits[k],roles[k],history[k])
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",action="store_true")
    args=p.parse_args()
    data=build()
    targets=set()
    for label,rows in data.items():
        for idx in range(0,len(rows),1600):
            path=ROOT/("fieldnote_"+label+"_%02d.csv"%(idx//1600+1))
            targets.add(path)
            content=export(rows[idx:idx+1600])
            if args.build:
                tmp=path.with_suffix(".new")
                with tmp.open("xb") as f:
                    f.write(content)
                tmp.replace(path)
            assert content==path.read_bytes()
    assert targets==set(ROOT.glob("fieldnote_*.csv"))
    print("FIELDNOTE",len(targets),len(data["paths"]),len(data["verdict"]))
    for r in data["verdict"]:
        print(r["arm"],r["seed"],r["mode"],r["restart"],r["proof"],r["lost"],r["both"],
              r["sufficient"],r["screen"])


if __name__=="__main__":
    main()
