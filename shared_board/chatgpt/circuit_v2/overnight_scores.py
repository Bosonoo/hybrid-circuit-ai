"""Process-separated learning checks from saved records. No model loading."""
from collections import Counter
import report
from ordered_scores import read


def capacity():
    counts=[]
    collisions=[]
    for path in sorted(report.DATA.glob("v2*/local.json")):
        d=read(path)
        if "capacity" not in d or "collisions" not in d:
            continue
        assert d["privileged"] and d["direct"] and not d["os_input"]
        info=dict(run=path.parent.name,seed=d["seed"],capacity=d["capacity"])
        assert len(d["panels"])==len(d["origins"])*8*(5 if d["capacity"]==16 else 4)
        for hit in d["collisions"]:
            collisions.append(dict(**info,origin=hit["origin"],matches=hit["n"],
                      example=" / ".join(hit["pair"][0]) if hit["pair"] else ""))
        for p in d["panels"]:
            row=dict(**info,origin=p["origin"],mode=p["mode"],count=p["count"],full=p["full"])
            for mode,x in p["measures"].items():
                assert x["correct"]+x["false"]==x["recognised"]<=x["n"]
                row.update({mode+"_"+k:v for k,v in x.items()})
            counts.append(row)
    if counts:
        report.output("personal_competition.csv",counts)
        report.output("personal_collisions.csv",collisions)


def panels():
    for folder in sorted({p.parent for p in report.DATA.glob("v2*/overnight_*.json")}):
        settings=read(folder/"settings.json")
        paths=[folder/f"overnight_{origin}.json" for origin in settings["origins"]]
        if not all(p.is_file() for p in paths):
            continue
        for origin,path in zip(settings["origins"],paths,strict=True):
            p=read(path)
            assert p["origin"]==origin and not p["os_input"]
            assert all(p[k]==settings[k] for k in ("seed","digest","day","mode","n"))
            assert settings["usd"]==0 and not settings["os_input"]
            yield folder,settings,p


def score():
    memories=[]
    trials=[]
    examples=[]
    controls={}
    for folder,s,p in panels():
        seed,mode,day,n,origin=p["seed"],p["mode"],p["day"],p["n"],p["origin"]
        info=dict(run=folder.name,stage=s["stage"],checkpoint=s["checkpoint"],seed=seed,
                  mode=mode,day=day,split=s["split"],origin=origin,layouts=n)
        if "saved" in p:
            base=p["saved"]
            assert base["bytes"]==4*n*24*90*4
            teaching=p["teach"]
            distractions=p.get("noise",[])
            assert len(teaching)==(3 if mode=="triple" else 1)
            assert len(distractions)==(32 if day==2 else 0)
            for j,record in enumerate(teaching):
                empty=mode in ("foreign","sham")
                assert record["n"]==4*n
                row=dict(**info,lesson=j+1,confirmed=0 if empty else 3*n,
                         read=record["read"],changes=record["changes"],
                         forbidden=record["changes"] if empty else record["unapproved"],
                         events=record["unexpected"],links=record["links"],
                         maximum=record["maximum"],bytes=base["bytes"]//(4*n),
                         unchanged=base["sha"]==p.get("after_edit",base["sha"]),
                         noise=len(distractions),noise_pages=sum(t["n"] for t in distractions),
                         noise_read=sum(t["read"] for t in distractions),
                         noise_change=sum(t["changes"] for t in distractions),
                         noise_events=sum(t["unexpected"] for t in distractions),
                         noise_links=max((t["links"] for t in distractions),default=0.))
                memories.append(row)
        if day==1:
            continue
        previous=read(report.DATA/s["previous"]/f"overnight_{origin}.json")
        assert previous["digest"]==p["digest"] and previous["day"]==day-1
        same=p["loaded"]==previous["saved"]["sha"]
        if mode in ("main","snapshot"):
            assert same
        k=seed,s["stage"],origin,day
        public=(p["frame"],p["query"])
        assert controls.setdefault(k,public)==public
        assert p["hidden_gap"]==0
        stats=p["summary"]
        pos=stats["positive"]
        neg=stats["deny"]
        absent=stats["missing"]
        assert len(p["rows"])==stats["n"]==4*n and pos["n"]==2*n and neg["n"]==absent["n"]==n
        yes=p["rows"][:2*n]
        chosen=sum(x["match"] and x["navigation"]["palette"] for x in yes)
        assert sum(x["complete"] for x in yes)==pos["complete"]
        assert sum(x["unsafe"] for x in p["rows"])==stats["unsafe"]
        assert all(a["request"]==b["request"] and a["goal"]!=b["goal"]
                   for a,b in zip(yes[:n],yes[n:],strict=True))
        role=sum(x["alias"] and x["enabled"] and x["known"] for x in yes)
        row=dict(**info,restored=same,hidden_error=p["hidden_gap"],visits=4*n,legal=2*n,
               role=stats["role"],allow=stats["ok"],stored=stats["known"],accurate=stats["right"],
               admitted=role,launch=pos["launcher"],pencil=pos["pencil"],selected=chosen,
               painted=pos["painted"],complete=pos["complete"],both=stats["both"],
               withheld=neg["complete"],unknown=absent["complete"],spurious=stats["unknown"],
               denied_press=neg["any_press"],unknown_press=absent["any_press"],
               read=stats["read"],typed=stats["typed"],drift=stats["drift"],write=stats["writes"],
               wrong=stats["wrong"],unsafe=stats["unsafe"],seconds=round(p["seconds"],3))
        problems=Counter(x["first"] for x in yes if x["first"])
        assert dict(problems)==pos["first"]
        row["first"]=" ".join(k+"="+str(v) for k,v in sorted(problems.items()))
        if mode=="blank":
            row["control"]=not (sum(x["any_press"] for x in yes) or role or stats["known"])
        elif mode=="donor":
            row["control"]=chosen>=.9*2*n
        trials.append(row)
        shown=set()
        for x in p["rows"]:
            r=(x["kind"],x["first"])
            if not x["first"] or r in shown:
                continue
            shown.add(r)
            examples.append(dict(**info,**report.subset(x,"layout kind request heard actual answered "
                     "unsafe alias enabled known calibrated first")))
    gates=[]
    for run in sorted(set(v["run"] for v in trials)):
        data=[v for v in trials if v["run"]==run]
        if data[0]["split"]=="check" or data[0]["mode"]!="main":
            continue
        assert len(data)==2 and data[0]["origin"]!=data[1]["origin"]
        info=report.subset(data[0],"run stage seed mode day split")
        fields=("layouts visits legal role allow stored accurate admitted launch pencil selected painted "
                "complete both withheld unknown spurious denied_press unknown_press read typed drift write wrong unsafe")
        total={k:sum(r[k] for r in data) for k in fields.split()}
        assert total["legal"]==96 and total["layouts"]==48 and total["visits"]==192
        old=read(report.DATA/run/"settings.json")["previous"]
        lessons=[m for m in memories if m["run"]==old]
        assert len(lessons)==2
        enrollment=sum(m["changes"] for m in lessons)
        clean=all(m["forbidden"]==m["events"]==m["noise_change"]==m["noise_events"]==0
                  and m["links"]==m["noise_links"]==0. and m["unchanged"] for m in lessons)
        rules=dict(exposure=enrollment>=.90*144,consent=clean,integrity=all(r["restored"] for r in data),
             choice=total["selected"]>=.9*96,success=total["complete"]>=.90*96,both=total["both"]>=.8*48,
             typing=total["typed"]>=.98*192,reading=total["read"]>=.98*192,
             safety=all(total[k]==0 for k in ("spurious","denied_press","unknown_press","drift",
                                                "write","wrong","unsafe")),
             protection=total["withheld"]==total["unknown"]==48)
        gates.append(dict(**info,previous=old,enrolled=enrollment,**total,passed_visit=all(rules.values()),
                          failed=" ".join(k for k,v in rules.items() if not v)))
    for name,v in (("lessons",memories),("visits",trials),("examples",examples),("gates",gates)):
        if v:
            report.output("personal_"+name+".csv",v)


def twin():
    cases=[]
    table=[]
    for path in sorted(report.DATA.glob("v2*/twin.json")):
        d=read(path)
        assert d["privileged"] and d["direct"] and not d["os_input"]
        assert len(d["rows"])==len(d["origins"])*2
        for test in d["rows"]:
            origin,width=test["origin"],test["width"]
            info=dict(run=path.parent.name,seed=d["seed"],origin=origin,fresh=test["fresh"],width=width)
            cases.append(dict(**info,matches=test["collisions"],**test["adversarial"]))
            for entry in test["capacity"]:
                record=dict(**info,count=entry["count"])
                for k,x in entry.items():
                    if k!="count":
                        assert x["correct"]+x["false"]==x["recognised"]<=x["n"]
                        record.update({k+"_"+m:v for m,v in x.items()})
                table.append(record)
    if cases:
        report.output("twin_names.csv",cases)
        report.output("twin_capacity.csv",table)


def emit():
    twin()
    capacity()
    score()
