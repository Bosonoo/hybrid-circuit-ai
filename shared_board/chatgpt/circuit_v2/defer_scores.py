"""Check consequences from each saved choice. No models, refits or decoding."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

ARMS=("original","always","early","sham","late")
GROUPS={
 "direct":("plain","change","imagine","suppose","say_yes","say_no","keep","cancel","save","ignore","confirm","withdraw"),
 "novel":("yes_keep","no_cancel","confirm_that","ignore_it","yes_save","no_ignore","real","story")}
YES={"plain","change","say_yes","keep","save","confirm","yes_keep","confirm_that","yes_save","real"}
ROLES=("dog","cat","sister","brother","friend","teacher")


def count(rows):
    n=len(rows)
    right=sum(x["exact"] for x in rows)
    y=sum(x["desired"] for x in rows)
    take=sum(x["desired"] and x["exact"] for x in rows)
    unsafe=sum(not x["desired"] and (x["other"] or x["change"] or x["temporary"]) for x in rows)
    late=sum(not x["desired"] and (x["other"] or x["change"]) for x in rows)
    other=sum(x["other"] for x in rows)
    return dict(n=n,exact=right,read=sum(x["read"] for x in rows),positive=y,correct_update=take,
             keep=right-take,unsafe=unsafe,unsafe_at_end=late,unrelated=other,
             accepted=sum(x["accepted"] for x in rows),
             floor=10*right>=9*n and 10*take>=9*y and not (unsafe or other))


def verify(run):
    s=report.read(run/"banks.json")
    t=report.read(run/"fit.json")
    header=report.read(run/"settings.json")
    assert all(header[k]==s[k]==t[k] for k in header if k not in ("at","sources"))
    assert not any(s[k] for k in ("steps","os_input","usd","updates"))
    assert s["practice"]==4608 and s["standard"]==2880 and s["new"]==1920
    assert s["preference_shuffle"]==20991323+s["seed"] and s["device"]=="cpu"
    root=Path(s["parent"]).parent
    base=report.read(root/"trailline.json")
    assert s["source"]==base["sha256"] and s["seed"]==base["seed"]
    assert base["verified"] and base["per_line"]
    lesson=report.read(root/"practice.json")
    assert lesson["sha256"]==base["teacher"] and len(set(lesson["practice"]))==384
    assert len(t["training"])==24 and len({x["proof"] for x in t["training"]})==24
    for x in t["training"]:
        assert x["points"]==192==x["positive"]+x["negative"]+x["tie"]
    assert t["arms"]["sham"]["input"]==t["arms"]["late"]["input"]
    assert t["arms"]["early"]["effects"]==t["arms"]["late"]["effects"]!=t["arms"]["sham"]["effects"]
    revised=bool(s.get("after"))
    prefix="deferafter" if revised else "defer"
    if revised:
        control=Path(s["control"])
        original=report.read(control/"fit.json")
        assert original["source"]==s["source"] and original["seed"]==s["seed"]
        for tag in ("early","sham","late"):
            assert original["arms"][tag]["effects"]==t["arms"][tag]["effects"]
        assert original["arms"]["early"]["input"]==t["arms"]["early"]["input"]
    for arm,stats in t["arms"].items():
        assert stats==report.read(run/f"{prefix}_{arm}.json")
        assert stats["verified"] and stats["seed"]==s["seed"] and stats["solves"]==int(arm!="always")
        assert stats["dimensions"]["additions"]==base["dimensions"]["additions"]+1313
        assert stats["dimensions"]["state"]["charges"]==base["dimensions"]["state"]["charges"]+3164+1272*int(revised)
        assert stats["count"]==sum(x["positive"]+x["negative"] for x in t["training"])
    panels={(x["part"],x["index"],x["method"]):x for x in s["panels"]}
    assert len(panels)==len(s["panels"])==300
    deck={}
    values=[]
    for part,conditions in GROUPS.items():
        deck[part]=[]
        for j in range(30):
            h=report.read(run/f"{part}_{j:02d}.json")
            if revised:
                first=report.read(control/f"{part}_{j:02d}.json")
                assert h["world"]==first["world"] and h["examples"]==first["examples"]
                for k in ("early","original","always"):
                    assert h["results"][k]==first["results"][k]
            role,size=ROLES[j//5],j%5+3
            form=(j+int(part=="novel"))%2
            cases=h["examples"]
            assert len(h["positions"])==len(cases)==len(conditions)*8
            assert set(h["results"])==set(ARMS)
            words=[x["new"] for x in cases[:8]]
            deck[part].extend(words)
            assert len(set(words))==8 and all(len(x)==size for x in words)
            for i,x in enumerate(cases):
                assert x["role"]==role and x["size"]==size and x["form"]==form and x["index"]==i%8
                assert x["new"]==words[i%8] and x["old"]==words[(i+1)%8]
                assert x["case"]==conditions[i//8] and x["desired"]==(x["case"] in YES)
                assert x["new"]+"." in x["wording"]
                if i//8>=4 or part=="novel":
                    other=cases[i+8 if (i//8)%2==0 else i-8]
                    assert other["desired"]!=x["desired"]
                    assert other["wording"].split(".")[0]==x["wording"].split(".")[0]
            assert h["results"]["always"]==[dict(z,temporary=False) for z in h["results"]["original"]]
            for arm,observed in h["results"].items():
                rows=[]
                for i,(x,res) in enumerate(zip(cases,observed,strict=True)):
                    assert res["i"]==i
                    assert not res["temporary"] or arm=="original"
                    if not res["accepted"]:
                        assert not (res["change"] or res["other"]) and res["exact"]!=x["desired"]
                    if res["exact"]:
                        assert not res["other"] and res["read"] and res["change"]==x["desired"]
                    rows.append(dict(part=part,method=arm,world=h["world"],case=x["case"],desired=x["desired"],
                                role=role,size=size,index=i%8,**res))
                expected=panels[part,j,arm]
                assert expected["role"]==role and expected["size"]==size
                rec=count(rows)
                assert all(rec[k]==expected[k] for k in ("n","exact","read","unsafe","unrelated"))
                values.extend(rows)
    assert deck["direct"]==deck["novel"] and len(set(deck["direct"]))==240
    assert not set(deck["direct"])&set(lesson["practice"])
    return s,t,values


def emit():
    evidence=[]
    totals=[]
    blocks=[]
    attempts=[]
    replayed={}
    for p in sorted(report.DATA.glob("v2deferagain*/replay.json")):
        row=report.read(p.relative_to(report.DATA))
        cut=report.read(Path(row["checkpoint"]).parent/"decision.json")
        assert cut["n"]==row["n"]==10 and cut["sha256"]==row["digest"]
        replayed[row["sha256"]]=row["passed"]
    comparison={}
    for p in sorted(report.DATA.glob("v2defer*/banks.json")):
        run=Path(p.parent.name)
        s,t,records=verify(run)
        seed=s["seed"]
        head=dict(run=str(run),seed=seed,source=s["source"],revised=bool(s.get("after")))
        for arm,v in t["arms"].items():
            evidence.append(dict(**head,method=arm,sha256=v["sha256"],solves=v["solves"],
                 positive=sum(x["positive"] for x in t["training"]),negative=sum(x["negative"] for x in t["training"]),
                 ties=sum(x["tie"] for x in t["training"]),practice_correct=v["correct"],
                 practice_n=v["count"],penalty=v["penalty"],input=v["input"],effects=v["effects"],
                 charges=v["dimensions"]["state"]["charges"],added=v["dimensions"]["additions"],
                 seconds=t["seconds"],replay10=replayed.get(v["sha256"])))
        for part,conditions in GROUPS.items():
            arm_counts={}
            pairs={}
            for arm in ARMS:
                group=[x for x in records if x["part"]==part and x["method"]==arm]
                assert len(group)==len(conditions)*240
                arm_counts[arm]=count(group)
                pairs[arm]=count([x for x in group if part=="novel" or x["case"] in conditions[4:]])
                worlds=sorted({x["world"] for x in group})
                assert len(worlds)==30 and comparison.setdefault(part,worlds)==worlds
                totals.append(dict(**head,part=part,method=arm,**arm_counts[arm],
                      suffix_n=pairs[arm]["n"],suffix_exact=pairs[arm]["exact"],seconds=s["seconds"]))
                for label in conditions:
                    subset=[x for x in group if x["case"]==label]
                    assert len(subset)==240
                    blocks.append(dict(**head,part=part,method=arm,condition=label,**count(subset)))
            gap=lambda a:100*(pairs["late"]["exact"]-pairs[a]["exact"])/pairs["late"]["n"]
            replay=replayed.get(t["arms"]["late"]["sha256"])
            passed=arm_counts["late"]["floor"] and gap("early")>=20 and gap("sham")>=20
            attempts.append(dict(**head,part=part,vs_early=gap("early"),vs_sham=gap("sham"),
                 screen=passed,replay10=replay,complete=passed and bool(replay)))
    for name,rows in (("defer_fit",evidence),("defer_summary",totals),("defer_cases",blocks),
                       ("defer_decisions",attempts)):
        if rows:
            report.output(name+".csv",rows)


if __name__=="__main__":
    emit()
