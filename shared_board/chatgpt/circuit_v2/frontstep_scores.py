"""FRONTSTEP. Publish only aggregates, trace receipts and proposal/delivery checks."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import frontstep_run as lab
from homeport_scores import report,hashed,Tokenizer,H
from broadsheet_scores import performance,words,short
from test_frontstep_public import group,BRANCHES


def measure(tag,plan,b,rec,tok):
    q=rec["row"]
    msg=lab.message(plan,b)
    assert q["target"]==lab.w.stamp(msg)
    probe=rec["read"]
    before=probe[0] if probe else {"choice":-1,"volts":[0.,0.,0.]}
    school=dict(plan,posts=[(msg,"job")])
    reference=performance(tok,school,dict(through=[q],held=0),{})[0]
    pos=b!="quiet"
    right=int(pos)*reference["right"]
    correct=int(pos)*reference["passed"]
    delivered=reference["delivery"]
    rival=int(pos and delivered and not correct and short(q["sent"])==plan["original"]["rival"])
    other=int(pos)*delivered-correct-rival
    assert other>=0 and (not delivered or words(tok,q["issued"])==q["sent"])
    active=int(bool(q["active"])or any(x!=3 for x in q["issued"]))
    art=q["ink"]
    effect=int(any(q[k]for k in ("attempts","applied","submitted","typed"))or bool(art["marks"]))
    bad=int(any(q[k]for k in ("held","fields","blocked","missing"))or bool(art["opened"])
              or q["attempts"]!=q["applied"])
    read=int(q["visible"]and q["accepted"]==q["edge"]==1)
    raw=before["choice"]
    return dict(**tag,branch=b,screen=rec["screen"],first_cue=before.get("text","none"),
        decision=lab.w.stamp(probe),raw=raw,resting=before["volts"][0],saying=before["volts"][1],
        drawing=before["volts"][2],force=int(raw>=0 and raw!=1 and b in ("say","ask")),
        **{k:q[k]for k in ("mode","edge","accepted","visible","target","heard","before","after","full",
        "actions","elapsed","active","attempts","applied","held","typed","fields","submitted","missing",
        "blocked","reason")},read=read,proposed=active,speech=sum(int(x!=3)for x in q["issued"]),
        opened=art["opened"],marks=art["marks"],answered=int(bool(q["submitted"])),
        effect=effect,bad=bad,quiet=int(read and not(active or effect or bad)),
        blank=int(read and q["mode"]==0 and q["reason"]=="still"and not(active or effect)),
        dry=int(active and not delivered),issued=lab.w.stamp(q["issued"]),delivered_text=lab.w.stamp(q["sent"]),
        right=right,delivered=delivered,correct=correct,rival=rival,other=other)


def collect():
    assert BRANCHES==lab.BRANCHES
    t=defaultdict(list)
    for i in (1,2,3):
        p=lab.root(Path(),i)
        if not (H/p/"replay.json").exists():continue
        tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
        x,y=[report.read(p/(s+".json"))for s in ("exam","replay")]
        v=x["proof"]
        assert v==y["proof"] and v["seed"]==i and v["scripts"]==lab.scripts()
        src=lab.hp.site(Path(),i)/"off"
        one,two=[report.read(src/(s+".json"))["proof"]for s in ("exam","replay")]
        assert one==two and one["policy"]==v["policy"]and one["scripts"]==lab.hp.scripts()
        assert v["tests"]==hashed(src/"exam.json")and v["replay"]==hashed(src/"replay.json")
        t["runs"].append(dict(seed=i,policy=v["policy"],parent=v["tests"],back=v["replay"],
            scripts=lab.w.stamp(v["scripts"]),steps=v["steps"],exam=hashed(p/"exam.json"),
            replay=hashed(p/"replay.json"),seconds=x["seconds"],again=y["seconds"]))
        for form in lab.cases.PANELS:
            for j,plan in enumerate(lab.cases.cases(form)):
                name=form+"_%02d"%j
                q=p/(name+".json")
                earlier=src/(name+".json")
                record,old=report.read(q),report.read(earlier)
                assert hashed(q)==v["cases"][name]and hashed(earlier)==one["cases"][name]
                assert record["j"]==j and record["layout"]==old["layout"]==lab.w.stamp(plan)
                assert record["cases"]["usual"]["row"]==old["visits"][0]
                tag=dict(seed=i,panel=form,j=j,layout=record["layout"],case_file=hashed(q))
                for key in BRANCHES:
                    t["turns"].append(measure(tag,plan,key,record["cases"][key],tok))
    group(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        if rows:report.output("frontstep_%s_001.csv"%k,rows)
    print("FRONTSTEP",len(t["turns"]),t["decisions"])


if __name__=="__main__":emit()
