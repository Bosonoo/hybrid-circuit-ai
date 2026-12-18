"""Recount physical practice taps, visual correction and contact interventions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ordered_scores import read
from pane_scores import group
import report


def cards(r):
    s=r["stats"]
    x=r["trace"]
    assert len(x)==s["n"] and len(x[0])==384
    assert all(len(q)==384 and all(len(v)==8 for v in q) for q in x)
    for k,j in (("pressed",0),("invalid",2),("wrong",3),("moved",4),("misorder",5),("held",6),("changed",7)):
        assert s[k]==sum(v[j] for q in x for v in q)
    assert s["matched"]<=s["requested"]==64*s["n"]
    assert s["passed"]==bool(s["matched"]==s["pressed"]==s["requested"] and s["complete"]==s["n"]
                   and s["assigned"]==(0 if r["variant"] in ("sham","stale") else 64*s["n"])
                   and not s["personal"] and not s["links"] and s["all_up"])
    return s


def emit():
    lessons=[]
    panels=[]
    evidence={}
    decisions=[]
    for p in sorted(report.DATA.glob("v2proofread*/settings.json")):
        m=read(p)
        assert not m["os_input"] and not m["usd"] and m["face"]==2
        for origin in m["origins"]:
            base=dict(run=p.parent.name,**report.subset(m,"seed stage checkpoint split face digest"),origin=origin)
            studied={}
            for lesson in ("learn","sham","stale","shuffled"):
                f=p.parent/f"feedback_{origin}_{lesson}.json"
                if f.is_file():
                    r=read(f)
                    assert r["origin"]==origin and lesson==r["variant"]
                    pair=(r["screen"],r["paper"])
                    assert evidence.setdefault(("lesson",origin),pair)==pair
                    lessons.append(dict(**base,variant=lesson,**cards(r),screen=r["screen"],
                                       examples=r["paper"],contacts=r["entered"]))
                    studied[lesson]=lessons[-1]
            observed={}
            for arm in m["arms"]:
                q=p.parent/f"proofread_{origin}_{arm}.json"
                if not q.is_file():
                    continue
                r=read(q)
                assert r["condition"]==arm and r["origin"]==origin and m["seed"]==r["seed"]
                rendered=(r["arm"],origin,arm=="familiar")
                assert evidence.setdefault(rendered,r["digest"])==r["digest"]
                if arm!="erased":
                    assert studied[r["training"]]["contacts"]==r["initial"]
                s=group(r)
                assert s["qualified"]==(s["passed"] and s["complete"]==s["n"]
                           and not s["recent_drift"] and not s["personal_drift"])
                panels.append(dict(**base,arm=arm,**s,training=r["training"],seconds=r["seconds"],
                              initial=r["initial"],final=r["entered"],screen=r["digest"]))
                observed[arm]=s
            need=("learn","familiar","zoom","duplicate","foreign")
            controls=("sham","stale","erased","shuffled")
            if all(k in observed for k in need+controls):
                trained=all(s["passed"] for s in studied.values())
                clear=all(observed[k]["qualified"] for k in need)
                gated=all(observed[k]["complete"]<=2 and observed[k]["no_fault"] for k in controls[:3])
                worse=observed["shuffled"]["complete"]<observed["learn"]["complete"]
                decisions.append(dict(**base,lessons=trained,standard=clear,controls=gated,
                   shuffled_worse=worse,qualified=trained and clear and gated and worse))
    for stem,rows in (("cards",lessons),("reading",panels),("visits",decisions)):
        if rows:
            report.output("proofread_"+stem+".csv",rows)


if __name__=="__main__":
    emit()
