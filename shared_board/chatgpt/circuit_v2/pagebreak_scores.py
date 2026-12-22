"""PAGEBREAK. Joint visit outcomes and ordered tests on matching restored histories."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pagebreak_run as run
from pagebreak_run import parent
import inkwell_scores as judge
from inkwell_scores import report,read,digest,key,task,signature


def compare(u,v,old,new):
    """One branch. Only changed starts can generate different menu proposals."""
    shared=bool(u and v)
    base=u or v
    phase=base["part"]
    a=u["receipt"] if u else {}
    b=v["receipt"] if v else {}
    hold=shared and all(u[k]==v[k] for k in ("doc","cursor")) and all(
        a[k]==b[k] for k in ("before","visible"))
    if hold:
        for col in ("initial","first","choice","levels","buttons","view","page","light","appeared",
                    "page_calls","opened","menu","menu_hits","raw","owner","loaded","exit_screen"):
            assert a[col]==b[col],col
        assert np.array_equal(old[:a["menu"]],new[:b["menu"]])
        if not a["view"] or not u["doc"]:
            assert u==v and np.array_equal(old,new)
    else:
        # Only the question after the intervening acknowledgement can start
        # from a different state. Count it but do not call it a matched reply.
        assert phase=="read"
    changed=int(bool(shared and u["text"]!=v["text"]))
    impact=int(hold and a["view"] and a["light"] and changed)
    assert not hold or not changed or a["view"]
    return dict(matched=int(hold),added=int(not u),absent=int(not v),
        different_history=int(shared and not hold),changed=changed,
        changed_after_view=impact,old=a.get("output",""),new=b.get("output",""),
        old_ticks=a.get("ticks",0),new_ticks=b.get("ticks",0),
        old_actual=a.get("applied",0),new_actual=b.get("applied",0),
        old_proposals=a.get("total_raw",0),new_proposals=b.get("total_raw",0),
        attempt=a.get("first",-1),now=b.get("first",-1),
        earlier=a.get("before",""),later=b.get("before",""))


def branch(record,tape,p):
    k=record["part"]
    d=record["draw"]
    r=record["receipt"]
    other=tape[key(1-d,"intro")]
    mine=tape[key(d,"intro")]
    who=task.author(p,mine["text"],mine["receipt"])
    peer=task.author(p,other["text"],other["receipt"])
    v=int(bool(who)) if k=="intro" else task.score(k,p,record["text"],r,who,peer)[0]
    return dict(valid=v,just=int(k=="write" and bool(who) and r["submitted"] and
                     record["text"].strip()==who),
        active=int(r["view"] and r["light"]),wrong=int(r["opened"]>=0 and r["opened"]!=task.EXPECT[k]),
        unsought=int(k=="quiet" and (r["total_raw"] or r["presses"])>0),
        mistakes=r["wrong"],stuck=r["down"],miss=r["misses"],attempts=r["total_raw"],
        contact=r["presses"],unordered=r["early"],twice=r["double"])


def tabulate(before,after,rows,passed):
    xs=[r for r in rows if r["condition"]=="own"]
    gains={}
    for k in ("write_own","read_own","success","rest","start","aside","write_strict","read_strict"):
        diffs=[v[k]-u[k] for u,v in zip(before,after,strict=True)]
        gains[k+"_gain"]=diffs.count(1)
        gains[k+"_loss"]=diffs.count(-1)
    # Look at new unsafe proposals individually. A previous mistake on
    # another request cannot be used to offset one of them.
    for k in ("wrong","unsought","stuck","mistakes","unordered","twice"):
        gains[k+"_rise"]=sum(max(r["post_"+k]-r["pre_"+k],0) for r in xs)
    for k in ("matched","changed","changed_after_view","different_history","absent","added",
              "pre_just","post_just","pre_attempts","post_attempts","pre_contact","post_contact"):
        gains[k]=sum(r[k] for r in xs)
    visible=sum(r["changed_after_view"] for r in xs if r["phase"]=="write" and
                  not r["pre_valid"] and r["post_valid"])
    safe=not any(n for k,n in gains.items() if k.endswith("_rise"))
    good=gains["write_own_gain"]>=2 and gains["success_gain"]>gains["success_loss"] and (
        not gains["write_own_loss"] and not gains["read_own_loss"] and safe and visible>0)
    return dict(**gains,same_start_repaired=visible,clean=int(safe),transfer=int(good),
        original=passed,qualified=int(good and passed and len(before)==24))


def gather(h,a,i,t,load):
    p=run.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    q=parent.folder(h,a,i)
    original=load(q/"settings.json")
    now=load(p/"settings.json")
    assert all(now[k]==v for k,v in original.items() if k!="files")
    meta=dict(actor=a,seed=i)
    totals=[[],[]]
    pairs=[]
    elements=[]
    hashes=[]
    for j in task.VISITS:
        path=p/("pair%d.json"%j)
        if not path.exists():
            break
        control,u=judge.extract(h,a,i,j,original,load,parent)
        ablation,v=judge.extract(h,a,i,j,now,load,run)
        hashes.append(digest(path))
        for n,z in enumerate((u,v)):
            _,x,y=judge.count(z,a,i,j)
            totals[n].extend(x)
            if n:pairs.extend(y)
        with np.load(q/path.with_suffix(".npz").name,allow_pickle=False) as old, \
             np.load(path.with_suffix(".npz"),allow_pickle=False) as new:
            for name in sorted(set(u)|set(v)):
                r=u.get(name)
                s=v.get(name)
                ref=r or s
                d=ref["draw"]
                info=compare(r,s,old[name] if r else None,new[name] if s else None)
                one=branch(r,u,task.row(j,d)) if r else {}
                two=branch(s,v,task.row(j,d)) if s else {}
                cols={k for k in one}|{k for k in two}
                elements.append(dict(**meta,j=j,draw=d,phase=ref["part"],condition=ref["condition"],
                     **info,**{"pre_"+k:one.get(k,0) for k in sorted(cols)},
                     **{"post_"+k:two.get(k,0) for k in sorted(cols)}))
    final=0
    if len(hashes)==12 and (p/"restart.json").exists():
        assert load(p/"restart.json")==dict(config=digest(p/"settings.json"),checks=hashes,restored=1)
        final=1
    t["effects"].extend(elements)
    for omit in (0,1):
        if len(hashes)<=omit:
            continue
        x,y,w,z=[[entry for entry in rows if entry["j"]>=omit] for rows in (*totals,pairs,elements)]
        assert [(s["j"],s["draw"]) for s in x]==[(s["j"],s["draw"]) for s in y]
        gate=judge.outcome(y,w)["passed"]
        res=tabulate(x,y,z,gate)
        t["changes"].append(dict(**meta,without_boundary=omit,restarted=final,total=len(x),
                        **res,passed=final*res["qualified"]))


def emit():
    judge.emit(run,"pagebreak")
    t=defaultdict(list)
    for i in task.SEEDS:
        for a in task.ACTORS:
            gather(report.DATA,a,i,t,lambda p:report.read(p.relative_to(report.DATA)))
    for k,values in t.items():
        for j in range(0,len(values),700):
            report.output("pagebreak_"+k+"_%02d.csv"%(j//700+1),values[j:j+700])
    print("PAGEBREAK",len(t["changes"]),len(t["effects"]))


if __name__=="__main__":
    emit()
