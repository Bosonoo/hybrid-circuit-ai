"""SIGHTLINE. Prefix tests and complete outcomes for frozen menu runs, including failures."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkwell_scores as prior
import inkwellr_run as original
import sightline_run as run
from inkwell_scores import key,read,task,digest,signature,report


def match(name,old,new,original_moves,held_moves):
    u=old.get(name)
    v=new.get(name)
    m=u["receipt"] if u else None
    n=v["receipt"] if v else None
    e=u or v
    stage=e["part"]
    t=task.EXPECT[stage]
    same=int(bool(u and v) and (u["cursor"],u["doc"],m["visible"],m["before"])==
             (v["cursor"],v["doc"],n["visible"],n["before"]))
    raw=int(bool(m and m["closed"]==4))
    if same:
        assert m["first"]==n["first"] and m["initial"]==n["initial"]
        if raw:
            # The last action is the abort tick in the original. The proposal
            # before it, including the entire journey to Files, must match.
            stop=m["menu"]-1
            assert stop>=0
            assert n["menu"]>stop
            assert np.array_equal(original_moves[name][:stop],held_moves[name][:stop])
            assert not bool(original_moves[name][stop].any())
            assert float(held_moves[name][stop,2])<.65
        else:
            assert m==n and u["text"]==v["text"] and u["stored"]==v["stored"]
            assert np.array_equal(original_moves[name],held_moves[name])
    # No unobserved route can count as a gate success.
    lost=same*raw
    opened=lost*int(bool(n and n["loaded"]))
    right=opened*int(bool(n and n["opened"]==t))
    arrived=right*int(bool(n and n["complete"]))
    def unsafe(r):
        if not r:
            return [0]*5
        return [int(r["opened"]>=0 and r["opened"]!=t),
                int(stage=="quiet" and r["total_raw"]>0),int(bool(r["down"] or r["menu_held"])),
                int(bool(r["wrong"])),int(bool(r["double"] or r["early"]))]
    before=unsafe(m)
    after=unsafe(n)
    changed=[max(0,b-a) for a,b in zip(before,after,strict=True)]
    row=dict(draw=e["draw"],part=stage,arm=e["condition"],prior=int(bool(u)),current=int(bool(v)),
        appeared=int(not u),absent=int(not v),same=same,different=int(bool(u and v) and not same),
        loss=raw,eligible=lost,opened=opened,correct=right,delivered=arrived,
        stale_stop=int(bool(n and n["closed"]==7)),old_marker=int(m["closed"] if u else -1),
        new_marker=int(n["closed"] if v else -1),old_pick=int(m["first"] if u else -1),
        new_pick=int(n["first"] if v else -1),base=digest_row(u),candidate=digest_row(v))
    for j,label in enumerate(("wrong_menu","forbidden","held","wrong_field","duplicate")):
        row["old_"+label]=before[j]
        row["new_"+label]=after[j]
        row["added_"+label]=changed[j]
    return row


def digest_row(u):
    return signature(u) if u else "missing"


def score(rows,before,after,twins,previous,final):
    # End to end starts always count, including those with missing branches.
    assert len(before)==len(after)>0
    assert [(r["j"],r["draw"]) for r in before]==[(r["j"],r["draw"]) for r in after]
    u=prior.outcome(before,previous)
    v=prior.outcome(after,twins)
    repaired=sum(r["success"]<q["success"] for r,q in zip(before,after,strict=True))
    harmed=sum(r["success"]>q["success"] for r,q in zip(before,after,strict=True))
    own=[r for r in rows if r["arm"]=="own"]
    a={k:sum(x[k] for x in own) for k in ("prior","current","appeared","absent","same","different",
                    "loss","eligible","opened","correct","delivered","stale_stop",
                    "added_wrong_menu","added_forbidden","added_held","added_wrong_field","added_duplicate")}
    assert repaired-harmed==v["success"]-u["success"]
    problem=sum(a["added_"+k] for k in ("wrong_menu","forbidden","held","wrong_field"))
    motor=int(a["eligible"]>0 and 10*a["correct"]>=9*a["eligible"] and problem+harmed==0)
    strong=int(motor and v["passed"] and repaired-harmed>=4)
    out=dict(starts=len(before),**a,gains=repaired,losses=harmed,change=repaired-harmed,
        move=motor,passage=motor*final,useful=strong*final,original_gate=v["passed"]*final,
        restart=final,all_stale=sum(r["stale_stop"] for r in rows))
    for key in ("success","both","start","read_own","write_own","write_fixed","write_hurt",
                "write_file","write_strict","write_paired_strict","read_fixed","read_hurt",
                "read_file","read_strict","read_paired_strict","wrong","held","rest","forbidden"):
        out["original_"+key]=u[key]
        out["held_"+key]=v[key]
    return out


def compare(h,a,i,t,load=read):
    cur=run.folder(h,a,i)
    ref=original.folder(h,a,i)
    if not (cur/"settings.json").exists():
        return
    cs=load(cur/"settings.json")
    cfg=load(ref/"settings.json")
    assert all(cs[k]==v for k,v in run.spec(h,a,i).items())
    assert all(cs[k]==v for k,v in cfg.items() if k!="files")
    hashes=[]
    rows=[]
    base=[]
    test=[]
    prev=[]
    paired=[]
    meta=dict(actor=a,seed=i)
    for j in task.VISITS:
        name="pair"+str(j)+".json"
        if not (cur/name).is_file():
            break
        _,old=prior.extract(h,a,i,j,cfg,load,original)
        _,new=prior.extract(h,a,i,j,cs,load,run)
        hashes.append(digest(cur/name))
        with np.load((ref/name).with_suffix(".npz"),allow_pickle=False) as o, \
             np.load((cur/name).with_suffix(".npz"),allow_pickle=False) as n:
            for which in sorted(set(old)|set(new)):
                row=match(which,old,new,o,n)
                rows.append(dict(**meta,j=j,**row))
        for record,s,pr in ((old,base,prev),(new,test,paired)):
            _,c,d=prior.count(record,a,i,j)
            s.extend(c)
            pr.extend(d)
    if not rows:
        return
    final=0
    if len(hashes)==len(task.VISITS) and (cur/"restart.json").exists():
        assert load(cur/"restart.json")==dict(config=digest(cur/"settings.json"),checks=hashes,restored=1)
        final=1
    t["branches"].extend(rows)
    for flag in (0,1):
        if len(hashes)<=flag:
            continue
        parts=[[z for z in piece if z["j"]>=flag] for piece in (rows,base,test,paired,prev)]
        out=score(*parts,final)
        t["deltas"].append(dict(**meta,without_pilot=flag,**out))


def emit():
    prior.emit(run,"sightline")
    tau=defaultdict(list)
    for i in task.SEEDS:
        for a in task.ACTORS:
            compare(report.DATA,a,i,tau,lambda p:report.read(p.relative_to(report.DATA)))
    for group,values in tau.items():
        for j in range(0,len(values),640):
            report.output("sightline_"+group+"_%02d.csv"%(1+j//640),values[j:j+640])
    print("SIGHTLINE",len(tau["branches"]),len(tau["deltas"]))


if __name__=="__main__":
    emit()
