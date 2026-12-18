"""Read only the sealed-by-digest simulator pause of a development trial."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
from arrive import offset,confidence
from duet import D
from mid_test import Active,Arm,Pause,State,Talk,app
from open_story import Live,Return,Stitch,Focus,Timed,Loaded
from trainer import now
from visit_full import fp,read


@torch.no_grad()
def inspect(net,item,c,z):
    st=item["sim"].live
    e=offset(net,st)
    phase=st.slow.flatten(1)[:,D+5]
    regular=confidence(e,net.arrival)
    # Inert what-if, no changed state or emitted event.
    recovery=confidence(st.stitch[:,1:3],net.arrival)
    assert bool((st.pause.pending>.5).all()) and bool((st.stitch[:,:1]>.5).all())
    n=len(e)
    assert n==len(c["replies"]) and 4*n==len(z["rows"])
    rows=[]
    for i in range(n):
        yes,no=z["rows"][i],z["rows"][n+i]
        assert (yes["arm"],no["arm"])==("change","original")
        assert yes["layout"]==no["layout"]==i
        silent=all(t["ink"] is not None and not t["ink"]["down"] for t in (yes,no))
        heard=all(t["decision_ok"] and t["selected"] and t["prefix"] for t in (yes,no))
        factor=float(regular[i,0])
        r=dict(index=i,cut=c["replies"][i]["cut"],phase=float(phase[i]),
            plan=float(e[i].norm()),return_distance=float(st.stitch[i,1:3].norm()),
            factor=factor,alternate=float(recovery[i,0]),suppressed=factor<.65,
            decided=bool(heard),no_entry=silent,changed=yes["complete"],original=no["complete"],
            yes=yes["first"],no=no["first"])
        for prefix,t in (("edit",yes),("keep",no)):
            record=next((q for q in z["examples"] if q["id"]==t["id"]),None)
            if not record:
                continue
            hand=torch.tensor(record["xy"][-1])
            goal=torch.tensor(t["endpoint"])
            r[prefix+"_final_distance"]=float((hand-goal).norm())
            r[prefix+"_final_pressure"]=float(max(record["fingers"][-1]))
        rows.append(r)
    return rows


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    joined=ck.private(a.previous)
    m=json.loads((joined/"settings.json").read_bytes())
    assert m["task"]=="join" and m["mode"] in ("story","mural")
    assert not m["os_input"] and m["split"] in ("check","dev")
    before=ck.private(m["previous"])
    net,d=assembly.load(m["checkpoint"],"cpu")
    assert fp(m["checkpoint"])==m["digest"] and net.core.seed==m["seed"]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(previous=a.previous,seed=net.core.seed,checkpoint=m["checkpoint"],digest=m["digest"],
         style=m["style"],split=m["split"],origins=m["origins"],device="cpu",mode=m["mode"],
         weights=net.arrival.tolist(),os_input=False,updates=0,usd=0.)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    for origin in meta["origins"]:
        z=json.loads((joined/f"join_{origin}.json").read_bytes())
        c=json.loads((before/f"cut_{origin}.json").read_bytes())
        assert c["sha256"]==fp(c["snapshot"])==z["sha256"]
        assert z["previous"]==before.name and z["discrete"] and z["delta"]<=1.e-6
        safe=[State,Pause,Talk,Active,Arm,app.State,app.Board,app.Events,Live,Return,Stitch,Focus,Timed,Loaded]
        with torch.serialization.safe_globals(safe):
            s=read(c["snapshot"],"cpu")
        assert s["digest"]==meta["digest"] and s["origin"]==origin
        rows=inspect(net,s,c,z)
        matched=sum(r["decided"] and r["suppressed"]==r["no_entry"] for r in rows)
        ck.record(folder/f"inspection_{origin}.json",dict(origin=origin,snapshot=c["sha256"],
             n=len(rows),matched=matched,rows=rows))
        print(origin,matched,[(r["index"],round(r["plan"],3),round(r["factor"],4),
               r["no_entry"]) for r in rows],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--previous",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
