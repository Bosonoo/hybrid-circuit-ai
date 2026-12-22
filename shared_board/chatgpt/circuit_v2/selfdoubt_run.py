"""SELFDOUBT. Restore the writer and change contacts for examination only."""
import sys
import argparse
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flydesk_run as src
import flydesk_cell as c
import flydesk_scores as exam
from flydesk_run import task,digest,read,store,signature,fingerprint
from notepad_desk import scene,picture,Reading
from selfdoubt_cases import CHANGES,PHASES,summarize,outcome

CODE=("selfdoubt_cases","selfdoubt_run","flydesk_run","flydesk_scores","flydesk_cell","flyleaf_cell",
      "flyleafr_cell","byheart_cell","inkwell_run","marginalia_cell","notepad_desk")


def folder(h,a,i):
    return h/f"v2selfdoubt{a}{i}"


def config(h,a,i,get):
    p=src.folder(h,a,i)
    end=get(p/"restart.json")
    checks=[digest(p/f"pair{j}.json") for j in task.VISITS]
    assert end==dict(config=digest(p/"settings.json"),checks=checks,restored=1)
    return dict(actor=a,seed=i,source=end["config"],restart=digest(p/"restart.json"),
                checks=checks,panels=list(PHASES),swaps=list(CHANGES),cases=task.lock(),
                code={k:digest(Path(__file__).with_name(k+".py")) for k in CODE})


def restore(p,j,d,phase,x,actor,tiles):
    # No action is sent. Read the same pixels from the first simulated frame.
    k="start" if phase=="write" else "aside"
    old,cursor=src.restore_state(p/f"{k}{j}_{d}.pt")
    m=x["receipt"]
    assert fingerprint(old)==m["before"]
    row=task.row(j,d)
    world=Reading(tiles,scene(row,phase),row[phase],x["doc"],cursor=cursor)
    frame=world.frame()
    assert picture(frame)==m["visible"]
    current=actor.ready(old)
    _,next_=actor.move(frame,current)
    assert next_.first==m["first"] and list(next_.light.tolist())==m["initial"]
    desk=actor.desk
    writer=desk.net.writer
    symbols=c.line(desk.w,frame,68)
    text=bytes((symbols+32).astype(np.uint8)).decode("ascii")
    assert text==row[phase]
    body=old.language[:-2]
    record=old.language[-1][0]
    obs,stage=writer.proposed(body,[text])
    prob=stage[0].double().masked_fill(~writer.port.mask,-torch.inf).softmax(-1)
    assert obs.shape==(1,7) and abs(float(prob.max()-obs[0,2]))<1.e-12
    # Use the same private forecast. Leave durable memory and circulation untouched.
    initial=m["initial"]
    seen=bool(initial[5])
    active=bool(seen and initial[9]>0)
    info=dict(peak=float(obs[0,2]),margin=float(obs[0,3]),stop=float(obs[0,4]),
              mass=float(obs[0,5]),entropy=float(obs[0,6]),mark=int(seen),active=int(active),
              pressure=float(initial[3]),mismatch=float(1.-initial[7]),held=float(initial[8]))
    packet=None
    if active:
        word,n=c.preview(writer,stage)
        z=c.comparison.signature(desk.net.ions,[word])
        bank=record[c.BANK].numpy()[None].copy()
        vals,sim=c.comparison.current(obs.numpy(),bank,z,desk.current)
        assert n==initial[9] and abs(vals[0]-initial[3])<=1.e-5 and abs(sim[0]-initial[7])<=1.e-5
        info["mismatch"]=float(1-sim[0])
        u=desk.stale.drive(desk.port.encode(symbols))
        held=max(float(record[c.CHARGE]),u)
        assert abs(held-initial[8])<=1.e-5
        packet=dict(x=obs.numpy(),v=bank,z=z,w=desk.current,held=held)
    assert fingerprint(old)==m["before"]
    return info,packet


def intervene(own,other,arm):
    assert arm in CHANGES
    x=own["x"].copy()
    if arm in ("distribution","both"):
        # Voltages from the visible request stay at home on every branch.
        x[:,2:]=other["x"][:,2:]
    bank=(other if arm in ("agreement","both","memory") else own)["v"]
    z=(other if arm in ("agreement","both","forecast") else own)["z"]
    v,_=c.comparison.current(x,bank,z,own["w"])
    return int(c.update.permission(v,[own["held"]])[0])


def match(p,j,phase,data,scoring,actor,tiles):
    result=[]
    packets=[]
    for d in task.SAMPLES:
        score=scoring[d]
        assert score["draw"]==d
        val=dict(j=j,phase=phase,draw=d,start=score["start"],aside=score["aside"],
                 different=score["different"],exists=score[phase+"_cases"],
                 request=score[phase+"_proposed"],strict=score[phase+"_strict"],
                 own=score[phase+"_own"],deny=score[phase+"_deny"],forced=score[phase+"_forced"])
        assert val["own"]==outcome(val,val["request"])
        if val["exists"]:
            x=data[exam.key(d,phase)]
            m=x["receipt"]
            chosen=data[exam.key(d,phase,"forced" if val["request"] else "deny")]["receipt"]
            assert (m["output"],m["moved"])==(chosen["output"],chosen["moved"])
            info,packet=restore(p,j,d,phase,x,actor,tiles)
        else:
            info=dict(peak=-1.,margin=-1.,stop=-1.,mass=-1.,entropy=-1.,mark=0,active=0,
                      pressure=0.,mismatch=-1.,held=0.)
            packet=None
        result.append(dict(**val,**info))
        packets.append(packet)
    for d,y in enumerate(result):
        original=packets[d]
        other=packets[1-d]
        if original is not None and other is not None:
            assert np.array_equal(original["x"][:,:2],other["x"][:,:2])
        for arm in CHANGES:
            y[arm]=intervene(original,other or original,arm) if original is not None else y["request"]
        assert y["sham"]==y["request"]
    return result


@torch.inference_mode()
def run(h,a,i,restart=False):
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=src.folder(h,a,i)
    q=folder(h,a,i)
    cfg=config(h,a,i,read)
    back,actors,tiles=src.construct(h,a,i)
    assert back==read(p/"settings.json")
    rows=[]
    for j in task.VISITS:
        doc,data=exam.extract(h,a,i,j,back,read)
        _,scoring,_=exam.count(data,a,i,j)
        for phase in PHASES:
            rows.extend(match(p,j,phase,data,scoring,actors[0],tiles))
    result=dict(config=signature(cfg),items=rows,**summarize(rows))
    q.mkdir(exist_ok=True)
    for file,record in (("settings",cfg),("result",result)):
        dest=q/(file+".json")
        if not dest.exists():
            assert not restart
            store(dest,record)
        assert read(dest)==record
    if restart:
        dest=q/"restart.json"
        proof=dict(settings=digest(q/"settings.json"),result=digest(q/"result.json"),record=signature(result))
        if not dest.is_file():
            store(dest,proof)
        assert read(dest)==proof
    print(a,i,restart,[(x["phase"],x["arm"],x["eligible_pairs"],x["contrast"],x["changed"],x["loss10"])
           for x in result["summary"] if x["subset"] and x["arm"] in ("distribution","agreement")])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("a",choices=task.ACTORS)
    parser.add_argument("i",type=int,choices=task.SEEDS)
    parser.add_argument("--restart",action="store_true")
    run(**vars(parser.parse_args()))
