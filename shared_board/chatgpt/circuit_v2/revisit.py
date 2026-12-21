"""REVISIT. Examiner-only reconstructions of a writer's first decision. No teacher actions."""
from pathlib import Path
import argparse
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inkwell_run as base
import inkwellr_run as changed
import inkwell_scores as metrics
import inkwell_cases as task
from inkwell_run import (fingerprint,restore_state,scene,Reading,read,store,signature,digest,
                       picture,trace)
from marginalia_cell import FEATURES,project
from keyway_cell import line,locate
from doorway_cell import THRESHOLD,doors
from afterimage_cell import covered,advance,aim,unlit,MAXAGE

KINDS={"original":base,"effect":changed}
PARTS=("write","read")
FILES=("revisit","inkwell_scores","afterimage_cell","inkwellr_cell","inkwell_cell",
       "marginalia_cell","inkwell_cases","keyway_cell","doorway_cell","bookplate_cell")


def folder(h,a,i,k):
    return h/("v2revisit"+k+a+str(i))


def settings(h,a,i,k):
    m=KINDS[k]
    source=m.folder(h,a,i)
    cfg=read(source/"settings.json")
    assert all(cfg[n]==value for n,value in m.spec(h,a,i).items())
    parents=[digest(source/("pair"+str(j)+".json")) for j in task.VISITS]
    restart=read(source/"restart.json")
    assert restart==dict(checks=parents,config=digest(source/"settings.json"),restored=1)
    return dict(actor=a,seed=i,version=k,source=digest(source/"settings.json"),body=cfg["model"],
            restored=digest(source/"restart.json"),deck=task.lock(),limit=MAXAGE,
            software=str(torch.__version__),code={n:digest(Path(__file__).with_name(n+".py")) for n in FILES})


def voltage(actor,x,stamp):
    if hasattr(actor,"slope"):
        return float(changed_level(actor,x,stamp))
    return float(project(x,actor.pins)[0])


def changed_level(actor,x,stamp):
    from inkwellr_cell import level
    return level(x,actor.pins,actor.slope,stamp)[0][0]


def rendered(bank,row,payload):
    k=payload["part"]
    r=Reading(bank,scene(row,k),row[k],payload["doc"],cursor=payload["cursor"])
    assert picture(r.frame())==payload["receipt"]["visible"]
    return r


def look(actor,world,page,rec):
    # Recover the decision without access to the file or log text.
    assert fingerprint(page)==rec["before"]
    rgb=world.frame()
    entry=actor.ready(page)
    predicted=actor.take(rgb,entry)
    assert predicted.first==rec["first"] and predicted.light.tolist()==rec["initial"]
    visible=line(actor.w,rgb,68)
    q=bytes((visible+32).astype(np.uint8)).decode("ascii")
    x,_=actor.net.writer.proposed(page.language[:-2],[q])
    mark=float(page.language[-1][0][1]) if hasattr(actor,"slope") else 1.
    estimate=voltage(actor,x,mark)
    assert estimate==rec["initial"][3]
    ok=rec["initial"][:3]
    allow=int(max(ok)>=THRESHOLD and ok.index(max(ok))!=2)
    ask=int(estimate>0)*allow
    assert ask==int(rec["first"]==3)
    assert fingerprint(page)==rec["before"]
    return x,mark,estimate,allow,ask


def compare(actor,pairs):
    outcomes=[]
    for d in task.SAMPLES:
        x,v,w,allow,ask=pairs[d]
        peer,other,_,_,_=pairs[1-d]
        assert torch.equal(x[:,:2],peer[:,:2])
        a=voltage(actor,torch.cat((x[:,:2],peer[:,2:]),1),v)
        b=voltage(actor,torch.cat((peer[:,:2],x[:,2:]),1),v)
        c=voltage(actor,x,other)
        assert b==w
        outcomes.append(dict(draw=d,mark=v,gate=w,swapped=a,sham=b,foreign_mark=c,
             active=allow,ask=ask,would=allow*int(a>0),same=allow*int(b>0),mark_only=allow*int(c>0),
             **dict(zip(FEATURES,x[0].tolist(),strict=True))))
    return outcomes


def menu(actor,env,m,raw):
    assert m["closed"]==4 and trace(raw)==m["moved"]
    s=unlit()
    for t in range(m["menu"]):
        decision=m["first"] if t<m["appeared"] else m["choice"]
        frame=env.frame()
        sight=locate(frame)
        s=advance(frame,sight,s)
        if sight is None or aim(actor.w,frame,decision) is None:
            plain=env.render()
            held=covered(frame,s)
            want=aim(actor.w,plain,decision)
            recovered=aim(actor.w,held,decision)
            y,x=round(env.y),round(env.x)
            diff=frame!=plain
            diff[y-4:y+5,x-4:x+5]=False
            assert not diff.any()
            rect=doors(actor.w,frame)
            return dict(first_tick=t+1,menu_ticks=m["menu"],observed=int(sight is not None),
               geometry=int(rect is not None),lost=int(want is None),cursor_free=int(want is not None),
               cached=int(recovered is not None),same_target=int(want is not None and
                      recovered is not None and np.array_equal(want,recovered)),
               dx=int(want[0]-x) if want is not None else 0,dy=int(want[1]-y) if want is not None else 0)
        env.step(raw[t])
    raise AssertionError("missing menu failure")


def summarize(t):
    decisions=t["choices"]
    pairs=t["matches"]
    losses=t["menu"]
    active=[x for x in pairs if x["part"]=="write"]
    n=sum(x["switch"] for x in active)
    below=sum(x["lower"] for x in active)
    bound=sum(x["lower_bound"] for x in active)
    optics=sum(x["cursor_free"] for x in losses)
    return dict(examined=len(decisions),distinct=len(pairs),switches=n,lower=below,
          sham=sum(x["ask"]!=x["same"] for x in decisions),conservative=bound,
          menu=len(losses),visible=optics,stored=sum(x["same_target"] for x in losses),
          passed=int(n>=4 and below*4>=3*n and bound>=2))


def scored(ten,o):
    assert len(o)==len(ten)==2
    selected=sum(r["ask"] for r in o)
    switch=int(selected==1 and all(r["would"]!=r["ask"] for r in o))
    index=o[1]["ask"]
    strong=int(switch and o[index]["peak"]<o[1-index]["peak"])
    signed=sum(y["actual"]-y["unaided"] for y in ten)
    # With one permitted view, the other assignment's unseen success
    # is credited in full. This gives an upper bound for that assignment.
    gain=.5*(sum(y["actual"] for y in ten)-ten[index]["unaided"]-1) if selected==1 else 0.
    return dict(selected=selected,switch=switch,lower=strong,net=signed,lower_bound=gain,
               strict=sum(y["strict"] for y in ten),direct=sum(y["unaided"] for y in ten),
               actual=sum(y["actual"] for y in ten),viewed=sum(y["visible"] for y in ten))


def audit(h,a,i,k,cfg):
    m=KINDS[k]
    p=m.folder(h,a,i)
    source=read(p/"settings.json")
    confirm,(actor,_),bank=m.construct(h,a,i)
    assert confirm==source
    result=dict(choices=[],matches=[],menu=[],absent=[])
    for j in task.VISITS:
        rec,tape=metrics.extract(h,a,i,j,source,read,m)
        _,marks,_=metrics.count(tape,a,i,j)
        path=p/("pair"+str(j)+".npz")
        with np.load(path,allow_pickle=False) as log:
            for tag,r in tape.items():
                if r["condition"]!="own" or r["receipt"]["closed"]!=4:
                    continue
                d=r["draw"]
                err=menu(actor,rendered(bank,task.row(j,d),r),r["receipt"],log[tag])
                result["menu"].append(dict(j=j,draw=d,part=r["part"],**err))
        for part,stem in (("write","start"),("read","aside")):
            keys=[metrics.key(d,part) for d in task.SAMPLES]
            if not all(u in tape for u in keys):
                result["absent"].append(dict(j=j,part=part,count=sum(u not in tape for u in keys)))
                continue
            seen=[]
            values=[]
            for d,key in enumerate(keys):
                path=p/(stem+str(j)+"_"+str(d)+".pt")
                assert digest(path)==rec["checkpoints"][path.stem]
                page,xy=restore_state(path)
                task_row=task.row(j,d)
                entry=tape[key]
                assert list(xy)==entry["cursor"]
                seen.append(look(actor,rendered(bank,task_row,entry),page,entry["receipt"]))
                mark=marks[d]
                values.append(dict(visible=mark[part+"_file"],actual=mark[part+"_own"],
                              unaided=mark[part+"_deny"],strict=mark[part+"_strict"],
                              blank=mark[part+"_blank"],restored=mark[part+"_fresh"],
                              exact_name=mark[part+"_own_name"],swap=mark[part+"_transfer"],
                              origin=mark["start"],same_pair=mark["different"]))
            outcomes=compare(actor,seen)
            result["matches"].append(dict(j=j,part=part,**scored(values,outcomes)))
            for left,right in zip(outcomes,values,strict=True):
                result["choices"].append(dict(j=j,part=part,**left,**right))
    return dict(settings=signature(cfg),totals=summarize(result),**result)


@torch.inference_mode()
def run(h,a,i,k):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=settings(h,a,i,k)
    p=folder(h,a,i,k)
    p.mkdir(exist_ok=True)
    result=audit(h,a,i,k,cfg)
    for name,doc in (("settings",cfg),("result",result)):
        file=p/(name+".json")
        if not file.exists():
            store(file,doc)
        assert read(file)==doc
    print(a,i,k,result["totals"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=task.ACTORS)
    cli.add_argument("i",type=int,choices=task.SEEDS)
    cli.add_argument("k",choices=KINDS)
    run(**vars(cli.parse_args()))
