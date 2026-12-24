"""SOURCEVIEWR. Frozen branch replay, unchanged observation and output rules."""
from pathlib import Path
import sys
from time import monotonic
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sourceviewr_fit import c,w,data,home,scripts
from sourceview_run import desk,test,restore,files as old_files


def files():
    return {**old_files(),**scripts(),"sourceviewr_run":w.digest(Path(__file__))}


def load(h,i):
    root=home(h,i)
    proof=w.read(root/"fit.json")["proof"]
    assert proof==w.read(root/"repeat.json")["proof"]and proof["spec"]["script"]==scripts()
    assert proof["spec"]["seed"]==i
    kit={}
    for k,info in proof["arms"].items():
        n=c.make(i,k)
        assert w.flat(n)==info["before"]and n.count==info["params"]
        w.load_flat(root/(k+".f32"),n,n.count,info["after"])
        kit[k]=n.eval().requires_grad_(False)
    return kit,dict(learned=w.digest(root/"fit.json"),repeat=w.digest(root/"repeat.json"),
              columns=proof["spec"]["columns"])


def matched(old,new):
    # The teaching change can only affect source and need, then page
    # spelling. Check continued agreement of all unaltered observations.
    assert old["draft"]==new["draft"]and old["rows"].keys()==new["rows"].keys()
    for key,row in new["rows"].items():
        original=old["rows"][key]
        for col in ("current","before","visible","heard","start","confidence"):
            assert row[col]==original[col]
        for path in ("report","free"):
            assert row["replies"][path]==original["replies"][path]


@torch.no_grad()
def run(h,i,panel,phase):
    data.check(h)
    t=monotonic()
    assert panel in desk.trials.SERIES and phase in ("exam","replay")
    kit,config=load(h,i)
    net,pair,layout=desk.retrieve(h,i,"keep")
    from seafold_read import freeze
    assert freeze(net.clock.net.interaction.cols)==config["columns"]
    atlas,pin=desk.desk.surface.atlas(h)
    tasks=desk.trials.panels(panel)
    src=desk.place(h,i,"keep")/panel
    proof=w.read(src/"exam.json")["proof"]
    assert proof==w.read(src/"replay.json")["proof"]and layout["policy"]==proof["policy"]
    assert proof["files"]==desk.scripts()and proof["atlas"]==pin and proof["desk"]==w.stamp(tasks)
    initial=h/f"v2sourceview{i}"/panel
    previous=w.read(initial/"exam.json")["proof"]
    assert previous==w.read(initial/"replay.json")["proof"]
    assert previous["code"]==old_files()and previous["policy"]==layout["policy"]
    reverse=phase=="replay"
    values=list(range(4))[::-1]if reverse else list(range(4))
    draft={j:restore(net,atlas,layout["face"],tasks[j],src,proof,j)for j in values}
    out=home(h,i)/panel
    out.mkdir(exist_ok=True)
    info=dict(seed=i,panel=panel,parents=config,policy=layout["policy"],code=files(),control=w.digest(initial/"exam.json"),
          source=w.digest(src/"exam.json"),recheck=w.digest(src/"replay.json"),cases={})
    for j in values:
        data.free(h)
        result=test(net,kit,pair,atlas,layout,j,draft,tasks[j],reverse)
        p=out/("case%d.json"%j)
        assert previous["cases"][str(j)]==w.digest(initial/p.name)
        matched(w.read(initial/p.name),result)
        if reverse or p.exists():assert w.read(p)==result
        else:w.write(p,result)
        info["cases"][str(j)]=w.digest(p)
        print("SOURCEVIEWR",i,panel,phase,j,len(result["rows"]),round(monotonic()-t,1),flush=True)
    info["ticks"]=net.clock.ticks
    if reverse:assert info==w.read(out/"exam.json")["proof"]
    file=out/(phase+".json")
    if file.exists():assert w.read(file)["proof"]==info
    else:w.write(file,dict(proof=info,seconds=monotonic()-t))
    print("Verified",i,panel,phase,w.stamp(info),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
