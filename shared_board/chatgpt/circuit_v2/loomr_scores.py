"""LOOMR paired replay checker. Keep previous LOOM tables intact."""
from pathlib import Path
import sys,os
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loomr as trial
import loom_scores as score
import loomr_counts as public
from loomr import torch,read,sha,base,case,digest,wire


def replay(t,src,out,i,c,net,s,original):
    root=trial.root(out,c)
    d=trial.folder(root,i,"joint")
    mask=read(src/f"v2seafoldcourse{i}"/"queries.json")["legal"]
    reference=score.verify_ordinary(src,i)
    obj,ref=trial.load(root,s,i)
    row,proof=score.authenticate(root,i,"normal",trial)
    pin=proof["pin"]
    assert pin["current"]==ref and pin["clock"]==reference["check"]
    assert pin["mask"]==score.freeze(torch.tensor(mask,dtype=torch.bool))
    final=read(d/"fit.json")
    pilot=read(d/"pre.json")
    cfg=final["config"]
    net0,opt0,cfg0=trial.new(s,i,"joint",c)
    assert cfg==cfg0 and base.restore(d,net0,opt0,cfg,100)==pilot["tape"][:100]
    assert all((k in cfg and cfg[k]==v)for k,v in original["config"].items())
    assert len(final["tape"])==len(original["tape"])==2048
    curve=[]
    for a,b in zip(original["tape"],final["tape"],strict=True):
        assert all(a[v]==b[v]for v in ("step","active","references","targets","digest"))
        y=trial.tags(c,i,b["step"])
        assert y.sum().item()==16 and digest(y)==b["signals"]
        curve.append(dict(seed=i,course=c,**{k:b[k]for k in ("step","digest","loss","grad","words",
                 "hush","decisions","active","targets","references","depth_loss","positive","depth","signals")}))
    t["curve"].extend(curve)
    t["lessons"].append(dict(seed=i,course=c,model=ref["net"],parent=cfg["base"],active=cfg["active"],
         code=wire.stamp(cfg["lesson_code"]),input_hash=base.case.old.digest([a["digest"]for a in curve]),
         pilot=pilot["elapsed"],seconds=final["seconds"],elapsed=final["elapsed"],labels=2048*36,
         start=ref["initial"],end=ref["last"],fit=ref["fit"],rng=cfg["label_rng"]))
    row.update(steps=cfg["steps"],replay=final["reload"],deck=cfg["sites"])
    t["runs"].append(dict(course=c,**row))
    t["prior"].extend(public.label(score.summarize_old(proof,i,"normal",mask,reference),c))
    t["items"].extend(public.label(score.summarize_new(proof,i,"normal",mask,s.ids),c))
    print(i,c,row["proof"][:16],flush=True)


def run(src,out):
    assert os.environ["CIRCUIT_V2_HOME"]==str(out)
    result=defaultdict(list)
    for i in (1,2,3):
        ready=[c for c in trial.LESSONS if (trial.root(out,c)/f"v2loom{i}"/"normal_repeat.json").is_file()]
        if not ready:continue
        net,s=base.setup(src,i)
        orig=read(base.folder(out,i,"joint")/"fit.json")
        for c in ready:replay(result,src,out,i,c,net,s,orig)
        del net,s
    assert result["runs"]
    result.update(public.grade(result))
    score.export(result,"loomr")
    public.test()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(Path(sys.argv[1]),Path(sys.argv[2]))
