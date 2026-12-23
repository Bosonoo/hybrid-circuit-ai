"""Locked CAESURA checkpoint test. Separate reverse process and exact choices."""
from pathlib import Path
import os
import sys
from time import monotonic
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twoends_cases as c
import twoends_cell as net
import caesura_run as prev
from caesura_run import read,save,digest,mass,inputs,choices


def source(mode):return mode if mode in ("pooled","gru")else "both"


def load(h,i,mode):
    arm=source(mode)
    home=prev.path_for(h,i,arm)
    fit=read(home/"fit.json")["proof"]
    history=read(home/"replay.json")["proof"]
    assert history==read(home/"exam.json")["proof"]
    model=net.make(i,mode)
    assert digest(home/"model.pt")==fit["weight"]
    assert fit["settings"]==prev.configure(i,prev.cell.make(i,arm),arm)
    assert fit["settings"]["state"]==model.state_count()
    assert fit["settings"]["params"]==prev.cell.count(model)
    model.load_state_dict(torch.load(home/"model.pt",map_location="cpu",weights_only=True),strict=True)
    assert mass(model)==fit["trained"]==history["model"]
    assert history["trained"]==digest(home/"fit.json")
    return model.eval(),history,digest(home/"replay.json")


def settings():
    return {s:digest(Path(__file__).with_name("twoends_"+s+".py"))for s in ("run","cases","cell")}


@torch.inference_mode()
def process(h,i,mode,phase,panels):
    start=monotonic()
    check=phase=="check"
    reverse=phase=="replay"
    model,hist,orig=load(h,i,mode)
    order=lambda xs:list(reversed(xs))if reverse else xs
    obj=dict(seed=i,arm=mode,source=source(mode),fit=hist["trained"],author=mass(model),scripts=settings(),
             original=orig,params=prev.cell.count(model),state=model.state_count(),held={},records={})
    out=h/f"v2twoends{i}"/mode
    for p in order(panels):
        raw,series,info=panels[p]
        if p in hist["records"]:assert info==hist["held"][p]
        obj["held"][p]=info
        obj["records"][p]={}
        for j in order(range(1 if check else 24)):
            x,n,y=inputs(raw,series[j])
            got=choices(model,x,n)
            if mode in ("normal","pooled","gru")and p in hist["records"]:
                old=hist["records"][p][str(j)]
                for k,z in got["reads"].items():
                    assert old["reads"][k]["answer"]==z["answer"]
                    assert old["reads"][k]["fingerprint"]==z["fingerprint"]
            if check:
                alt_x,alt_n,alt_y=inputs(raw,(*series[j][:2],y.roll(4,0)))
                assert torch.equal(x,alt_x)and not torch.equal(alt_y,y)
                assert got==choices(model,alt_x,alt_n)
                if mode not in ("gru","pooled"):
                    # Erasing all text must make each alternative identical.
                    v=model(x*0,n)
                    assert torch.equal(v,v[:1].expand_as(v))
            obj["records"][p][str(j)]=got
    assert mass(model)==obj["author"]
    if reverse:assert obj==read(out/"exam.json")["proof"]
    elapsed=monotonic()-start
    out.mkdir(parents=True,exist_ok=True)
    save(out/(phase+".json"),dict(proof=obj,elapsed=elapsed))
    print("verified",i,phase,mode,len(panels),round(elapsed,2),flush=True)


def main():
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    i=int(sys.argv[2])
    phase=sys.argv[3]
    assert i in (1,2,3)and phase in ("check","exam","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panels={p:prev.data(c.held(p))for p in c.ALL}
    for mode in c.MODES[::-1]if phase=="replay"else c.MODES:
        process(h,i,mode,phase,panels)


if __name__=="__main__":main()
