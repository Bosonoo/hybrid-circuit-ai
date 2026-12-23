"""TOWLINER shares TOWLINE's model, optimizer and exact replay."""
import sys,time,os
from pathlib import Path
from shutil import disk_usage
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from towline_run import make,fit,exam,prefix,cell,save,read,digest,stamp,STEPS,BATCH
import towliner_cases as c

LOCK="b53efed389904989716f52a80ac5a2b15e4de799a26a3f4175df6f7247c3b705"
ALPHA="1ff6f04a7a8f2320c016fd2508f616b2bf5faebc78e36e9613065933d2f58f29"


def config(i,meta):
    assert meta["held"]==LOCK and meta["vocab"]==ALPHA and meta["width"]==131
    return dict(seed=i,trial=c.c.SEED+i,software=torch.__version__,batch=BATCH,
        steps=STEPS,rate=.02,clip=1,arcs=cell.DRAWS,
        sources={k:digest(Path(__file__).with_name(k+".py")) for k in
          ("towliner_cases","towliner_run","towline_run","towline_cases","towline_cell",
           "incharacter_lesson","incharacter_cases","towpath_run")},**meta)


def work(h,i,phase):
    assert i in (1,2,3)and phase in ("check","fit","replay")
    assert disk_usage(h).free>15*2**30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    info,arrays=c.data(i)
    cfg=config(i,info)
    before,orig,other,y,x,test=[torch.from_numpy(v)for v in arrays]
    if phase=="check":
        assert test.shape==(11,24,4,3)and orig.shape==(2160,8,131)
        for a in c.ARMS:
            net=make(i,a,131)
            prefix(net,orig)
            print(i,a,cell.count(net),net.size,cfg["width"])
        return
    root=h/("v2towliner"+str(i))
    root.mkdir(exist_ok=True)
    sig=save(root/"settings.json",cfg)
    log={}
    for a in c.ARMS:
        net=make(i,a,131)
        f=root/(a+".npz")
        p=root/(a+".json")
        step=other if a=="mispaired" else (before if a=="original" else orig)
        prefix(net,step)
        if phase=="fit" and not p.is_file():
            init=stamp(net)
            trace,elapsed=fit(net,step,y)
            model=stamp(net)
            t=time.perf_counter()
            result=exam(net,x)
            cost=time.perf_counter()-t
            with f.open("xb")as fd:
                np.savez(fd,**{k:w.detach().numpy()for k,w in net.state_dict().items()})
            save(p,dict(settings=sig,initial=init,model=model,updates=trace,training=elapsed,exam=cost,
                        storage=net.size,parameters=cell.count(net),packet=digest(f),answers=result))
        d=read(p)
        assert sig==d["settings"] and digest(f)==d["packet"]
        if phase=="replay":
            with np.load(f,allow_pickle=False)as m:
                net.load_state_dict({k:torch.from_numpy(m[k])for k in m.files},strict=True)
            assert stamp(net)==d["model"]and exam(net,x)==d["answers"]
        log[a]=digest(p)
        print(i,phase,a,round(d["training"],2),d["model"][:10],flush=True)
    main=save(root/"result.json",log)
    if phase=="replay":
        save(root/"restart.json",dict(settings=sig,result=main))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    for seed in sys.argv[3:]:
        work(h,int(seed),sys.argv[2])
