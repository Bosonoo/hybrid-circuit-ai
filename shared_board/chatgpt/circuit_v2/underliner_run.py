"""UNDERLINER. Real occupations and objects share a teaching vocabulary for a single revision."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import underliner_cases as c
import underline_run as u
from underline_run import r,db,fore,cell,signature,digest,read,put

LOCK="62fa52b01d8f8838d6edf4d5516b5910af12c85bb3f1694caca5b8e36aa92b04"


def folder(h,a,i,k):
    return h/("v2underliner"+k+a+str(i))


def spec(original,s):
    assert c.lock()==LOCK
    assert read(s/"restart.json")==dict(verified=1,result=digest(s/"study.json"))
    return dict(**original,old_fit=digest(s/"restart.json"),revision=LOCK,changed=len(c.choose()),
              program=[digest(Path(__file__)),digest(Path(c.__file__))])


def both(natural,flipped):
    a=np.array(natural["exact"],dtype=bool).reshape(-1,12)
    b=np.array(flipped["exact"],dtype=bool).reshape(-1,12)
    assert a.shape==b.shape==(64,12)
    return (a.all(1)&b.all(1)).astype(int).tolist()


def decision(y,joint):
    z=joint["across"]
    rivals=[joint[m] for m in ("unchanged","within")]
    minimum=min(y[p]["across"][k] for p in c.NEW for k in c.old.c.PAIRKEYS)
    return int(sum(z)>=24 and sum(z)>=12+max(map(sum,rivals)) and minimum*5>=128*4
            and y["regular"]["across"]["both"]>=y["regular"]["unchanged"]["both"]-2)


def real(h,a,i,k,p,s,nets,pins,light,tiles,part,verify):
    parent=read(s/(part+"_restart.json"))
    assert parent==dict(checked=1,record=digest(s/(part+".json")))
    cases=db.study(db.capture(h,a,i,part),db.eyes(pins,light,tiles),pins)
    assert read(db.folder(h,a,i,k,part)/"result.json")["images"]==cases[-1]
    out=u.compare(nets,cases)
    assert out["unchanged"]==read(s/(part+".json"))["views"]["spell"]
    counts={k:z["joint"]["counts"]["all3"] for k,z in out.items()}
    ok=counts["across"]>=counts["unchanged"]-2
    result=read(p/"study.json")
    passed=int(ok and result["qualified"]) if part=="paper" else -1
    record=put(p/(part+".json"),dict(parent=parent,arms=out,passed=passed,source=digest(p/"study.json")),verify)
    if verify:
        put(p/(part+"_restart.json"),dict(record=record,verified=1))
    print(part,counts,passed,flush=True)


def run(h,a,i,k,phase,replay):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=folder(h,a,i,k)
    s=u.folder(h,a,i,k)
    original=read(s/"settings.json")
    assert original==u.config(read(r.folder(h,a,i,k)/"settings.json"),db.restart(u.revised.folder(h,a,i,k)))
    cfg=spec(original,s)
    ref=read(fore.folder(h,a,i,"open")/"settings.json")
    assert ref==fore.design(h,a,i,"open")
    assert original["inputs"]["sha256"]==ref["weights"]
    reader,port,light,tiles=fore.optic.writer(h,a,i,"open",ref)
    pins=cell.Pins(reader.net.embedding.weight,port)
    del reader
    p.mkdir(exist_ok=True)
    put(p/"settings.json",cfg,replay or phase!="fit")
    nets=dict(unchanged=r.restored(s,original,"spell"))
    for mode in c.ROUTES[1:] if i%2 else c.ROUTES[:0:-1]:
        root=p/mode
        if not replay and phase=="fit" and not (root/"spell.json").exists():
            root.mkdir(exist_ok=True)
            lessons=c.lesson(mode)
            bundle=r.prepare(pins,lessons)
            guide=u.tag_positions(lessons)
            assert u.correct(bundle[0],bundle[2],guide[0])
            u.train(root,cfg,"spell",bundle,guide)
            del bundle
        nets[mode]=r.restored(root,cfg,"spell")
    if phase!="fit":
        assert phase in db.DIAGNOSTICS
        assert read(p/"restart.json")==dict(verified=1,result=digest(p/"study.json"))
        with torch.inference_mode():
            real(h,a,i,k,p,s,nets,pins,light,tiles,phase,replay)
        return
    panels={}
    traces={}
    for panel in c.TESTS:
        cases=r.prepare(pins,c.build(panel))
        bits={k:r.results(model,cases,"signed") for k,model in nets.items()}
        if panel in c.old.PANELS:
            assert bits["unchanged"]==read(s/(panel+"_pairs.json"))["records"]["spell"]
        panels[panel]={k:u.totals(d) for k,d in bits.items()}
        traces[panel]=put(p/(panel+"_pairs.json"),dict(panel=panel,records=bits),replay)
        print(panel,[panels[panel][k]["both"] for k in c.ROUTES],flush=True)
    raw=[read(p/(panel+"_pairs.json"))["records"] for panel in c.NEW]
    joint={k:both(raw[0][k],raw[1][k]) for k in c.ROUTES}
    ok=decision(panels,joint)
    print("robust",[sum(joint[q]) for q in c.ROUTES],ok,flush=True)
    doc=put(p/"study.json",dict(cfg=signature(cfg),panels=panels,trace=traces,robust=joint,
             fits={k:digest(p/k/"spell.json") for k in c.ROUTES[1:]},qualified=ok),replay)
    if replay:
        put(p/"restart.json",dict(result=doc,verified=1))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5],"--restart" in sys.argv)
