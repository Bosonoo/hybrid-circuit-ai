"""Drive only an in-memory crosshair from fixed recorded light and body."""
import argparse
import hashlib
from pathlib import Path
import sys
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
import contract as io
from fit_mature import parent_check
from one_view_check import same
import shadow_world as w
import shadow_port as port
from tensor_clock import body
from trainer import now
from wall_clock import fingerprint


def edge(model,obs,state):
    y,after=model(obs,state)
    proposal=io.propose(y,body(obs))
    return after,y,proposal


def examine(model,scene,marker):
    # Both runs receive the recorded body, including after a proposed move.
    images=w.images(scene)
    initial=model.initial(1)
    second=model.initial(1)
    left=prior=None
    canvas=port.Drawing(scene.side/128.)
    stages=[]
    pairs=0
    max_diff=0.
    light=hashlib.sha256()
    for t in range(w.TICKS):
        reference=w.recording(scene,images,t,False)
        copy=w.recording(scene,images,t,True)
        a,left=port.observe(reference,left)
        b,prior=port.observe(copy,prior)
        pairs+=same(a,b)
        assert left==prior and torch.equal(a.cursor,scene.cursor)
        assert a.fresh.item()==(t==0 or scene.source(t)!=scene.source(t-1))
        assert abs(float(a.age)-(t-scene.source(t))*.02)<1.e-6
        light.update(a.pixels.numpy().tobytes())
        trial=edge(model,a,initial)
        alternate=edge(model,b,second)
        pairs+=same(trial,alternate)
        initial,y,attempt=trial
        second=alternate[0]
        gap=canvas.show(marker,a.cursor,attempt)
        max_diff=max(max_diff,gap)
        if gap>1.e-6:
            raise AssertionError("marker registration")
        assert isinstance(attempt,io.Command) and torch.isfinite(attempt.velocity).all()
        stages.append(dict(t=t,move=bool(attempt.move[0]),v=attempt.velocity[0].tolist(),
                keys=int((attempt.keys>0.).sum()),buttons=int((attempt.buttons>0.).sum()),
                wheel=int(attempt.wheel[0]),lens=initial.lens[0].tolist(),age=float(a.age),
                fresh=bool(a.fresh[0]),ghost=canvas.trail_pts[-1]))
    return dict(i=scene.index,layout=scene.layout,side=scene.side,arm=scene.arm,
           expected=scene.expected.tolist(),cursor=scene.cursor[0].tolist(),
           target=scene.target.tolist(),appear=scene.appear,trace=stages,paired=pairs,
           input=light.hexdigest(),applied=0,max_gap=max_diff,state=fingerprint(initial))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    marker=port.marker_method()
    model,archive=assembly.load(a.checkpoint,"cpu")
    stage=archive["config"]["stage"].removeprefix("rehearse_")
    assert stage in ("roundtrip","folio","greet")
    source=parent_check(a.checkpoint,stage+".json")
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    seed=model.core.seed
    assert seed==source["seed"]
    meta=dict(stage=stage,checkpoint=a.checkpoint,sha256=source["sha256"],seed=seed,origin=w.START,
         device="cpu",frames=w.TICKS,os_input=False,usd=0.,updates=0,capture=False,bridge=port.BRIDGE,
         cases=w.CONDITIONS,applied=0,recording="generated")
    ck.record(root/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    start=perf_counter()
    for block in range(3):
        rows=[]
        for scene in w.deck(block):
            rows.append(examine(model,scene,marker))
        ck.record(root/f"scenes_{block}.json",dict(rows=rows,block=block))
        print(stage,seed,w.SIZES[block],len(rows),round(perf_counter()-start,2),flush=True)
    ck.record(root/"shadow.json",dict(**meta,seconds=perf_counter()-start))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
