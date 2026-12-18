"""Numeric peak ties and early motion on displayed sample. Diagnostic only."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import caution_world as data
from caution_test import Monitor
import checkpoint as ck
import contract as io
import paper_window as w
from trainer import now
from visit_full import fp
from page import header


def measure(net,device,gray=False):
    pad=data.Variant(device)
    scene,lines=data.letters(pad,"dev",0,16)
    if gray:
        scene=scene._replace(sample=scene.sample.mean(1,keepdim=True).expand(-1,3).clone())
    state=w.initial(net,scene)
    output=[]
    for tick in range(12):
        obs,frame,permit=pad.observe(scene,state)
        voltage,live,packet=net.tick(obs,state.live)
        command=io.propose(voltage,state.body)
        assert not (command.keys.any() or command.buttons.any() or command.wheel.any())
        peaks=live.retina.peaks
        xy=peaks[:,:,:2]
        report=packet.optical
        scores=peaks[:,:,2]
        hi=scores[:,:1]
        valid=hi>.001
        tied=((scores-hi).abs()<1.e-6)&valid
        distance=(xy[:,:,None]-xy[:,None]).abs().amax(-1)
        allpairs=(tied[:,:,None]&tied[:,None,:]&(distance>12.)).any((1,2))
        v=command.velocity
        a=torch.cat((header(obs.pixels)[:,None],obs.fresh[:,None],live.retina.centre,xy[:,0],
                     valid,hi,tied.sum(1,keepdim=True),report[:,23:24],allpairs[:,None],
                     voltage.drives[:,4:5],command.move[:,None],v),1)
        output.append(a)
        # No responses were emitted. This is the very same static page
        # state update as paper_window.advance for a non-typing interval.
        state=state._replace(live=live,t=state.t+1,previous=frame)
    return torch.stack(output).cpu()


def captured(net):
    pad=data.Variant("cuda")
    scene,_=data.letters(pad,"dev",0,16)
    monitor=Monitor(net,pad,scene)
    _,tape=monitor.run(scene,w.initial(net,scene),56)
    return tape[:,:,w.FIELDS.index("motion")].T.cpu()


def summary(tr):
    live=(tr[:,:,0]>.5)&(tr[:,:,1]>.5)&(tr[:,:,6]>.5)
    first=live.int().argmax(0)
    who=torch.arange(len(first))[live.any(0)]
    initial=tr[first[who],who]
    moving=tr[:,:,12]>.5
    return dict(pages=tr.shape[1],n=len(who),early=int(moving.any(0).sum()),moves=int(moving.sum()),
              opponent=int((initial[:,9]>.5).sum()),any_pair=int((initial[:,10]>.5).sum()),
              peak_x=initial[:,4].tolist(),peak_y=initial[:,5].tolist(),
              ties=initial[:,8].int().tolist(),peak_voltage=float(tr[:,:,11].max()))


@torch.no_grad()
def run(a):
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    cpu,d=assembly.load(a.checkpoint,"cpu")
    driver,_=assembly.load(a.checkpoint,"cuda")
    info=dict(seed=cpu.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),device="both",
              stage=d["config"]["stage"],origin=data.BANKS["dev"],os_input=False,usd=0)
    ck.record(root/"settings.json",dict(**info,at=now(),sources=ck.source()))
    traces={}
    for name,net,device in (("cpu",cpu,"cpu"),("gpu",driver,"cuda")):
        for changed in (False,True):
            key=name+("_gray" if changed else "")
            traces[key]=measure(net,device,changed)
            print(key,summary(traces[key]),flush=True)
    left=traces["cpu"]
    right=traces["gpu"]
    cap=captured(driver)
    checks=dict(max_centre=float((left[:,:,2:4]-right[:,:,2:4]).abs().max()),
        rival_difference=int(((left[:,:,9]-right[:,:,9]).abs()>.05).sum()),
        first_peak_difference=int(((left[:,:,4:6]-right[:,:,4:6]).abs().amax(-1)>.5).sum()),
        move_difference=int((left[:,:,12]!=right[:,:,12]).sum()),
        cuda_capture_difference=int((right[:,:,12]!=cap[:12]).sum()),
        captured_motion=int(cap.any(0).sum()))
    print(checks,flush=True)
    ck.record(root/"wide_chip.json",dict(**info,checks=checks,
             summary={k:summary(t) for k,t in traces.items()},
             fields="header fresh x y first_x first_y valid peak ties rival any_pair gate move dx dy",
             signals={k:t.tolist() for k,t in traces.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
