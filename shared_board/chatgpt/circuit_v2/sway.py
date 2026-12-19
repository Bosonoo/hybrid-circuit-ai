"""Passive raw proposals on the original 80-stream PENPAL correction batch."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import contract as io
import penpal as study
from penpal import ui,ck,assembly,now,take,grader
from runtime import copy
from visit_full import fp


EXTRA=("enable","vx","vy","strength","left","right","middle","up","down",
       "click","wheel","hand","proof","permit","pending","seek","fresh","age","keyboard")
SELECT=("moved","pressed","raw","begin","stop","read","page","active","position","stale")
SITE=214


def readouts(body,obs,output,live):
    command=io.propose(output,body)
    speed=io.limited(io.speed(output.drives))
    strength=live.retina.strength
    channels=(output.drives[:,4:5],speed,strength,output.pressure,command.buttons.amax(1),command.wheel,
              command.move,live.arm.proof,live.arm.permit,live.pause.pending,live.pause.seek,
              obs.fresh,obs.age,command.keys.amax(1))
    result=torch.cat([q.reshape(len(speed),-1) for q in channels],1)
    assert result.shape==(len(speed),len(EXTRA))
    return result


class Logged(ui.Roll):
    def tick(self,obs,state):
        output,live,packet=self.net.tick(obs,state)
        self.logs=readouts(self.state.body,obs,output,live)
        return output,live,packet

    def step(self):
        after,trace=ui.step(self,self.pad,self.screen,self.state)
        copy(self.state,after)
        return torch.cat((trace,self.logs),1)

    def read(self,screen,start):
        copy(self.screen,screen)
        copy(self.state,start)
        tape=screen.frame.new_empty(ui.TICKS,len(screen.font),len(ui.EVENTS)+len(EXTRA))
        for j in range(ui.TICKS):
            if self.graph is None:
                row=self.step()
            else:
                self.graph.replay()
                row=self.tape
            tape[j].copy_(row)
        return io.detach(self.state,True),tape.transpose(0,1).contiguous()


def detect(tape,ids):
    k=len(ui.EVENTS)
    whole=tape[:,:,:k]
    cols=[ui.EVENTS.index(x) for x in SELECT]
    rows=torch.cat((tape[:,:,k:],whole[:,:,cols]),2).cpu()
    mapped=dict(zip(EXTRA+SELECT,rows.unbind(2),strict=True))
    assert torch.equal(mapped["hand"],mapped["moved"])
    assert torch.equal(torch.maximum(mapped["click"],mapped["wheel"].abs()),mapped["pressed"])
    assert torch.equal(mapped["keyboard"],mapped["raw"])
    index=ids.index(SITE)
    events=[]
    for i,t in (mapped["hand"]+mapped["pressed"]).nonzero().tolist():
        events.append(dict(index=ids[i],tick=t,values=rows[i,t].tolist()))
    return dict(events=events,site=rows[index].tolist(),enable=float(mapped["enable"].max()),
                pressure=float(rows[:,:,4:7].amax()),peak=float(mapped["strength"].max()))


def replay(net,pad,seed,mode,loop):
    palette=ui.palette(pad)
    deck=study.subjects()
    reference=ck.private(f"v2penpal{seed}greet")
    history=json.loads((reference/(mode+".json")).read_bytes())
    selected=next(z for z in study.blocks(pad.device) if SITE in z.tolist())
    ids=selected.tolist()
    assert len(ids)==80
    before=None
    results=[]
    for j in range(2):
        prompts,goals=zip(*(row["turns"][j] for row in deck),strict=True)
        page=ui.sheet(pad,list(prompts),study.ORIGIN+2017*j,mode,palette)
        layout={k:study.hash_tensor(getattr(page,k)) for k in page._fields}
        assert history["assignment"][j]==layout
        screen=take(page,selected)
        start=ui.begin(net,screen,before)
        if loop is None:
            loop=Logged(net,pad,screen)
        after,trace=loop.read(screen,start)
        rows=grader.measure(pad,mode,j,trace[:,:,:len(ui.EVENTS)].contiguous(),[goals[i] for i in ids],
                    [prompts[i] for i in ids],after,screen.when.tolist())
        for i,r in zip(ids,rows,strict=True):
            r["i"]=i
            assert r==history["turns"][j][i],(seed,i,j,[k for k in r if r[k]!=history["turns"][j][i][k]])
        data=detect(trace,ids)
        results.append(dict(mode=mode,turn=j,ids=ids,matched=len(rows),light=history["light"][j],
                  frame=screen.reveal.tolist(),**data))
        print(seed,mode,j,len(rows),data["events"],flush=True)
        before=after
    return results,loop


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    start=time.perf_counter()
    seed=a.seed
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    path=f"v2greet{seed}/deploy.pt"
    prior=study.parent_check(path,"greet.json")
    assert prior["seed"]==seed and prior["sha256"]==fp(path)
    cfg=json.loads((ck.private(f"v2penpal{seed}greet")/"penpal.json").read_bytes())
    assert cfg["device"]==a.device and cfg["sha256"]==prior["sha256"]
    ck.record(root/"settings.json",dict(at=now(),sources=ck.source(),seed=seed,device=a.device,
             checkpoint=path,sha256=prior["sha256"],updates=0,os_input=False,usd=0.))
    net,_=assembly.load(path,a.device)
    pad=study.Pad(a.device)
    loop=None
    rows=[]
    for arm in ("clean","late_wrong"):
        items,loop=replay(net,pad,seed,arm,loop)
        rows.extend(items)
    ck.record(root/"sway.json",dict(seed=seed,index=SITE,fields=EXTRA+SELECT,ticks=ui.TICKS,
          rows=rows,seconds=time.perf_counter()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--name",required=True)
    run(parser.parse_args())
