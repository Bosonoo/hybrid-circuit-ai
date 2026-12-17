"""R3TURNR. Teacher replies only when asked. Records include missing continuations."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from settle_world import N,DECKS,SALT,CUES,TRIALS,Packet,make,check,LAGS
from ponder_cell import fingerprint
from settle_cell import (CODE,Settled,TAGS,OUT,ARMS,WAIT,select,recover,numeric,record,beat,
                         think,checksum,actual,displacement,taps)
from turn_core import ASK
from mep_fit import store


def run(net,task):
    n=len(task.truth)
    x=task.prompts
    index=torch.arange(n)
    output=torch.full((n,len(TRIALS),12),-1,dtype=torch.long)
    probs=torch.zeros(n,len(TRIALS),4)
    def hear(state,ids,label):
        j=CUES.index(label)
        return net.observe(Packet(*(z[ids,j:j+1] for z in x)),state)

    def do(episode,st,ids):
        k=TRIALS.index(episode)
        final,response,chance=record(net,st)
        output[ids,k]=response
        probs[ids,k]=chance
        return final,response[:,0]

    intro=net.observe(task.background)
    initial=hear(intro,index,"first")
    # Offline observation only, never used by the learner or teacher.
    probe=initial
    signal=[]
    for step in range(9):
        x0=taps(probe,net.output(probe))
        goal=actual(x0)
        pred=displacement(net,x0,net.arm,net.beta)
        signal.append((goal,pred))
        probe=beat(probe)
    t,u=(torch.stack(x,1) for x in zip(*signal,strict=True))
    target=t[:,-1:]-t
    effect=torch.stack((target.abs().mean(-1),u.abs().mean(-1),
                        (target-u).square().mean(-1)),-1)
    stage=beat(initial)
    # Interrupt a travelling pulse one step in. A physical answer
    # before this boundary is charged separately by the grader.
    saved=recover(stage)
    key=fingerprint(numeric(saved))
    offset=net(initial).action
    reference=think(hear(stage,index,"replace"),2)
    do("replace",hear(stage,index,"replace"),index)
    resumed=recover(saved)
    assert key==fingerprint(numeric(resumed))
    again=think(hear(resumed,index,"replace"),2)
    assert all(torch.equal(a,b) for a,b in zip(numeric(reference),numeric(again),strict=True))
    do("absent",hear(resumed,index,"absent"),index)
    do("direct",hear(intro,index,"direct"),index)

    final,action=do("request",initial,index)
    # The actual teacher only sees the learner's request. If it never
    # asked, all follow-ups are unavailable, and jointly fail.
    wants=action==ASK
    before_noise=torch.full_like(offset,-1)
    delays=torch.full((n,len(LAGS),12),-1,dtype=torch.long)
    if wants.any():
        who=index[wants]
        fork=select(final,wants)
        original=fingerprint(numeric(fork))
        do("left",hear(fork,who,"left"),who)
        do("right",hear(recover(fork),who,"right"),who)
        # Same right reply, varied quiet interval, no other change.
        delays[who,0]=output[who,TRIALS.index("right")]
        for index_lag,gap in enumerate(LAGS[1:],1):
            st=hear(think(recover(fork),gap),who,"right")
            delays[who,index_lag]=record(net,st)[1]
        # Same identifying information after 32 silent ticks, then a
        # supposed distraction before the second pulse has settled.
        pending=hear(think(recover(fork),32),who,"right")
        before_noise[who]=net(pending).action
        retracted=hear(beat(pending),who,"noise")
        do("noise",retracted,who)
        # Redundant evidence cannot identify a unique picture. The
        # teacher gives a different noun only after a second request.
        other=hear(recover(fork),who,"repeat")
        rest,asked=do("repeat",other,who)
        keep=asked==ASK
        if keep.any():
            ids=who[keep]
            do("reply",hear(select(rest,keep),ids,"left"),ids)
        assert fingerprint(numeric(fork))==original
    assert fingerprint(numeric(saved))==key
    return output,probs,key,torch.stack((offset,before_noise),-1),delays,effect


@torch.inference_mode()
def exam(tag):
    started=int(time.time())
    models={a:Settled(tag,a) for a in ARMS}
    def signature():
        return {k:checksum(net) for k,net in models.items()}
    before=signature()
    panels=[]
    for salt in SALT:
        for style in DECKS:
            w=make(salt,style)
            data={}
            for a,net in models.items():
                v,p,key,early,delays,eff=run(net,w)
                assert torch.isfinite(p).all()
                data[a]=dict(decisions=v.tolist(),confidence=(p*100000).round().int().tolist(),
                             snapshot=key,early=early.tolist(),delays=delays.tolist(),
                             effect=(eff*100000).round().int().tolist())
            panels.append(dict(salt=salt,style=style,inputs=w.proof(),outputs=data))
            print(tag,salt,style,int(time.time())-started,flush=True)
    assert signature()==before
    state=sum(z.numel()*z.element_size() for z in numeric(models["future"].initial(1)))
    counts={a:dict(parameters=sum(t.numel() for t in m.parameters()),
                  buffers=sum(t.numel() for t in m.buffers())) for a,m in models.items()}
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,started=started,ended=int(time.time()),
               weights=before,panels=panels,bytes=state,size=counts))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    check()
    for t in p.parse_args().jobs:
        exam(t)
