"""Paired, continuous dialogue and pointing. No keyboard claim.

Only the examiner supplies the released direct character input. The
policy generates the answers, sees every screen and drives the cursor.
"""
from pathlib import Path
import argparse
import sys
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import checkpoint as ck
import contract as io
import world
from runtime import Context,Runner,first
import release
from evaluate import score,tally,median,summary,together
from interleave import transform
from move_fit import loaded


COLOURS="red blue green yellow orange purple pink brown black white".split()


def utter(net,ctx,scene,questions,max_chars=56):
    old=release.legacy()
    n=len(questions)
    rows=[old.dw.encode("Q: "+line+"\nA: ").tolist() for line in questions]
    length=max(map(len,rows))
    # Align at the beginning of the reply. Padding is an elapsed silent
    # clock tick. No reference answer is supplied to the model.
    ids=torch.tensor([[0]*(length-len(z))+z for z in rows],device=scene.kind.device)
    start=torch.tensor([length-len(z) for z in rows],device=ids.device)
    motion=torch.zeros_like(start)
    other=torch.zeros_like(start)
    def tick(state,character,on):
        obs=world.picture(scene,state.tick,state.body)
        out,after,_=net.tick(obs,state.live,character[:,None],on[:,None])
        cmd=io.propose(out,state.body)
        motion.add_(cmd.move.long())
        other.add_((cmd.buttons.any(1)|cmd.keys.any(1)|(cmd.wheel!=0)).long())
        return Context(after,io.apply(state.body,cmd),state.teacher,state.tick+1),out.text.argmax(-1)
    for j in range(length):
        ctx,pred=tick(ctx,ids[:,j],start<=j)
    alive=torch.ones_like(start,dtype=torch.bool)
    tokens=[]
    for j in range(max_chars):
        tokens.append(pred)
        keep=alive&(pred!=0)
        ctx,pred=tick(ctx,pred,alive)
        alive=keep
        if not bool(alive.any()):
            break
    answers=[]
    for row in torch.stack(tokens,1).cpu().tolist():
        answers.append(old.dw.decode(row[:row.index(0) if 0 in row else len(row)]))
    return ctx,answers,motion,other


def motions(net,ctx,scene):
    supplied=scene._replace(start=ctx.body.cursor)
    r=Runner(net,scene,"learned")
    ctx=Context(ctx.live,ctx.body,world.begin(ctx.body),torch.zeros_like(ctx.tick))
    r.setup(scene,ctx)
    tr=r.collect(128,False)
    return io.detach(r.ctx,True),score(supplied,tr)


@torch.no_grad()
def run(net,device,seed=840031):
    base=world.make(seed,[world.COLD,world.LATER]*32,device,"dev")
    scene=together([base,base])
    quiet=scene._replace(kind=torch.full_like(scene.kind,world.EMPTY))
    bare,reference=motions(net,first(net,base),base)
    initial=[COLOURS[(i%64)%10] for i in range(128)]
    last=[COLOURS[((i%64)+(3 if i<64 else 7))%10] for i in range(128)]
    ctx=first(net,quiet)
    ctx,reply1,moves,device1=utter(net,ctx,quiet,[f"My favourite colour is {w}." for w in initial])
    ctx,reply2,turn2,device2=utter(net,ctx,quiet,[f"No, my favourite colour is {w}." for w in last])
    ctx,motor=motions(net,ctx,scene)
    # Preserve the lane's actual light, cursor, held devices and gaze.
    # Only association voltages are exchanged or erased in these
    # controls, including the in-flight text key and slow contacts.
    empty=net.initial(128)
    swapped=ctx.live._replace(charges=transform(ctx.live.charges,lambda x:x.roll(64,0)),
                              contact=transform(ctx.live.contact,lambda x:x.roll(64,0)))
    erased=ctx.live._replace(charges=empty.charges,contact=empty.contact)
    questions=["What is my favourite colour?"]*128
    _,answer,m3,device3=utter(net,ctx,quiet,questions)
    _,swap,_,_=utter(net,ctx._replace(live=swapped),quiet,questions)
    _,wipe,_,_=utter(net,ctx._replace(live=erased),quiet,questions)
    moves=moves+turn2+m3
    device_all=device1+device2+device3
    expected=[f"Your favourite colour is {w}." for w in last]
    rows=[]
    for i,(a,b,z) in enumerate(zip(initial,last,motor)):
        clean=not (int(moves[i]) or int(device_all[i]) or z["before"] or z["raw_device"])
        told=reply1[i]==f"Okay, your favourite colour is {a}."
        corrected=reply2[i]==f"Okay, your favourite colour is {b}."
        recall=answer[i]==expected[i]
        hit=z["hit"] and z["hold"]<=1.
        ok=told and corrected and recall and hit and clean
        failure=next((k for k,v in [("telling",told),("correction",corrected),("motion",hit),
                       ("quiet",clean),("recall",recall)] if not v),None)
        rows.append(dict(i=i,original=a,new=b,reply1=reply1[i],reply2=reply2[i],
                    told=told,corrected=corrected,recall=recall,clean=clean,complete=ok,
                    language_moves=int(moves[i]),devices=int(device_all[i]),answer=answer[i],
                    on_swap=swap[i],swap_ok=swap[i]==expected[i-64],on_erase=wipe[i],
                    unknown=wipe[i]=="I don't know.",first_failure=failure,motor=z))
    def compact(r):
        return dict(hits=tally([x["hit"] for x in r]),hold=median([x["hold"] for x in r]),
            ordinary=tally([x["hit"] for x in r if not x["low"]]),
            faint=tally([x["hit"] for x in r if x["low"]]),
            before=sum(x["before"] for x in r))
    report={k:tally([r[k] for r in rows]) for k in ("told","corrected","recall","clean","complete","swap_ok","unknown")}
    report.update(pairs=tally([u["complete"] and v["complete"] for u,v in zip(rows[:64],rows[64:])]),
        before=compact(reference),after=compact(motor),unique_layouts=64,
        failures={k:sum(r["first_failure"]==k for r in rows) for k in ("telling","correction","motion","quiet","recall")})
    return dict(summary=report,rows=rows,reference=reference)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--ground",action="store_true")
    cli.add_argument("--scene",type=int,default=840031)
    args=cli.parse_args()
    net,d=loaded(args.checkpoint,args.device)
    if args.ground:
        from clocked import Grounded
        net=Grounded(d["config"]["seed"]).eval()
        net.load_state_dict(d["model"])
        net.core.refresh()
        net.to(args.device)
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    report=run(net,args.device,args.scene)
    ck.record(out/"visits.json",dict(sources=ck.source(),scene=args.scene,seed=d["config"]["seed"],ground=args.ground,
              checkpoint=ck.reference(ck.locate(args.checkpoint)),**report))
    print(report["summary"],flush=True)


if __name__=="__main__":
    main()
