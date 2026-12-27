"""PATCHWORK. Evaluate the same order and vocabulary tests free of teacher input."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_train as fit
from patchwork_train import (old,torch,sha,save,read,c,u,ctl,wire,p)
from patchwork_counts import ORDER,context,SHORTER
from bobbin_say import Talk,freeze
from brocade_read import legacy,restore_or_record,LIMIT

READOUT=("patchwork_read","patchwork_counts","changeover_counts","bobbin_say",
         "brocade_read","seafold_read","blueleaf_read","worldschool_read")


def evidence():
    return {k:sha(Path(__file__).with_name(k+".py"))for k in READOUT}


def dialogue(talker,i,watch,back):
    samples={}
    for name,deck in old.order(tuple(p.test(i).items()),back):
        log={}
        for j in old.order(range(0,len(deck),12),back):
            if j%48==0:watch()
            trial=deck[j:j+12]
            lines=[r[1]for r in trial]
            table={}
            for position in old.order(ORDER,back):
                ctx=[context(i,m,position)for m in range(j,j+12)]
                memory=None
                if position!="cold":
                    table[position+"_start"],memory=talker.say([r[0]for r in ctx],limit=SHORTER)
                before=fit.fingerprint(memory)if memory is not None else None
                reply,state=talker.say(lines,memory,limit=SHORTER)
                table[position]=reply
                if position=="account":
                    # An independent control from exactly the same account.
                    question=[r[1]for r in ctx]
                    table["direct"]=talker.say(question,memory,limit=SHORTER)[0]
                    table["later"]=talker.say(question,state,limit=SHORTER)[0]
                if memory is not None:assert fit.fingerprint(memory)==before
            log[str(j)]=table
        samples[name]=log
    return samples


@torch.no_grad()
def run(home,out,i,arm,phase):
    assert phase in ("exam","repeat")
    back=phase=="repeat"
    t=time.monotonic()
    d=fit.place(home,i,arm)
    temps=[]
    def watch():
        temps.append(fit.guard(home,t))
    watch()
    net,lex,s,receipt=fit.ready(home,out,i,arm)
    talker=Talk(net,lex,s,fit.PORT)
    pin=dict(arm=arm,seed=i,engine=str(torch.__version__),model=receipt,code=evidence(),
             clock=talker.clock.proof,mask=freeze(talker.allowed),limit=LIMIT)
    target=d/(phase+".json")
    before=fit.fingerprint(net.state_dict())
    if target.exists():
        assert read(target)["proof"]["pin"]==pin
        if back:assert read(target)["proof"]==read(d/"exam.json")["proof"]
        return
    previous=legacy(talker,home,i,back,watch)
    prompts=dialogue(talker,i,watch,back)
    print("PATCHWORK",i,arm,phase,"legacy and dialogue",talker.clock.ticks,flush=True)
    panels={}
    for name in old.order(c.PANELS,back):
        deck=c.exam(i,name)
        logs={}
        for b in old.order(range(0,len(deck),12),back):
            if b%24==0:watch()
            section=deck[b:b+12]
            intro=[]
            history=None
            for lines in zip(*(z[0]for z in section),strict=True):
                trace,history=talker.say(list(lines),history)
                intro.append(trace)
            state=fit.fingerprint(history)
            if name=="updates"and b==0:
                history,resume=restore_or_record(d,history,back)
            turns={}
            for what in old.order(("holder","place",c.NEWS,c.TALE,c.CANCEL),back):
                record,next_state=talker.say([z[1][what]for z in section],history)
                turns[what]=record
                if what==c.TALE:
                    turns["follow"]=talker.say([z[3]for z in section],next_state)[0]
            assert fit.fingerprint(history)==state
            logs[str(b)]=dict(before=intro,state=state,arms=dict(normal=turns))
        panels[name]=logs
        print("PATCHWORK",i,arm,phase,name,talker.clock.ticks,round(time.monotonic()-t,2),flush=True)
    for key,batch in panels["goal"].items():
        matched=panels["familiar"][key]
        assert matched["before"]==batch["before"]and matched["state"]==batch["state"]
        for mode in ("holder","place",c.NEWS,c.CANCEL):
            assert batch["arms"]["normal"][mode]==matched["arms"]["normal"][mode]
    assert before==fit.fingerprint(net.state_dict())
    proof=dict(pin=pin,panels=panels,legacy=previous,saved=resume,weights=before,
               prompts=prompts,ticks=talker.clock.ticks)
    if back:assert read(d/"exam.json")["proof"]==proof
    watch()
    save(target,dict(proof=proof,stamp=wire.stamp(proof),seconds=time.monotonic()-t,
                     peak=torch.cuda.max_memory_allocated(),max_temp=max(temps)))
    print("PATCHWORK",i,arm,phase,wire.stamp(proof)[:16],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i,a=tag.split("/")
        run(home,out,int(i),a,sys.argv[3])
