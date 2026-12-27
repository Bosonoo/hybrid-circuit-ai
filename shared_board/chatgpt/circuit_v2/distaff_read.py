"""DISTAFF. Evaluate the same order and vocabulary tests free of teacher input."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import distaff_train as fit
from distaff_train import (old,torch,sha,save,read,c,u,ctl,wire,p)
from patchwork_read import dialogue
import storyfork_cases as test
from distaff_say import Talk,freeze
from brocade_read import legacy,restore_or_record,LIMIT

READOUT=("distaff_read","distaff_say","distaff_cell","storyfork_cases","patchwork_read","patchwork_counts","changeover_counts","bobbin_say",
         "brocade_read","seafold_read","blueleaf_read","worldschool_read")


def evidence():
    return {k:sha(Path(__file__).with_name(k+".py"))for k in READOUT}


def branches(talker,i,b,history,back,watch):
    # All the questions use the original post-account state. Keep both the
    # unassisted story and what happens to the other item after that story.
    group=test.deck(i)[b:b+12]
    deny,_=talker.say([x[4]for x in group],history)
    replies={}
    for panel in old.order(test.PANELS,back):
        watch()
        probe={}
        for n in old.order(range(3),back):
            answer,after=talker.say([x[3][panel][n]for x in group],history)
            later,_=talker.say([x[5]for x in group],after)
            probe[str(n)]=[answer,later]
        replies[panel]=probe
    return dict(no=deny,free=replies)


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
    talker=Talk(net,lex,s,arm)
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
    print("DISTAFF",i,arm,phase,"legacy and dialogue",talker.clock.ticks,flush=True)
    panels={}
    probes={}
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
            if name=="familiar":
                assert all(z[0][0]==trial[0]for z,trial in zip(section,test.deck(i)[b:b+12],strict=True))
                probes[str(b)]=branches(talker,i,b,history,back,watch)
            assert fit.fingerprint(history)==state
            logs[str(b)]=dict(before=intro,state=state,arms=dict(normal=turns))
        panels[name]=logs
        print("DISTAFF",i,arm,phase,name,talker.clock.ticks,round(time.monotonic()-t,2),flush=True)
    for key,batch in panels["goal"].items():
        matched=panels["familiar"][key]
        assert matched["before"]==batch["before"]and matched["state"]==batch["state"]
        for mode in ("holder","place",c.NEWS,c.CANCEL):
            assert batch["arms"]["normal"][mode]==matched["arms"]["normal"][mode]
    assert before==fit.fingerprint(net.state_dict())
    proof=dict(pin=pin,panels=panels,legacy=previous,saved=resume,weights=before,
               prompts=prompts,probes=probes,ticks=talker.clock.ticks)
    if back:assert read(d/"exam.json")["proof"]==proof
    watch()
    save(target,dict(proof=proof,stamp=wire.stamp(proof),seconds=time.monotonic()-t,
                     peak=torch.cuda.max_memory_allocated(),max_temp=max(temps)))
    print("DISTAFF",i,arm,phase,wire.stamp(proof)[:16],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i,a=tag.split("/")
        run(home,out,int(i),a,sys.argv[3])
