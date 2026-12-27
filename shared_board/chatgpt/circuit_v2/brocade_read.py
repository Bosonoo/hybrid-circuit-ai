"""BROCADE. Evaluate free choice and exact resumption in a new process, no device."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_train as fit
from brocade_train import old,torch,sha,save,read,c,u,ctl,wire
from brocade_say import Talk,freeze

READOUT=("brocade_say","brocade_read","seafold_read","blueleaf_read","worldschool_read")
LIMIT=128


def evidence():
    return {k:sha(Path(__file__).with_name(k+".py"))for k in READOUT}


def legacy(talker,home,i,back,watch):
    # Match the old 192-visit, 12-piece protocol. No output correction.
    known=home/f"v2blueleaf{i}"/"parent"
    ref,pair=[read(known/f"ordinary0_{key}.json")["proof"]for key in ("exam","repeat")]
    baseline=read(known/"ordinary0_answers.json")
    assert ref==pair and ref["whole"]==wire.PARENTS[i-1]
    assert ref["file"]==sha(known/"ordinary0_answers.json")and ref["history"]==wire.stamp(baseline)
    deck=old.case.old.dataset()
    assert old.case.old.digest(deck)==old.old.data.DECK
    book={}
    for j in old.order(range(16),back):
        if j%8==0:watch()
        examples=deck[12*j:12*j+12]
        state=None
        steps=[]
        answers=[]
        for k in range(len(examples[0]["turns"])):
            result,state=talker.say([row["turns"][k][0]for row in examples],state,limit=12)
            answers.append(old.old.decode(result["tape"],talker.lex.t,talker.allowed.cpu(),12))
            steps.append(result)
        marked=[old.old.judge(row,v)for row,v in zip(examples,zip(*answers,strict=True),strict=True)]
        book[str(j)]=dict(rows=marked,steps=steps)
    return dict(before=ref["summary"],history=ref["history"],after=old.old.totals(book),book=book)


def restore_or_record(d,state,back):
    p=d/"awaiting.pt"
    mark=p.with_suffix(".json")
    data=dict(state=fit.to_host(state))
    key=fit.digest(data)
    if not back and not p.exists():
        save(p,data)
        save(mark,dict(file=sha(p),hash=key))
    assert read(mark)==dict(file=sha(p),hash=key)
    entry=torch.load(p,map_location="cpu",weights_only=True)
    assert key==fit.digest(entry)
    if back:
        state=tuple(v.to("cuda")for v in entry["state"])
        assert fit.fingerprint(state)==fit.digest(data["state"])
    return state,key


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
    print("BROCADE",i,arm,phase,"legacy",talker.clock.ticks,flush=True)
    panels={}
    for name in old.order(c.PANELS,back):
        deck=c.exam(i,name)
        logs={}
        for b in old.order(range(0,len(deck),12),back):
            if b%24==0:watch()
            section=deck[b:b+12]
            # Apply each opening once. No examiner facts, question index or
            # answer is passed to the speaking transition.
            intro=[]
            history=None
            for lines in zip(*(z[0]for z in section),strict=True):
                trace,history=talker.say(list(lines),history)
                intro.append(trace)
            state=fit.fingerprint(history)
            if name=="updates"and b==0:
                history,resume=restore_or_record(d,history,back)
            order=("holder","place",c.NEWS,c.TALE,c.CANCEL)
            interventions=("normal",)
            if name in ("familiar","values"):
                interventions+=("cut","exchange","sham","first")
            trials={}
            for mode in old.order(interventions,back):
                turns={}
                for what in old.order(order,back):
                    lines=[z[1][what]for z in section]
                    record,p=talker.say(lines,history,mode,limit=LIMIT)
                    turns[what]=record
                    if what==c.TALE:
                        # All consequences of the generated story are live.
                        # The follow-up has its own unmodified current.
                        turns["follow"]=talker.say([z[3]for z in section],p)[0]
                assert fit.fingerprint(history)==state
                trials[mode]=turns
            if "sham"in trials:
                assert trials["normal"]==trials["sham"]
                if arm=="detached":assert trials["normal"]==trials["cut"]
                for k in order:
                    for trial in trials.values():
                        z=trial[k]
                        anchor=trials["normal"][k]
                        assert z["tape"]["start"]==anchor["tape"]["start"]
                        assert z["input"]==anchor["input"]and z["bank"]==anchor["bank"]
            logs[str(b)]=dict(before=intro,state=state,arms=trials)
        panels[name]=logs
        print("BROCADE",i,arm,phase,name,talker.clock.ticks,round(time.monotonic()-t,2),flush=True)
    for key,batch in panels["goal"].items():
        matched=panels["familiar"][key]
        assert matched["before"]==batch["before"]and matched["state"]==batch["state"]
        for mode in ("holder","place",c.NEWS,c.CANCEL):
            assert batch["arms"]["normal"][mode]==matched["arms"]["normal"][mode]
    assert before==fit.fingerprint(net.state_dict())
    proof=dict(pin=pin,panels=panels,legacy=previous,saved=resume,weights=before,ticks=talker.clock.ticks)
    if back:assert read(d/"exam.json")["proof"]==proof
    watch()
    save(target,dict(proof=proof,stamp=wire.stamp(proof),seconds=time.monotonic()-t,
                     peak=torch.cuda.max_memory_allocated(),max_temp=max(temps)))
    print("BROCADE",i,arm,phase,wire.stamp(proof)[:16],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i,a=tag.split("/")
        run(home,out,int(i),a,sys.argv[3])
