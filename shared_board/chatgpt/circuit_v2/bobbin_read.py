"""BOBBIN. Fresh-process tests with controlled intervention on one current."""
from pathlib import Path
import re,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bobbin_train as fit
from bobbin_train import old,torch,sha,save,read,c,u,ctl,wire
from bobbin_say import Talk,freeze
from brocade_read import legacy,restore_or_record,LIMIT

READOUT=("bobbin_say","bobbin_read","brocade_read","seafold_read","blueleaf_read","worldschool_read")


def evidence():
    return {k:sha(Path(__file__).with_name(k+".py"))for k in READOUT}


def alternate(row):
    original,other=row[2]
    text,n=re.subn(r"\b"+re.escape(original[0])+r"\b",other[0],row[1][c.TALE])
    assert n==1 and original[0]!=other[0]
    return text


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
    print("BOBBIN",i,arm,phase,"legacy",talker.clock.ticks,flush=True)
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
            changes=(u.MODES if name in ("familiar","values")else ("normal",))
            trials={}
            for mode in old.order(changes,back):
                turns={}
                branch=("holder","place",c.NEWS,c.TALE,c.CANCEL)if mode=="normal"else(c.TALE,)
                for what in old.order(branch,back):
                    lines=[z[1][what]for z in section]
                    twin=[alternate(z)for z in section]if mode=="switch"else None
                    record,p=talker.say(lines,history,mode,limit=LIMIT,alternate=twin)
                    turns[what]=record
                    if what==c.TALE:
                        turns["follow"]=talker.say([z[3]for z in section],p)[0]
                assert fit.fingerprint(history)==state
                trials[mode]=turns
            anchor=trials["normal"][c.TALE]
            if "sham"in trials:
                assert all(trials["normal"][k]==trials["sham"][k]for k in (c.TALE,"follow"))
                for trial in trials.values():
                    z=trial[c.TALE]
                    assert z["tape"]["start"]==anchor["tape"]["start"]
                    assert all(z[k]==anchor[k] for k in ("input","signals","bank"))
                assert trials["pulse"][c.TALE]["marker"]==anchor["marker"]
                assert trials["switch"][c.TALE]["drive"]!=anchor["drive"]
            logs[str(b)]=dict(before=intro,state=state,arms=trials)
        panels[name]=logs
        print("BOBBIN",i,arm,phase,name,talker.clock.ticks,round(time.monotonic()-t,2),flush=True)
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
    print("BOBBIN",i,arm,phase,wire.stamp(proof)[:16],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i,a=tag.split("/")
        run(home,out,int(i),a,sys.argv[3])
