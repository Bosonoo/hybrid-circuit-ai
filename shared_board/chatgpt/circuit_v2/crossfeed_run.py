"""Examine one authenticated Held copy per start. Disconnect only the new drive."""
from pathlib import Path
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import distaff_read as study
import distaff_say as control
from distaff_read import (fit,torch,old,sha,save,read,c,wire,test,Talk)
from loom_counts import rows

MODES=control.MODES


def place(h,i):
    assert i in (1,2,3)and h==h.resolve()and h.is_dir()
    d=h/"v2crossfeed27"/("held"+str(i))
    assert d==d.resolve()and not any((k/".git").exists()for k in (d,*d.parents))
    return d


def prior(h,i):
    x=fit.place(h,i,"held")
    run,=[z for z in rows("runs","distaff")if (z["seed"],z["arm"])==(i,"held")]
    a,b=[read(x/(q+".json"))for q in ("exam","repeat")]
    z=a["proof"]
    assert z==b["proof"]and wire.stamp(z)==run["exam"]==a["stamp"]==b["stamp"]
    assert run["model"]==z["weights"]and run["replay"]==sha(x/"repeat.json")
    assert z["pin"]["code"]==study.evidence()
    return z,dict(exam=a["stamp"],actor=z["weights"],dataset=c.pin(test.deck(i)),
                  scripts=c.pin((sha(Path(__file__)),study.evidence(),fit.code())),seed=i)


def verify_change(before,after,kind):
    assert all(after[k]==before[k]for k in ("base","intent","level","input","signals","bank"))
    assert before["tape"]["start"]==after["tape"]["start"]
    if kind in ("normal","sham"):assert before==after
    if kind=="opening":assert before["drive"]==after["drive"]and before["marker"]==after["marker"]
    if kind=="erase":assert after["base"]==after["drive"]
    assert after["ongoing"]==after["base"if kind=="opening"else "drive"]


def compare(talker,history,group,kind,baseline,reverse,watch):
    def give(lines,donor):
        alt=donor if kind=="exchange"else None
        return talker.say(lines,history,kind,alternate=alt)
    cancel=[x[4]for x in group]
    # Match the three Hint alternatives for the refusal controls as well.
    alt=[x[3]["hint"][(j//4+1)%3]+s[len(x[3]["hint"][j//4]):]
         for j,(x,s)in enumerate(zip(group,cancel,strict=True))]
    for j,(x,s)in enumerate(zip(group,cancel,strict=True)):assert s.startswith(x[3]["hint"][j//4])
    deny,_=give(cancel,alt)
    verify_change(baseline["no"],deny,kind)
    table={}
    for panel in old.order(test.PANELS,reverse):
        watch()
        replies={}
        for n in old.order(range(3),reverse):
            raw=[x[3][panel][n]for x in group]
            donor=[x[3][panel][(n+1)%3]for x in group]
            body,following=give(raw,donor)
            after,_=talker.say([x[5]for x in group],following)
            expected,later=baseline["free"][panel][str(n)]
            verify_change(expected,body,kind)
            if kind in ("normal","sham"):assert after==later
            replies[str(n)]=[body,after]
        table[panel]=replies
    return dict(free=table,no=deny)


@torch.no_grad()
def run(h,out,i,phase):
    t=time.monotonic()
    assert phase in ("exam","repeat")
    d=place(h,i)
    d.mkdir(parents=True,exist_ok=True)
    earlier,key=prior(h,i)
    later=phase=="repeat"
    dest=d/(phase+".json")
    if dest.exists():
        q=read(dest)
        assert q["proof"]["key"]==key and wire.stamp(q["proof"])==q["hash"]
        if later:assert q["proof"]==read(d/"exam.json")["proof"]
        return
    heat=[]
    def watch():
        assert sum(q.stat().st_size for q in d.iterdir()if q.is_file())<168*2**20
        heat.append(fit.old.status(h,t))
    watch()
    net,lex,s,receipt=fit.ready(h,out,i,"held")
    assert receipt==earlier["pin"]["model"]and fit.fingerprint(net.state_dict())==key["actor"]
    talker=Talk(net,lex,s,"held")
    record={}
    for b in old.order(range(0,48,12),later):
        batch=test.deck(i)[b:b+12]
        intro,state=talker.say([x[0]for x in batch])
        origin=earlier["panels"]["familiar"][str(b)]
        initial=fit.fingerprint(state)
        assert origin["before"]==[intro]and initial==origin["state"]
        sample={}
        for k in old.order(MODES,later):
            sample[k]=compare(talker,state,batch,k,earlier["probes"][str(b)],later,watch)
            assert initial==fit.fingerprint(state)
        assert sample["normal"]==sample["sham"]==earlier["probes"][str(b)]
        record[str(b)]=sample
        print("CROSSFEED",i,phase,b,talker.clock.ticks,round(time.monotonic()-t,1),flush=True)
    assert fit.fingerprint(net.state_dict())==key["actor"]
    proof=dict(key=key,trial=record,ticks=talker.clock.ticks)
    if later:assert read(d/"exam.json")["proof"]==proof
    watch()
    save(dest,dict(proof=proof,hash=wire.stamp(proof),peak=torch.cuda.max_memory_allocated(),
                   seconds=time.monotonic()-t,thermal=max(heat)))
    print("CROSSFEED",i,phase,wire.stamp(proof)[:16],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for n in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(n),sys.argv[3])
