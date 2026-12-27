"""TREADLE. Replay original protocols and novel word histories without a teacher."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from patchwork_read import (fit,old,torch,sha,save,read,c,ctl,wire,p,SHORTER,freeze,
                            legacy,restore_or_record,LIMIT,evidence,dialogue)
from treadle_say import Talk,cell
from treadle_cache import w,folder as path,identity as ref,TEST
from treadle_fit import load
from treadle_cases import pin as stamp
from storyfork_run import source

PORTS=("parent",*w.ARMS)


def scripts():
    return {**evidence(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
            ("treadle_run","treadle_say","treadle_cell","treadle_cases","treadle_fit",
            "patchwork_read","patchwork_train","storyfork_run")}}


def names(talker,i,back,watch):
    deck=list(w.exam(talker.lex,i))
    assert stamp(deck)==TEST
    evidence={}
    s=talker.surface
    for j in old.order(range(0,96,12),back):
        watch()
        section=deck[j:j+12]
        intro,history=talker.say([r[0]for r in section],limit=SHORTER)
        original=fit.fingerprint(history)
        tests={}
        for k in old.order(range(3),back):
            lines=[r[1][k]for r in section]
            current,_=talker.say(lines,history,limit=SHORTER)
            assert fit.fingerprint(history)==original
            tests[str(k)]=current
        # Only after the actual answers, verify the same currents and measure
        # the two lexical channels selected by the examiner. Never feed them.
        marks=[]
        for k in (0,1):
            lines=[r[1][k]for r in section]
            obs=tuple(v.to(history[1].device)for v in s.lines(lines))
            _,(sig,_),_=cell.contact(talker.net.floor,history[1],obs)
            assert freeze(sig)==tests[str(k)]["signals"]
            score=sig[:,5+5*k:10+5*k]@talker.net.relay.book.t()
            top=score.topk(2,dim=-1)
            m=[]
            for at,row in enumerate(section):
                expect=list(talker.lex.ids(row[2][0][k+1]))+[3]
                assert len(expect)<=5
                best=top.indices[at,:len(expect),0].tolist()
                tie=top.values[at,:len(expect),0].eq(top.values[at,:len(expect),1]).any()
                m.append(int(best==expect and not tie))
            marks.append(m)
        evidence[str(j)]=dict(intro=intro,owner=original,returned=tests,marks=marks)
    return evidence


@torch.no_grad()
def run(home,out,i,arm,phase):
    assert phase in ("exam","repeat")and arm in PORTS
    back=phase=="repeat"
    t=time.monotonic()
    d=path(home,i,arm)
    d.mkdir(exist_ok=True,parents=True)
    baseline=ref(i)
    lab,identity,old_data=source(home,i,"mixed")
    assert baseline["earlier"]["writer"]==identity["weights"]
    active=arm!="parent"
    temps=[]
    def watch():
        assert sum(q.stat().st_size for q in d.iterdir()if q.is_file())<128*2**20
        temps.append(fit.old.status(home,t))
    watch()
    target=d/(phase+".json")
    if target.exists():
        receipt=read(target)["proof"]
        assert receipt["pin"]["code"]==scripts()and receipt["pin"]["base"]==baseline
        if back:assert receipt==read(d/"exam.json")["proof"]
        return
    net,lex,s,receipt=lab.ready(home,out,i,"mixed")
    assert fit.fingerprint(net.state_dict())==identity["weights"]
    if active:
        extra,trained=load(home,i,arm,"cuda")
        net["treadle"]=extra
    talker=Talk(net,lex,s,fit.PORT)
    # Verify a full old opening and both answers with the added output set to zero.
    if active:
        weights=[v.clone()for v in extra.send.parameters()]
        for v in extra.send.parameters():v.zero_()
    unit=c.exam(i,"familiar")[:12]
    z,hold=talker.say([q[0][0]for q in unit])
    def original(u):return {k:v for k,v in u.items()if k!="current"}
    assert [original(z)]==old_data["0"]["before"]and fit.fingerprint(hold)==old_data["0"]["state"]
    for role in ("holder","place"):
        a,_=talker.say([q[1][role]for q in unit],hold)
        assert original(a)==old_data["0"]["arms"]["normal"][role]
    if active:
        for v,z0 in zip(extra.send.parameters(),weights,strict=True):v.copy_(z0)
    before=fit.fingerprint(net.state_dict())
    pin=dict(arm=arm,seed=i,engine=str(torch.__version__),base=baseline,code=scripts(),
            correction=sha(d/"fit.json")if active else "none",mask=freeze(talker.allowed),
            neutral=stamp(original(z)),count=sum(v.numel()for v in net.parameters()),limit=LIMIT,short=SHORTER)
    novel=names(talker,i,back,watch)
    panels={}
    previous=prompts=resume=None
    if active:
        previous=legacy(talker,home,i,back,watch)
        prompts=dialogue(talker,i,watch,back)
        print("TREADLE",i,arm,phase,"dialogue",talker.clock.ticks,flush=True)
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
            print("TREADLE",i,arm,phase,name,talker.clock.ticks,round(time.monotonic()-t,2),flush=True)
        for key,batch in panels["goal"].items():
            matched=panels["familiar"][key]
            assert matched["before"]==batch["before"]and matched["state"]==batch["state"]
            for mode in ("holder","place",c.NEWS,c.CANCEL):
                assert batch["arms"]["normal"][mode]==matched["arms"]["normal"][mode]
    assert before==fit.fingerprint(net.state_dict())
    proof=dict(pin=pin,novel=novel,panels=panels,legacy=previous,saved=resume,weights=before,
               prompts=prompts,ticks=talker.clock.ticks)
    if back:assert read(d/"exam.json")["proof"]==proof
    watch()
    save(target,dict(proof=proof,stamp=wire.stamp(proof),seconds=time.monotonic()-t,
                     peak=torch.cuda.max_memory_allocated(),max_temp=max(temps)))
    print("TREADLE",i,arm,phase,wire.stamp(proof)[:16],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i,a=tag.split("/")
        run(home,out,int(i),a,sys.argv[3])
