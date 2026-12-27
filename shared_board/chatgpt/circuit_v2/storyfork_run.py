"""STORYFORK. Branch from one familiar prefix with a fixed writer. No training."""
from pathlib import Path
from collections import defaultdict
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bobbin_train as bob
import patchwork_train as patch
import brocade_counts as base
import storyfork_counts as judges
from storyfork_cases import PANELS,ARMS,SCENES,deck,c,pin
from brocade_read import LIMIT,restore_or_record
from brocade_report import answer
from brocade_train import (wire,torch,fingerprint,old,sha,read,save,ctl)
from bobbin_say import Talk
from loom_scores import export


def path(home,i,arm):
    d=home/"v2storyfork27"/(arm+str(i))
    assert i in (1,2,3)and arm in ARMS and d.resolve()==d
    assert not any((p/".git").exists()for p in (d,*d.parents))
    return d


def source(home,i,a):
    lab=bob if ARMS[a]=="bobbin"else patch
    group=lab.place(home,i,a)
    mark,=[r for r in base.rows("runs",ARMS[a]) if r["seed"]==i and r["arm"]==a]
    parent=read(group/"repeat.json")["proof"]
    assert mark["read"]==pin(parent["pin"]["code"])
    assert sha(group/"repeat.json")==mark["replay"] and parent==read(group/"exam.json")["proof"]
    assert wire.stamp(parent)==mark["exam"]and pin(deck(i))==judges.PINS[i-1]
    files={k:sha(Path(__file__).with_name(k+".py")) for k in
        ("storyfork_run","storyfork_cases","storyfork_counts","brocade_counts","brocade_report","bobbin_say")}
    assert files["bobbin_say"]==parent["pin"]["code"]["bobbin_say"]
    return lab,dict(seed=i,arm=a,deck=judges.PINS[i-1],weights=mark["model"],
                    parent=mark["exam"],code=pin(files),limit=LIMIT),parent["panels"]["familiar"]


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")
    back=phase=="repeat"
    t=time.monotonic()
    d=path(home,i,a)
    d.mkdir(parents=True,exist_ok=True)
    def guard():
        assert time.monotonic()-t<3600 and torch.cuda.max_memory_allocated()<6.5*2**30
        assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())<96*2**20
        return old.status(home,t)
    temps=[guard()]
    lab,tag,prior=source(home,i,a)
    file=d/(phase+".json")
    if file.exists():
        assert read(file)["proof"]["tag"]==tag
        return
    model,lex,s,meta=lab.ready(home,out,i,a)
    assert fingerprint(model.state_dict())==tag["weights"]
    policy=Talk(model,lex,s,patch.PORT if lab==patch else a)
    rec={}
    for b in old.order(range(0,48,12),back):
        temps.append(guard())
        block=deck(i)[b:b+12]
        start,state=policy.say([q[0]for q in block])
        assert [start]==prior[str(b)]["before"]
        if b==0:state,mark=restore_or_record(d,state,back)
        keep=fingerprint(state)
        check,_=policy.say([q[2]for q in block],state)
        assert check==prior[str(b)]["arms"]["normal"][c.TALE]
        silent,_=policy.say([q[4]for q in block],state)
        table={}
        for p in old.order(PANELS,back):
            response={}
            for k in old.order(range(3),back):
                held,after=policy.say([q[3][p][k]for q in block],state)
                follow,_=policy.say([q[5]for q in block],after)
                response[str(k)]=[held,follow]
            table[p]=response
        assert fingerprint(state)==keep==prior[str(b)]["state"]
        rec[str(b)]=dict(table=table,start=start,cancel=silent,uncued=check,session=keep)
        print("STORYFORK",i,a,phase,b,policy.clock.ticks,round(time.monotonic()-t,1),flush=True)
    assert fingerprint(model.state_dict())==tag["weights"]
    proof=dict(tag=tag,table=rec,seen=mark,ticks=policy.clock.ticks)
    if back:assert proof==read(d/"exam.json")["proof"]
    temps.append(guard())
    save(file,dict(proof=proof,stamp=wire.stamp(proof),seconds=time.monotonic()-t,
                   peak=torch.cuda.max_memory_allocated(),temp=max(temps)))


def collect(home,i,a,ref,public):
    lab,tag,before=source(home,i,a)
    d=path(home,i,a)
    x,y=[read(d/(mode+".json"))for mode in ("exam","repeat")]
    data=x["proof"]
    assert data==y["proof"]and data["tag"]==tag and x["stamp"]==y["stamp"]==wire.stamp(data)
    assert read(d/"awaiting.json")==dict(file=sha(d/"awaiting.pt"),hash=data["seen"])
    scores=[r for r in base.rows("visits",ARMS[a]) if
             (r["seed"],r["arm"],r["panel"],r["mode"])==(i,a,"familiar","normal")]
    assert [r["j"]for r in scores]==list(range(48))
    lex=ctl.Lexicon(home,i)
    table=data["table"]
    for b in range(0,48,12):
        z=table[str(b)]
        assert z["uncued"]==before[str(b)]["arms"]["normal"][c.TALE]
        assert [z["start"]]==before[str(b)]["before"]and z["session"]==before[str(b)]["state"]
        for n in range(12):
            j=b+n
            result=lambda trace:answer(trace,n,lex,LIMIT)
            opening=result(z["start"])
            cancel=result(z["cancel"])
            prior=base.content(result(z["uncued"])[0],deck(i)[j][1],False,ref,result(z["uncued"])[2])
            assert prior["story"]==scores[j]["story"]
            for kind in PANELS:
                for k in range(3):
                    story,follow=map(result,z["table"][kind][str(k)])
                    public["trials"].append(judges.verdict(i,a,kind,j,k,opening,story,follow,cancel,
                                             prior["story"],ref))
    public["runs"].append(dict(**tag,exam=x["stamp"],replay=sha(d/"repeat.json"),ticks=data["ticks"],
              restore=data["seen"],exam_s=round(x["seconds"],2),repeat_s=round(y["seconds"],2),
              peak=max(x["peak"],y["peak"]),warm=max(x["temp"],y["temp"])))


def score(home):
    tables=defaultdict(list)
    for i in (1,2,3):
        arms=[a for a in ARMS if (path(home,i,a)/"repeat.json").is_file()]
        if not arms:continue
        ref=base.reference(i)
        for a in arms:collect(home,i,a,ref,tables)
    tables.update(judges.compare(tables))
    export(tables,"storyfork")
    judges.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    phase=sys.argv[3]
    if phase=="grade":score(home)
    else:
        for tag in sys.argv[4:]:
            i,a=tag.split("/")
            run(home,out,int(i),a,phase)
