"""UPBEATR. Registered free generation. Neither action classes nor hidden labels are inputs."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import upbeatr_fit as u
import upbeatr_sums as admission
from upbeat_say import Talk
from treadle_run import (fit,old,torch,sha,read,save,wire,freeze,SHORTER,path as parent,
                         load as restore,scripts as earlier)
from batiste_run import ready
from loom_counts import rows
from upbeatr_cases import ARMS,deck,probe,pin,PANELS
SET=("parent",*ARMS)


def names():
    return {**earlier(),**u.code(),**{k:sha(Path(__file__).with_name(k+".py")) for k in
            ("upbeatr_run","upbeat_say","upbeatr_sums","upbeatr_measure","batiste_run")}}


def hall(home,i,a):
    return u.path(home,i,a)/"author"


def visit(talker,records,back,watch):
    table={}
    for j in old.order(range(0,48,12),back):
        watch()
        section=records[j:j+12]
        first,state=talker.say([r[0]for r in section],limit=SHORTER)
        origin=fit.fingerprint(state)
        probes={}
        for panel in old.order(PANELS,back):
            turns={}
            for z in old.order((0,1),back):
                trial,new=talker.say([r[3][panel][z]for r in section],state,limit=SHORTER)
                turns["negative"if z else "positive"]=trial
                if z==0:
                    turns["follow"],new=talker.say([r[4]for r in section],new,limit=SHORTER)
                    turns["withdraw"],new=talker.say([r[5]for r in section],new,limit=SHORTER)
                    turns["end"]=fit.fingerprint(new)
                assert fit.fingerprint(state)==origin
            probes[panel]=turns
            watch()
        table[str(j)]=dict(first=first,origin=origin,panels=probes)
    return table


def actor(home,out,i,a):
    assert list(rows("admission","upbeatr"))[0]["test_writer"]==1
    active=a!="parent"
    net,lex,s,head,n=ready(home,out,i,"carry")
    parent_record,=[r for r in rows("runs","treadle")if r["seed"]==i and r["arm"]=="carry"]
    first=fit.fingerprint(net.state_dict())
    assert first==parent_record["model"]and n==52605951
    x,y=[read(parent(home,i,"carry")/(k+".json"))for k in ("exam","repeat")]
    assert x["proof"]==y["proof"]and x["stamp"]==wire.stamp(x["proof"])==parent_record["exam"]
    origin=x["proof"]["novel"]["0"]
    if active:
        layer,paper=u.load(home,i,a,"cuda")
        assert fit.fingerprint(s.body.cpu())==paper["cfg"]["view"]
        net["upbeat"]=layer
        row,=[r for r in rows("fits","upbeatr")if r["seed"]==i and r["arm"]==a]
        assert fit.fingerprint(layer.state_dict())==row["model"]and paper["mark"]["file"]==row["final"]
        n+=row["parameters"]
    talk=Talk(net,lex,s,fit.PORT)
    if active:
        params=list(layer.readout.parameters())
        prev=[v.clone()for v in params]
        for v in params:v.zero_()
    def neutral(z):
        return {k:v for k,v in z.items()if k!="prime"}
    test=list(u.w.base.spell(lex,i))[:12]
    logging,history=talk.say([r[0]for r in test],limit=SHORTER)
    assert neutral(logging)==origin["intro"]and fit.fingerprint(history)==origin["owner"]
    for j in (0,1,2):
        answer,_=talk.say([r[1][j]for r in test],history,limit=SHORTER)
        assert neutral(answer)==origin["returned"][str(j)]
    if active:
        for q,v in zip(params,prev,strict=True):q.copy_(v)
    assert sum(p.numel()for p in net.parameters())==n
    return talk,dict(base=first,original=parent_record["exam"],probe=pin(origin),
                     model=fit.fingerprint(net.state_dict()),added=n-52605951,parameters=n,
                     mask=freeze(talk.allowed),gate=row["final"]if active else "")


@torch.no_grad()
def run(home,out,i,arm,phase):
    assert arm in SET and i in (1,2,3)and phase in ("exam","repeat")
    d=hall(home,i,arm)
    d.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    temperatures=[]
    def watch():
        temperatures.append(fit.old.status(home,t))
        assert torch.cuda.max_memory_allocated()<6.5*2**30
        assert sum(q.stat().st_size for q in d.iterdir()if q.is_file())<128*2**20
    watch()
    back=phase=="repeat"
    dest=d/(phase+".json")
    if dest.exists():
        doc=read(dest)
        assert pin(doc["proof"])==doc["hash"]and doc["proof"]["files"]==names()
        if back:assert read(d/"exam.json")["proof"]==doc["proof"]
        return
    trial,header=actor(home,out,i,arm)
    records=deck(trial.lex)
    assert pin(records)==u.DECK and pin(probe(records))==u.CHECK
    initial=trial.clock.ticks
    logs=visit(trial,records,back,watch)
    assert fit.fingerprint(trial.net.state_dict())==header["model"]
    proof=dict(seed=i,arm=arm,engine=str(torch.__version__),header=header,deck=u.DECK,files=names(),
            logs=logs,ticks=trial.clock.ticks-initial,initial=initial,limit=SHORTER)
    if back:assert read(d/"exam.json")["proof"]==proof
    watch()
    save(dest,dict(hash=pin(proof),proof=proof,seconds=time.monotonic()-t,
                   temp=max(temperatures),peak=torch.cuda.max_memory_allocated()))
    print("UPBEATR",i,arm,phase,proof["ticks"],pin(proof)[:16],round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert admission.verify()["admission"][0]["test_writer"]
    for tag in sys.argv[4:]:
        i,a=tag.split("/")
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
