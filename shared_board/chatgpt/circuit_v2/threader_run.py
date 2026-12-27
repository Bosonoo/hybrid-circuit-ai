"""THREADER. Autonomous focus or a paired intervention on only the selected address."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import threader_fit as u
import threader_sums as admission
from threader_say import Talk
from treadle_run import fit,old,torch,sha,read,save,wire,freeze,SHORTER,path as previous
from batiste_run import ready,scripts as earlier
from loom_counts import rows
from threader_cases import ARMS,FORMS,BRANCH,probe,schedule,pin
SET=("parent",*ARMS)
SWAPS=("intact","sham","zero","donor")


def names():
    return {**earlier(),**u.code(),**{k:sha(Path(__file__).with_name(k+".py")) for k in
            ("threader_run","threader_say","threader_sums","threader_measure")}}


def hall(home,i,a):
    return u.path(home,i,a)/"author"


def modes(kind,arm):
    if kind=="original" and arm!="parent":return SWAPS
    return ("intact",)


def branch(x,z,ablation):
    assert ablation in SWAPS and x[2].shape==(12,64)==z[2].shape
    if ablation=="donor":p=z[2].clone()
    elif ablation=="sham":p=x[2].clone()
    elif ablation=="zero":p=torch.zeros_like(x[2])
    else:p=x[2]
    return (x[0],x[1],p)


def visit(trial,arm,cases,back,watch):
    records={}
    for kind in old.order(FORMS,back):
        task=cases[kind]
        assert len(task)==24
        results={}
        for j in old.order(range(0,24,12),back):
            part=task[j:j+12]
            watch()
            pre,base=trial.say([row[0][0]for row in part],limit=SHORTER)
            origin=fit.fingerprint(base)
            first={}
            after={}
            for k in old.order(range(4),back):
                msg=[s[k][0]for p,s in part]
                reply,state=trial.say(msg,base,limit=SHORTER)
                assert fit.fingerprint(base)==origin
                first[k]=dict(pick=reply,hold=fit.fingerprint(state),live=fit.fingerprint(state[:2]))
                after[k]=state
            for k in old.order(range(4),back):
                trials={}
                for label in old.order(BRANCH if kind=="fresh"else ("same",),back):
                    texts=list(zip(*(row[k][2][label]for p,row in part),strict=True))
                    paths={}
                    for a in old.order(modes(kind,arm),back):
                        state=branch(after[k],after[k^1],a)
                        watch()
                        assert fit.fingerprint(state[:2])==first[k]["live"]
                        inherited=freeze(state[2])
                        if a=="donor":assert inherited==first[k^1]["pick"]["subject"]
                        if a in ("intact","sham"):assert inherited==first[k]["pick"]["subject"]
                        trace=[]
                        for turn in texts:
                            reply,state=trial.say(list(turn),state,limit=SHORTER)
                            trace.append(reply)
                        paths[a]=dict(start=inherited,turns=trace,end=fit.fingerprint(state))
                        assert fit.fingerprint(after[k])==first[k]["hold"]
                        assert fit.fingerprint(after[k^1])==first[k^1]["hold"]
                    if "sham"in paths:assert paths["sham"]==paths["intact"]
                    trials[label]=paths
                first[k]["tests"]=trials
            results[str(j)]=dict(start=origin,opening=pre,acts={str(k):first[k]for k in range(4)})
        records[kind]=results
    return records


def actor(home,out,i,a):
    assert list(rows("admission","threader"))[0]["test_writer"]==1
    net,lex,s,header,n=ready(home,out,i,"carry")
    source,=[r for r in rows("runs","treadle")if r["seed"]==i and r["arm"]=="carry"]
    initial=fit.fingerprint(net.state_dict())
    assert n==52605951 and initial==source["model"]
    x,y=[read(previous(home,i,"carry")/(k+".json"))for k in ("exam","repeat")]
    assert x["proof"]==y["proof"]and x["stamp"]==wire.stamp(x["proof"])==source["exam"]
    origin=x["proof"]["novel"]["0"]
    params=[]
    trained=""
    if a!="parent":
        layer,paper=u.load(home,i,a,"cuda")
        assert fit.fingerprint(s.body.cpu())==paper["cfg"]["view"]
        net["threader"]=layer
        row,=[r for r in rows("fits","threader")if r["seed"]==i and r["arm"]==a]
        assert fit.fingerprint(layer.state_dict())==row["model"]and paper["mark"]["file"]==row["final"]
        n+=row["parameters"]
        trained=row["final"]
        for m in (layer.command,layer.pointer):params.extend(m.parameters())
    talk=Talk(net,lex,s,fit.PORT)
    prev=[v.clone()for v in params]
    for v in params:v.zero_()
    def neutral(z):
        return {k:v for k,v in z.items()if k not in
                ("subject","prime","choice","location","force","score","mass")}
    test=list(u.w.exam(lex,i))[:12]
    logging,history=talk.say([r[0]for r in test],limit=SHORTER)
    assert neutral(logging)==origin["intro"]and fit.fingerprint(history[:2])==origin["owner"]
    assert not history[2].any()
    for j in (0,1,2):
        answer,state=talk.say([r[1][j]for r in test],history,limit=SHORTER)
        assert neutral(answer)==origin["returned"][str(j)]and not state[2].any()
    for q,v in zip(params,prev,strict=True):q.copy_(v)
    assert sum(p.numel()for p in net.parameters())==n
    return talk,dict(base=initial,original=source["exam"],probe=pin(origin),
                     model=fit.fingerprint(net.state_dict()),added=n-52605951,parameters=n,
                     mask=freeze(talk.allowed),gate=trained,source=pin(header))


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
    cases=schedule(trial.lex)
    assert pin(cases)==u.DECK and pin(probe(trial.lex))==u.CHECK
    initial=trial.clock.ticks
    logs=visit(trial,arm,cases,back,watch)
    assert fit.fingerprint(trial.net.state_dict())==header["model"]
    proof=dict(seed=i,arm=arm,engine=str(torch.__version__),header=header,deck=u.DECK,files=names(),
            logs=logs,ticks=trial.clock.ticks-initial,initial=initial,limit=SHORTER)
    if back:assert read(d/"exam.json")["proof"]==proof
    watch()
    save(dest,dict(hash=pin(proof),proof=proof,seconds=time.monotonic()-t,
                   temp=max(temperatures),peak=torch.cuda.max_memory_allocated()))
    print("THREADER",i,arm,phase,proof["ticks"],pin(proof)[:16],round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert admission.verify()["admission"][0]["test_writer"]
    for tag in sys.argv[4:]:
        i,a=tag.split("/")
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
