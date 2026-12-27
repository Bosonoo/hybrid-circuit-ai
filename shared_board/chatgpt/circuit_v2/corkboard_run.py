"""CORKBOARD. Keep the original batch geometry. Change one or more of four clauses."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordbridge_measure as prior
from wordbridge_measure import fit,q,w,t,base,torch,guard,fingerprint,sha,read,save,output
from corkboard_cases import pin,ARMS,FIT,deck
from loom_counts import rows
PIN="0afdfb9368aac8197e444bd59bd4665e19ae739b28529538369897f007c01d30"


def files():
    return {**prior.files(),"corkboard_cases":sha(Path(__file__).with_name("corkboard_cases.py")),
            "corkboard_run":sha(Path(__file__))}


def path(home,i,a,c):
    assert home.is_dir()and i in (1,2,3)and a in ARMS and c in FIT
    d=home/"v2corkboard28"/str(i)/a/c
    assert d==d.resolve()and not any((k/".git").exists()for k in (d,*d.parents))
    return d


def origin(home,i,a,c):
    d=fit.path(home,i,a,c)
    v,=[u for u in rows("runs","wordbridge")if (u["seed"],u["arm"],u["course"])==(i,a,c)]
    x=read(d/"exam.json")
    assert x["proof"]==read(d/"repeat.json")["proof"]and sha(d/"repeat.json")==v["repeat"]
    assert pin(x["proof"])==x["mark"]==v["result"]and x["proof"]["version"]==prior.files()
    return v,x["proof"]


def held(actor,d,rev,past,check):
    cases=deck()[d-1]
    state=actor.blank(144)
    log=[]
    for lines in zip(*(cards for _,_,_,_,ws,_ in cases for cards,end in ws),strict=True):
        state,decisions=actor.receive(state,lines)
        log.append(decisions)
    proof=fingerprint(state)
    assert proof==check
    out=[]
    for part in sorted(range(8),reverse=rev):
        responses=[z[5][part^(15 if k>=24 else 0)]for k,z in enumerate(cases)for _ in range(3)]
        reply=actor.forks(state,list(zip(*responses,strict=True)),rev)
        assert proof==fingerprint(state)
        for h,(panel,j,depth,noun,ws,unused)in enumerate(cases):
            mask=part^(15 if h>=24 else 0)
            qs=unused[mask]
            for k,(cards,end)in enumerate(ws):
                at=3*h+k
                messages=[row[at]for row in log]
                x,y,z=[row[at]for row in reply]
                a,b=[w.a.position(text,noun)+1 for text in qs[:2]]
                named=int(y["ok"]and y["intent"]==5 and y["point"]and y["site"]==b)
                literal=actor.check(x,2,noun,a)
                cancel=actor.check(z,1)*z["stayed"]
                opening=int(all(m["silent"]for m in messages))
                right=actor.check(y,5,end,b)if k<2 else actor.check(y,1)*y["stayed"]*named
                # A well-formed refusal without the right request and site is
                # still a failure on the strict matched test.
                out.append(dict(mask=mask,channel='live',panel=panel,j=j,d=d,k=k,history=pin(cards),ask=pin(qs),
                     write=int(all(m["intent"]==7 for m in messages)),opening=opening,copy=literal,
                     repeat_mode=x["intent"],repeat_site=int(x["site"]==a),repeat_word=actor.exact(x,0,noun),
                     meaning=y["intent"],site=int(y["site"]==b),both=named,choice=y["action"],
                     answer=int(not y["silent"]),hops=y["hops"],stay=y["stayed"],right=right,
                     exact=actor.exact(y,2,end)if k<2 else -1,withdrew=z["silent"],cancel=cancel,
                     success=opening*literal*right*cancel,trace=pin([messages,x,y,z])))
    expected=[r for r in past if r["channel"]=="live"]
    found=sorted(({k:v for k,v in r.items()if k!="mask"}for r in out if r["mask"]in (0,15)),
                 key=lambda g:(g["panel"],g["j"],g["k"]))
    assert found==expected
    return sorted(out,key=lambda g:(g["mask"],g["j"],g["k"]))


@torch.no_grad()
def run(home,i,a,c,rev,s,layer):
    start=time.monotonic()
    guard(home,start)
    root,old=origin(home,i,a,c)
    reader,end=fit.load(home,i,a,c)
    assert fingerprint(reader.state_dict())==root["model"]and pin(end["cfg"])==root["cfg"]
    assert root["final"]==end["mark"]["file"]and root["floor"]==fingerprint(layer.state_dict())
    assert fingerprint(s.body)==end["cfg"]["embedding"]and pin(deck())==PIN
    actor=q.Desk(s,layer,reader,"learn")
    order=sorted(range(1,5),reverse=rev)
    trials={}
    for d in order:
        trials[str(d)]=held(actor,d,rev,old["test"][str(d)],old["states"][str(d)])
        guard(home,start)
    assert fingerprint(reader.state_dict())==root["model"]and fingerprint(layer.state_dict())==root["floor"]
    proof=dict(seed=i,arm=a,course=c,deck=PIN,base=root["result"],model=root["model"],version=files(),trials=trials)
    folder=path(home,i,a,c)
    folder.mkdir(parents=True,exist_ok=True)
    phase="repeat"if rev else "exam"
    dest=folder/(phase+".json")
    if rev:assert proof==read(folder/"exam.json")["proof"]
    if dest.exists():assert proof==read(dest)["proof"]
    else:save(dest,dict(proof=proof,mark=pin(proof),seconds=time.monotonic()-start))
    print("CORKBOARD",i,a,c,phase,pin(proof)[:12],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    assert sys.argv[2]in ("exam","repeat")
    rev=sys.argv[2]=="repeat"
    for arg in sys.argv[3:]:
        vals=arg.split("/")
        i=int(vals[0])
        old,s=base.load_base(home,i)
        floor=base.load(home,i,"keep",old)[0]
        for a in sorted(vals[1:]or ARMS,reverse=rev):
            for c in sorted(FIT,reverse=rev):run(home,i,a,c,rev,s,floor)
