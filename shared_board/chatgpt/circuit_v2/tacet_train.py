"""TACET. Branch the complete Twelve learning state after the original 640 updates."""
from pathlib import Path
import sys,shutil,time
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tacet_cases as cards
import repertory_train as prior
from repertory_train import (torch,full,sites,read,sha,pin,restore,verify_model,STEPS,store,save,
                             accel,fingerprint,rows)
ARMS=cards.ARMS
ROOT="v2tacet28"
STAMP="22bc0cb5dff03edb097dd9a911e6b02fc7d05b69896e0303edb4047b8689d85c"
INDEX=(
    ("47443bc50780504a4832e00fab9844708c83dac69150db31db6ac598e5258f6a",
     "80c757ae0301d4bf1112662c96766bb77cb56d33a4118a04e9960f48e3d219b4",653898,654530),
    ("98939077b9f77cb08bda29fdf2937a56ca3f031d5cf710cc99f6621683c356e8",
     "7ff1107be0f937e52345fdc64a27e30a90094c50981afeb4bd2fafe1b64ddedd",656295,656918),
    ("a7af5a53e97e08599fb634a710b84ffb1afa92f4b2b184a949ffa2a6ea9365d7",
     "4681cad0c072aa629cbdfd8ce7ea471a3e43adef53a5b2bac0a2a5b8dcd4f393",654685,655298),
)


def code():
    return dict(old=pin(prior.code()),cases=sha(Path(cards.__file__)),train=sha(Path(__file__)))


def parse(key):
    number,a=key.split("/")
    assert a in ARMS and number in ("1","2","3")
    return int(number),a


def place(h,i,a):
    assert a in ARMS and i in (1,2,3)
    if a=="game":return prior.place(h,i,"full",2)
    assert h.is_dir()and h.resolve()==h and not any((x/".git").exists()for x in (h,*h.parents))
    p=h/ROOT/(a+str(i))
    assert p==p.resolve()
    return p


def guard(h,t,reserve=0):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30+reserve
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())+reserve<5*2**30
    assert torch.cuda.max_memory_allocated()<6.5*2**30
    return prior.old.status(h,t)


def expected(i,a):
    orig,ticks,live,pieces,physical=prior.last.proof(i,"aligned")
    if a=="game":return orig,ticks,live,pieces,physical
    k=ARMS.index(a)-1
    r=INDEX[i-1]
    return r[k],ticks,r[k+2],pieces,physical


def manifest(records,i,a):
    assert len(records)==STEPS
    assert (sites.course(records),*(sum(r[k]for r in records)for k in ("ticks","live","pieces","ordinary")))==expected(i,a)
    assert all(r["j"]==j for j,r in enumerate(records,1))


def packet(i,j,lex,s,a,device="cuda"):
    raw=cards.pairs(i,j,lex,a)
    # The only substitution is a fully generated practice batch. The normal
    # packet builder accepts the two original arm codes.
    with patch.object(cards.q,"training",return_value=raw):
        return full.teach.packet(i,j,lex,s,device,"aligned")


def config(i,a,cfg,prev):
    assert a!="game"and tuple(cfg["practice"])==expected(i,"game")
    return dict(cfg,arm=a,cycle=2,start_step=STEPS,first=prev["mark"]["model"],origin_code=cfg["code"],
        code=code(),previous=prev["mark"]["file"],prior=pin(prev["cfg"]),
        course=expected(i,a)[0],practice=list(expected(i,a)),deck_extra=STAMP)


def snapshot(h,i,a):
    if a=="game":
        r=prior.snapshot(h,i,"full",2)
        record,=[v for v in rows("runs","repertory")if (v["seed"],v["arm"],v["cycle"])==(i,"full",2)]
        assert r["mark"]["file"]==record["checkpoint"] and r["mark"]["model"]==record["trained"]
    else:
        d=place(h,i,a)
        z=prior.snapshot(h,i,"full",1,audit=False)
        x,r=[read(d/(k+".json"))for k in ("pre","fit")]
        assert x["cfg"]==r["cfg"]==config(i,a,z["cfg"],z)
        assert r["repeat"]==10 and x["tape"]==r["tape"][:10] and len(x["tape"])==10
        assert r["mark"]["file"]==sha(d/"step640.pt") and r["mark"]["model"]==r["tape"][-1]["model"]
        assert r["total"]<=3600 and x["upper"]==r["upper"]<=3600
        for j,(p,q)in enumerate(zip(r["tape"],z["tape"],strict=True),1):
            assert all(p[t]==q[t]for t in ("pieces","marked","ticks","ordinary","lesson","plain","rehearsal"))
            assert (p["samples"]!=q["samples"])==(j%8==0)
            if j%8==0:
                assert [n for n in range(8)if p["samples"][n+1]!=q["samples"][n+1]]==[2*((j//8-1)%2)+k for k in (0,1)]
    manifest(r["tape"],i,a)
    return r


def prepare(h,out,i,a):
    d=place(h,i,a)
    net,part,_,lex,s,cfg=full.prepare(h,out,i,"twelve","cuda",False)
    r=snapshot(h,i,a)
    assert cfg==prior.snapshot(h,i,"full",1,audit=False)["cfg"]
    assert r["tape"]==restore(d,part,r["cfg"],STEPS,None)
    verify_model(net,part,r["cfg"])
    assert not any(q.requires_grad for q in net.parameters())
    return net,lex,s,r


def fit(h,out,i,a,mode):
    assert a!="game"and mode in ("pre","fit")
    pilot=mode=="pre"
    t=time.monotonic()
    d=place(h,i,a)
    d.mkdir(parents=True,exist_ok=True)
    loc=d/(mode+".json")
    if loc.exists():
        if not pilot:snapshot(h,i,a)
        assert read(loc)["cfg"]["code"]==code()
        return
    reserve=0 if pilot else prior.ACTIVE["full"]*12+16*2**20
    guard(h,t,reserve)
    p=full
    net,part,opt,lex,s,cfg,prev=prior.prepare(h,out,i,"full",1,True)
    assert cards.exam(lex)==STAMP
    upper=prev["total"]*1.25+180
    assert 180<upper<=3600
    cfg=config(i,a,cfg,prev)
    if not pilot:
        ten=read(d/"pre.json")
        assert ten["cfg"]==cfg and ten["upper"]==upper
    accel.enable()
    records=[]
    temp=[guard(h,t,reserve)]
    begin=time.monotonic()
    for j in range(1,(10 if pilot else STEPS)+1):
        event=packet(i,j,lex,s,a)
        entry=p.teach.step(net,part,opt,event,j)
        for k in ("pieces","marked","ticks","ordinary","lesson","plain","rehearsal"):
            assert entry[k]==prev["tape"][j-1][k],(j,k)
        if j<=10 or j==STEPS:
            grads=fingerprint({k:q.grad for k,q in part.named_parameters()if q.grad is not None})
            if "gradients"in entry:assert entry["gradients"]==grads
            entry.update(gradients=grads,model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()))
            assert all(int(v["step"])==STEPS+j for v in opt.state.values())
        records.append(entry)
        if not pilot and j==10:assert records==ten["tape"]
        if j in (1,10)or j%40==0:
            temp.append(guard(h,t,reserve))
            print("TACET",i,a,j,round(entry["cost"],4),entry["prompt"],entry["pieces"],
                  round(time.monotonic()-begin,1),temp[-1],flush=True)
    seconds=time.monotonic()-begin
    verify_model(net,part,cfg)
    if not pilot:
        manifest(records,i,a)
        guard(h,t,reserve)
        mark=store(d,part,opt,cfg,records)
    else:mark=None
    temp.append(guard(h,t))
    save(loc,dict(cfg=cfg,tape=records,mark=mark,upper=upper,seconds=seconds,total=time.monotonic()-t,
        peak=torch.cuda.max_memory_allocated(),warm=max(temp),repeat=0 if pilot else 10))
    print("TACET",i,a,mode,round(seconds,1),max(temp),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for k in sys.argv[4:]:
        fit(Path(sys.argv[1]),Path(sys.argv[2]),*parse(k),sys.argv[3])
