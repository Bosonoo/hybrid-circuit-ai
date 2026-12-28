"""SEEDBED. Compare self-generated drafts before any semantic grade and reverse their order."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midscene_read as parent
import seedbed_cell as brain
import seedbed_cases as tasks
from seedbed_cases import ARMS,SEEDS,LIMIT,PANELS,pin,seal,cases
from midscene_read import read,sha,save,fingerprint,rows,torch

ROOT="v2seedbed28"
DECK="e1f1666f3da831912561be9a7987f31342de18fea2d497d676f01f12ec658af1"


def code():
    return dict(base=pin(parent.code()),study=[sha(Path(x))for x in (tasks.__file__,brain.__file__,__file__)])


def reference(h,i):
    d=parent.place(h,i,"compose")
    r,=[u for u in rows("hands","midscene")if u["seed"]==i and u["arm"]=="compose"]
    x,y=(read(d/f"{k}.json")for k in ("exam","repeat"))
    assert r["repeat"]==sha(d/"repeat.json")and x["proof"]==y["proof"]
    assert pin(x["proof"])==x["stamp"]==y["stamp"]==r["exam"]
    assert x["proof"]["code"]==parent.code()and x["proof"]["model"]["model"]==r["model"]
    return x["proof"]


def setup(h,out,i,ref):
    net,lex,s,book=parent.fit.ready(h,out,i,"compose","cpu")
    assert net.inlet.workorder=="need"and book["model"]==ref["model"]["trained"]
    assert book["last"]==ref["model"]["snapshot"]
    net.writer.goal.method="both"
    vote,r=parent.train.load(h,i,"guide","cpu")
    assert r["cfg"]["source"]["threader"]==fingerprint(net.threader.state_dict())
    net["threader"]=parent.train.Receiver(net.threader,vote)
    gate,details=parent.reader.learn.load(h,i,parent.RULE,"cpu")
    assert fingerprint(gate.state_dict())==ref["model"]["reader"]
    net["switchplate"]=gate
    assert fingerprint(net.state_dict())==ref["model"]["model"]
    assert sum(v.numel()for v in net.parameters())==52733417 and not any(v.requires_grad for v in net.parameters())
    return net,lex,s


def place(h,i):
    d=h/ROOT/str(i)
    assert h.is_dir()and d.resolve()==d and i in SEEDS
    assert not any((v/".git").exists()for v in (d,*d.parents))
    return d


def session(t,i,reverse,watch):
    deck={p:cases(p)for p in PANELS}
    received=[v["base"]for v in deck["open"]]
    opening,origin=t.say(received,limit=LIMIT)
    copy0=lambda x:x[::4].repeat_interleave(4,0)
    initial=fingerprint(origin)
    drift=[float((x-copy0(x)).abs().max())for x in origin]
    print("SEEDBED identical account replication error",drift,flush=True)
    for key in (opening["tape"]["ids"],opening["attempt"],opening["lexical"]):
        assert all(x==key[j-j%4]for j,x in enumerate(key))
    # Branch from the same actual state. Floating reductions in replicated CPU
    # lanes may produce low-bit differences despite identical inputs.
    assert max(drift)<1.e-4
    origin=tuple(copy0(x)for x in origin)
    anchor=fingerprint(origin)
    for x in origin:assert torch.equal(x,copy0(x))
    results={};costs=[]
    def order(ls):return ls[::-1]if reverse else ls
    dice=[brain.uniforms(i,n)for n in range(4)]
    for p in order(PANELS):
        watch()
        req=[v["cue"]for v in deck[p]]
        original,actual=t.say(req,origin,limit=LIMIT)
        saved=fingerprint(actual)
        start=t.clock.ticks
        snap=brain.receive(t,req,origin)
        key=fingerprint(snap)
        known=[set(t.lex.ids(a))|set(t.lex.ids(b))for a,b in zip(received,req,strict=True)]
        rolls={a:[None]*4 for a in ARMS}
        def draft(a,q,marks=None):
            now=time.perf_counter()
            x=brain.generate(t,snap,a,dice[q],marks)
            costs.append(dict(panel=p,arm=a,q=q,us=round((time.perf_counter()-now)*1.e6),ticks=x["ticks"]))
            assert fingerprint(snap)==key and fingerprint(origin)==anchor and fingerprint(actual)==saved
            rolls[a][q]=x
        draft("ordinary",0)
        first=rolls["ordinary"][0]
        rolls["contrast"][0]=first
        marks=brain.traces(first["ids"],known)
        jobs=[(a,q)for a in ARMS for q in range(4)if q or a not in ("ordinary","contrast")]
        for a,q in order(jobs):
            draft(a,q,marks if a=="contrast"else None)
            if a=="held":brain.verify(rolls[a][q],original,snap)
        assert all(u==rolls["held"][0]for u in rolls["held"])
        assert all(rolls[a][0]==first for a in ("ordinary","contrast"))
        clone,post=t.say(req,tuple(x.clone()for x in origin),limit=LIMIT)
        assert original==clone and saved==fingerprint(post)
        results[p]=dict(cue=pin(req),base=original,saved=saved,snapshot=key,drafts=rolls,
                        ticks=t.clock.ticks-start)
        print("SEEDBED",i,p,t.clock.ticks,key[:12],flush=True)
    return dict(opening=opening,initial=initial,drift=drift,anchor=anchor,results=results,
                noise=fingerprint(tuple(dice))),costs


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and seal()==DECK
    d=place(h,i)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    rev=phase=="repeat"
    t0=time.monotonic()
    def watch():
        assert time.monotonic()-t0<=3600 and shutil.disk_usage(h).free>17*2**30
        assert sum(f.stat().st_size for f in (h/ROOT).rglob("*")if f.is_file())<512*2**20
    watch()
    ref=reference(h,i)
    cfg=dict(seed=i,deck=DECK,parent=pin(ref),model=ref["model"]["model"],
        count=52733417,code=code(),engine=str(torch.__version__))
    if dest.exists():
        b=read(dest)
        assert b["proof"]["cfg"]==cfg and pin(b["proof"])==b["stamp"]
        if rev:assert b["proof"]==read(d/"exam.json")["proof"]
        return
    net,lex,s=setup(h,out,i,ref)
    watch()
    with parent.lab.routed(net,"slow"):
        t=brain.speaker(net,lex,s)
        traces,costs=session(t,i,rev,watch)
    assert fingerprint(net.state_dict())==cfg["model"]
    proof=dict(cfg=cfg,trace=traces,ticks=t.clock.ticks)
    if rev:assert proof==read(d/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(dest,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-t0,costs=costs))
    print("SEEDBED",i,phase,stamp,round(time.monotonic()-t0,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
