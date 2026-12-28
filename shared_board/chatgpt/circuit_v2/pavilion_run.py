"""PAVILION. One integrated author per condition. No access to examiner fields in a turn."""
from pathlib import Path
import copy,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placardr_run as memory
import hallpass_run as command
import goahead_run as old
import pavilion_cell as cell
import pavilion_cases as c
from pavilion_cases import ARMS,PANELS,OLD,WORD,lines
from phrasing_run import pr,torch,deck,fit,read,sha,pin,save,fingerprint,DECK,LIMIT,rows

ROOT="v2pavilion28"
SCHEDULE="f160f642e9edea35a3da79314c22cc7c425fc9cb35758be5e973078f9432ba3d"


def code():
    return dict(older=pin(old.code()),memory=pin(memory.pa.code()),permission=pin(command.code()),
             files=[sha(Path(m))for m in (__file__,cell.__file__,c.__file__,memory.cell.__file__,memory.cell.site.__file__)])


def place(h,i,a):
    d=h/ROOT/(a+str(i))
    assert d.resolve()==d and h.is_dir()and i in (1,2,3)and a in ARMS
    assert not any((k/".git").exists()for k in (d,*d.parents))
    return d


def continuation(h,i,ref,t):
    net=t.net
    parent=fingerprint(net.state_dict())
    assert parent==ref["model"]["model"]
    frozen,_=memory.reference(h,i)
    base=copy.deepcopy(net.switchplate).cpu()
    rd,rec=memory.pa.update.load(h,i,"full_range",base,"cuda")
    assert rec["cfg"]["start"]==fingerprint(net.switchplate.state_dict())
    assert rec["mark"]["file"]==frozen["cfg"]["file"]and fingerprint(rd.state_dict())==frozen["cfg"]["model"]
    vote,end=command.train.load(h,i,"pairs","cuda")
    first,=[v for v in rows("runs","hallpass")if v["seed"]==i and v["arm"]=="before"]
    meta,=[v for v in rows("runs","hallpass")if v["seed"]==i and v["arm"]=="pairs"]
    assert first["model"]==fingerprint(net.threader.state_dict())
    assert meta["last"]==end["mark"]["file"]and meta["start"]==fingerprint(net.threader.vote.state_dict())
    assert meta["end"]==fingerprint(vote.state_dict())and first["model"]!=meta["model"]
    data=command.place(h,i,"pairs")
    report,rep=(read(data/(k+".json"))for k in ("exam","repeat"))
    assert report["proof"]==rep["proof"]and pin(rep["proof"])==rep["stamp"]==report["stamp"]==meta["exam"]
    assert rep["proof"]["cfg"]["code"]==command.code()and sha(data/"repeat.json")==meta["repeat"]
    assert fingerprint(net.state_dict())==parent
    return rd,vote,dict(memo=pin(frozen),selector=meta["exam"])


def check(wrapper):
    net=wrapper.net
    bank=net.floor.initial(12)
    past=pr.cell.empty(bank)
    for lines0 in ([r[5]for r in deck()[:12]],[r[-1]["act"][0]for r in deck()[:12]]):
        seen=tuple(q.to(bank.device)for q in wrapper.surface.lines(lines0))
        compared,_,mix=memory.cell.compare(net.floor,net.threader,net.switchplate,bank,seen,past)
        came=cell.edge(net.floor,net.threader,net.switchplate,bank,seen,past)
        assert torch.equal(came[1][0],mix["knee"])
        assert torch.equal(came[1][1],compared[1][1])
        assert fingerprint((came[0],came[3]))==fingerprint((compared[0],compared[3]))
        bank,past=came[0],came[3]


def simulate(t,rev,watch,prior):
    def order(g):return list(g)[::-1]if rev else list(g)
    def say(text,state=None):return t.say(text,state,limit=LIMIT,variant="both")
    data={}
    for k in order(range(4,8)):
        batch=deck()[k*12:k*12+12]
        opening,anchor=say([r[5]for r in batch])
        stamp=fingerprint(anchor)
        for x in anchor:assert torch.equal(x,x[::4].repeat_interleave(4,0))
        if prior:
            ref,second=(v["data"][str(k)]for v in prior)
            assert opening==ref["opening"]==second["opening"]and stamp==ref["before"]==second["before"]
        replies={}
        for p in order(PANELS):
            request=[lines(r,p)for r in batch]
            prefix=[];state=anchor
            for text in list(zip(*request,strict=True))[:-1]:
                z,state=say(list(text),state)
                prefix.append(z)
            initial=fingerprint(state)
            cue=[u[-1]for u in request]
            output,post=say(cue,state)
            saved=fingerprint(post)
            if k==4 and p in ("later_slowly","stop"):
                y,copy0=say(list(cue),tuple(v.clone()for v in state))
                assert y==output and fingerprint(copy0)==saved
            follow,done=say([r[7]for r in batch],post)
            assert fingerprint(state)==initial and fingerprint(post)==saved and fingerprint(anchor)==stamp
            v=dict(prefix=prefix,output=output,next=follow,initial=initial,saved=saved,done=fingerprint(done))
            if prior and p in OLD:assert v==ref["cases"][p]
            if prior and p in WORD:assert v==second["cases"][WORD[p]]
            replies[p]=v
            if len(replies)%4==0:watch()
        data[str(k)]=dict(opening=opening,before=stamp,cases=replies)
        print("PAVILION",k,t.clock.ticks,flush=True)
    return data


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and c.seal()==SCHEDULE and pr.validate()==DECK
    rev=phase=="repeat"
    start=time.monotonic();temps=[]
    def watch():
        assert sum(v.stat().st_size for v in (h/ROOT).rglob("*")if v.is_file())<2*2**30
        temps.append(fit.guard(h,start))
    watch()
    ref,phr=old.base(h,i)
    parent,model,scope=pr.prepare(h,out,i,"branch",pr.confirm(h,i,"branch"),rev,watch)
    assert model==ref["model"]and list(scope)==ref["scope"]
    net=parent.net
    first=net.switchplate
    adviser=net.threader.vote
    changed,alternate,config=continuation(h,i,ref,parent)
    check(parent)
    for a in ARMS[::(-1 if rev else 1)]:
        start=time.monotonic();temps.clear();watch()
        d=place(h,i,a)
        d.mkdir(exist_ok=True,parents=True)
        dst=d/(phase+".json")
        net["switchplate"]=changed if a in ("range","both")else first
        net.threader.vote=alternate if a in ("command","both")else adviser
        writer=cell.Talk(parent,"both")if a in ("wire","range","both")else parent
        n=sum(v.numel()for v in net.parameters())
        assert n==52733417 and not any(v.requires_grad for v in net.parameters())
        state=fingerprint(net.state_dict())
        cfg=dict(seed=i,arm=a,n=n,model=state,gate=fingerprint(net.switchplate.state_dict()),
            receiver=fingerprint(net.threader.state_dict()),parent=pin(ref),phrase=pin(phr),**config,
            deck=SCHEDULE,code=code(),engine=str(torch.__version__))
        if dst.exists():
            v=read(dst)
            assert pin(v["proof"])==v["stamp"]and v["proof"]["cfg"]==cfg
            if rev:assert read(d/"exam.json")["proof"]==v["proof"]
        else:
            if a=="both":check(writer)
            before=writer.clock.ticks
            order=pr.challenge(writer,rev,watch)
            earlier=pr.prompts.record(writer,rev,watch)
            if a=="parent":
                assert order==scope[1]and earlier==ref["earlier"]
            tests=simulate(writer,rev,watch,(ref,phr)if a=="parent"else None)
            proof=dict(cfg=cfg,earlier=earlier,scope=[scope[1],order],data=tests,steps=writer.clock.ticks-before)
            assert state==fingerprint(net.state_dict())
            if rev:assert proof==read(d/"exam.json")["proof"]
            watch()
            mark=pin(proof)
            save(dst,dict(proof=proof,stamp=mark,seconds=time.monotonic()-start,
                          peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
            print("PAVILION",i,phase,a,proof["steps"],mark[:12],round(time.monotonic()-start,2),flush=True)
        net["switchplate"]=first
        net.threader.vote=adviser
        assert fingerprint(net.state_dict())==model["model"]


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for key in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(key),sys.argv[3])
