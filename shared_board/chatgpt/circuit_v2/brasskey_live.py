"""BRASSKEYLIVE. Vectorise independent CPU visits, no shared state between rows."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streetcar_run as st
from streetcar_run import torch,pin,read,sha,save,fingerprint
from brasskey_live_cases import ARMS,WIDTH,batches,seal,tasks
from seafold_read import Clock,N
from followspotlive_cell import Pulse
from endcap_cell import Link
from workorder_cell import Talk
from loom_counts import rows
from brasskey_cell import step
import brasskey_run as contact
import hangtagr_run as tag

ROOT="v2brasskeylive28"


def place(h,i,a):
    d=h/ROOT/(a+str(i))
    assert h.is_dir()and d.resolve()==d and i in (1,2,3)and a in ARMS
    assert not any((p/".git").exists()for p in (d,*d.parents))
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2*2**30


def code():
    return dict(mobile=pin(st.code()),command=pin(contact.code()),posts=pin(tag.code()),**{
        n:sha(Path(__file__).with_name(n+".py"))for n in ("brasskey_live_cases","brasskey_live","endcap_cell","seafold_read")})


class Batch(Pulse):
    def __init__(self,author):
        assert N==WIDTH
        self.depth=12
        self.current=torch.zeros(N,1,640)
        self.v=torch.zeros(N,640)
        Clock.__init__(self,author,"cpu")
        assert self.buf.shape==(N,28357)and self.graph is None


class Language(Talk):
    def signals(self,net,layer,bank,features,past):
        return step(net.floor,layer,net.switchplate,bank,features,past,self.coupling)


def source(h,i):
    actor,rec,_,ref=st.load(h,i)
    author=actor.author
    z=author.net
    note,=[v for v in rows("runs","brasskey")if v["seed"]==i]
    assert note["gate"]==fingerprint(z.switchplate.state_dict())and note["receiver"]==fingerprint(z.threader.state_dict())
    assert note["deck"]==contact.REFERENCE==contact.syllabus(i)
    assert not any(v.requires_grad for v in z.parameters())
    other,y=tag.learn.load(h,i,"relative")
    stats,=[u for u in rows("runs","hangtagr")if u["seed"]==i and u["arm"]=="relative"]
    assert fingerprint(other.state_dict())==stats["model"]and sha(tag.place(h,i,"relative")/"repeat.json")==stats["repeat"]
    for k,v in z.switchplate.state_dict().items():
        if not k.startswith(("open.","posts.")):assert torch.equal(v,other.state_dict()[k])
    assert sum(v.numel()for v in other.posts.parameters())==891
    assert sum(v.numel()for v in z.parameters())==52733417
    return author,rec,other


def run(h,i,phase):
    assert phase in ("exam","repeat")
    reverse=phase=="repeat"
    def order(v):return list(reversed(v))if reverse else list(v)
    start=time.monotonic()
    guard(h,start)
    author,receipt,trained=source(h,i)
    z=author.net
    base=z.treadle
    posts=z.switchplate.posts
    groups=list(batches(i))
    with st.model.routed(z,"slow"):
        for a in order(ARMS):
            start=time.monotonic()
            d=place(h,i,a)
            d.mkdir(parents=True,exist_ok=True)
            loc=d/(phase+".json")
            link=a in ("forward","joint","posts")
            richer=a=="posts"
            z["treadle"]=Link(base,"forward")if link else base
            z.switchplate.posts=trained.posts if richer else posts
            t=Language(author,"both")
            t.coupling="linked"if a in ("linked","joint","posts")else"full"
            t.clock=Batch(z.writer)
            assert sum(v.numel()for v in z.parameters())==52733417
            info=dict(seed=i,arm=a,language=52733417,original=receipt["profile"]["model"],
                      source=receipt["sha"],code=code(),model=fingerprint(z.state_dict()),cohort=seal(i),
                      coupling=t.coupling,forward=int(link),relative=int(richer),engine=str(torch.__version__))
            if loc.exists():
                r=read(loc)
                assert pin(r["proof"])==r["stamp"]and r["proof"]["info"]==info
                if reverse:assert r["proof"]==read(d/"exam.json")["proof"]
            else:
                result=[None]*len(groups)
                for idx in order(range(len(groups))):
                    p,ids,n,m=groups[idx]
                    group=[tasks(i,p)[j]for j in ids]
                    history=[]
                    state=None
                    for k in range(m):
                        prompts=[q["turns"][k][1]for q in group]
                        record,state=t.say(prompts,state,limit=128)
                        assert all(v.isfinite().all()for v in state)
                        assert tuple(int(v[0].numel())for v in state)==(28357,16384,224)
                        observed=[]
                        for j in range(n,WIDTH):
                            checks=[int(u[j%n]!=u[j])for u in (
                                record["tape"]["ids"],record["attempt"],record["routes"],record["lexical"])]
                            diffs=[(v[j%n]-v[j]).abs()for v in state]
                            observed.append([j,j%n,*checks,*[int(v.count_nonzero())for v in diffs],
                                *[float(v.max())for v in diffs]])
                        history.append(dict(record=record,cue=pin(prompts),state=fingerprint(state),copies=observed))
                    result[idx]=dict(panel=p,ids=list(ids),take=n,turns=history)
                    print("BRASSKEYLIVE",i,phase,a,idx,p,n,t.clock.ticks,
                          round(time.monotonic()-start,1),flush=True)
                    guard(h,start)
                assert fingerprint(z.state_dict())==info["model"]
                proof=dict(info=info,visits=result,ticks=t.clock.ticks)
                if reverse:assert read(d/"exam.json")["proof"]==proof
                save(loc,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start))
            z.switchplate.posts=posts
            z["treadle"]=base
            assert fingerprint(z.state_dict())==receipt["profile"]["model"]
            guard(h,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        for i in sys.argv[3:]:run(Path(sys.argv[1]),int(i),sys.argv[2])
