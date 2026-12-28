"""CARGOLIVE. Single undirected language stream per history, with hypothetical copies for tests."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pavilion_run as before
import cargo_run as internal
import cargolive_cases as c
import cargolive_cell as cell
from pavilion_run import pr,torch,fit,read,sha,pin,save,fingerprint,rows,LIMIT
from cargolive_cases import ARMS,PANELS,visit,seal,deck

DECK="045805c9cc07e82d1f06a9f9dbff3b4c4761d335c2cc4b7391082a8bf312d8a7"
ROOT="v2cargolive28"


def code():
    return dict(parent=pin(before.code()),probe=pin(internal.code()),
        files=[sha(Path(v))for v in (cell.__file__,c.__file__,__file__)])


def place(h,i,a):
    p=h/ROOT/str(i)/a
    assert h.is_dir()and p==p.resolve()and i in (1,2,3)and a in ARMS
    assert not any((u/".git").exists()for u in (p,*p.parents))
    return p


def approved(h,i):
    def prior(d,k,arm):
        row,=[z for z in rows("runs",k)if z["seed"]==i and (arm is None or z["arm"]==arm)]
        x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
        assert x["proof"]==y["proof"]and row["exam"]==x["stamp"]==y["stamp"]==pin(x["proof"])
        assert sha(d/"repeat.json")==row["repeat"]
        return x["proof"]
    source=prior(before.place(h,i,"range"),"pavilion","range")
    beam=prior(internal.locate(h,i),"cargo",None)
    assert source["cfg"]["code"]==before.code()and beam["cfg"]["files"]==internal.code()
    assert source["cfg"]["gate"]==beam["cfg"]["model"]
    return source,beam


def origin(h,out,i,src,rev,watch):
    ref,phrase=before.old.base(h,i)
    t,meta,sc=pr.prepare(h,out,i,"branch",pr.confirm(h,i,"branch"),rev,watch)
    assert meta==ref["model"]and list(sc)==ref["scope"]
    reader,_,cfg=before.continuation(h,i,ref,t)
    net=t.net
    net["switchplate"]=reader
    assert fingerprint(net.state_dict())==src["cfg"]["model"]
    assert fingerprint(net.threader.state_dict())==src["cfg"]["receiver"]
    n=sum(v.numel()for v in net.parameters())
    assert n==52733417 and not any(v.requires_grad for v in net.parameters())
    old=cell.Writer(t,"normal")
    batch=deck()[48:60]
    prev=src["data"]["4"]
    first,state=old.say([x[5]for x in batch],limit=LIMIT)
    assert first==prev["opening"]and fingerprint(state[:3])==prev["before"]
    request=[x[-1]["split"][0]for x in batch]
    second,state=old.say(request,state,limit=LIMIT)
    assert second==prev["cases"]["split"]["prefix"][0]
    return t


def simulate(t,rev,watch):
    def order(v):return v[::-1]if rev else v
    data={}
    for k in order(list(range(4,8))):
        batch=deck()[12*k:12*k+12]
        cache={(): (None,(),None)}
        records={}
        for p in order(PANELS):
            text=[visit(x,p)[0]for x in batch]
            groups=list(zip(*text,strict=True))
            path=()
            for chord in groups[:-1]:
                prev,tape,stamp=cache[path]
                path=(*path,chord)
                if path not in cache:
                    out,state=t.say(list(chord),prev,limit=LIMIT)
                    if prev is not None:assert fingerprint(prev)==stamp
                    cache[path]=(state,(*tape,out),fingerprint(state))
            anchor,history,initial=cache[path]
            cue=list(groups[-1])
            y,post=t.say(cue,anchor,limit=LIMIT)
            saved=fingerprint(post)
            if p=="crowded"and k==4:
                y2,b=t.say(cue,tuple(x.clone()for x in anchor),limit=LIMIT)
                assert y2==y and saved==fingerprint(b)
            z,done=t.say([x[7]for x in batch],post,limit=LIMIT)
            assert saved==fingerprint(post)and initial==fingerprint(anchor)
            records[p]=dict(prefix=list(history),initial=initial,output=y,saved=saved,
                            follow=z,end=fingerprint(done))
            if len(records)%3==0:watch()
        assert records["crowded"]["initial"]==records["revoke"]["initial"]
        assert all(fingerprint(u)==s for u,_,s in cache.values()if s)
        print("CARGOLIVE",t.write,k,t.clock.ticks,flush=True)
        data[str(k)]=records
    return data


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and seal()==DECK
    rev=phase=="repeat"
    src,brief=approved(h,i)
    begin=time.monotonic()
    temps=[]
    def watch():
        assert sum(f.stat().st_size for f in (h/ROOT).rglob("*")if f.is_file())<2**31
        assert time.monotonic()-begin<3600 and shutil.disk_usage(h).free>=17*2**30
        temps.append(fit.guard(h,begin))
    watch()
    t=origin(h,out,i,src,rev,watch)
    for a in ARMS[::(-1 if rev else 1)]:
        begin=time.monotonic()
        temps.clear()
        watch()
        d=place(h,i,a)
        d.mkdir(parents=True,exist_ok=True)
        dest=d/(phase+".json")
        w=cell.Writer(t,a)
        cfg=dict(seed=i,arm=a,model=src["cfg"]["model"],n=52733417,
            extra=4096*int(a=="register"),parent=pin(src),probe=pin(brief),
            deck=DECK,scripts=code(),engine=str(torch.__version__))
        if dest.exists():
            b=read(dest)
            assert pin(b["proof"])==b["stamp"]and b["proof"]["cfg"]==cfg
            if rev:assert b["proof"]==read(d/"exam.json")["proof"]
            continue
        initial=w.clock.ticks
        orders=pr.challenge(w,rev,watch)
        earlier=pr.prompts.record(w,rev,watch)
        results=simulate(w,rev,watch)
        assert fingerprint(t.net.state_dict())==cfg["model"]
        proof=dict(cfg=cfg,scope=[src["scope"][1],orders],earlier=earlier,
            data=results,steps=w.clock.ticks-initial)
        if rev:assert proof==read(d/"exam.json")["proof"]
        watch()
        mark=pin(proof)
        save(dest,dict(proof=proof,stamp=mark,seconds=time.monotonic()-begin,
            peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
        print("CARGOLIVE",i,phase,a,proof["steps"],mark[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
