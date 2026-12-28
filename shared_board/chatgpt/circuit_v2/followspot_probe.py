"""FOLLOWSPOT. Matched frozen author with a changed 128-current goal before delivery."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import overture_probe as parent
import followspot_current as pick
from overture_probe import (archive,c,torch,read,save,pin,rows,sha,fingerprint,fit,deck,
    BRANCH,PAIRS,DECK,region,beginning,numbers,read_prefix,freeze,original)


def scripts():
    return {**parent.scripts(),**pick.run.code(),**{k:sha(Path(__file__).with_name(k+".py"))
             for k in ("followspot_current","followspot_probe")}}


def path(home,i):
    assert i in (1,2,3)
    d=home/"v2followspot28"/str(i)
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    return d


def previous(home,i,old):
    a="contrast"
    r,=[x for x in rows("runs","overtureprobe")if x["seed"]==i and x["arm"]==a]
    d=parent.path(home,i,a)
    x,y=[read(d/f"{k}.json")for k in ("exam","repeat")]
    p=x["proof"]
    assert p==y["proof"]and pin(p)==x["digest"]==y["digest"]==r["exam"]
    assert r["replay"]==sha(d/"repeat.json")and p["files"]==parent.scripts()
    assert p["exam"]==pin(old)and p["deck"]==DECK and r["items"]==pin(p["items"])
    return {tuple(q[k]for k in ("j","pair","side","level")):q
            for q in p["items"]if q["method"]=="own"}


@torch.no_grad()
def run(home,out,i,phase):
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    def order(seq):return list(seq)[::-1]if rev else seq
    start=time.monotonic()
    d=path(home,i)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/(phase+".json")
    old=original(home,i,"contrast")
    baseline=previous(home,i,old)
    assert len(baseline)==672
    reader,key=pick.reader(home,i)
    if dest.is_file():
        r=read(dest)
        p=r["proof"]
        assert r["digest"]==pin(p)and p["files"]==scripts()and p["old"]==pin(old)and p["reader"]==key
        if rev:assert p==read(d/"exam.json")["proof"]
        return
    temps=[]
    def guard():
        temps.append(fit.guard(home,start))
        assert sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())<2**30
        assert time.monotonic()-start<3600 and torch.cuda.max_memory_allocated()<6.5*2**30
    guard()
    t,model=archive.act(home,out,i,"contrast")
    assert model==old["model"]and pin(c.cases(t.lex))==DECK
    held=region(t.clock)
    allowed=t.allowed.cpu()
    reader.cuda()
    result={}
    for k in order((0,12)):
        block=deck()[k:k+12]
        obs=old["events"][str(k)]
        received,s=t.say([r[0]for r in block],None,limit=128,variant="both")
        assert received==obs["received"]and fingerprint(s)==obs["anchor"]
        states={}
        traces={}
        for q in order(range(8)):
            past=obs["tasks"][BRANCH[q]]["output"]
            lines=[r[2][q][0]for r in block]
            states[q]=beginning(t,s,lines,past)
            traces[q]=pick.trace(t,reader,lines,states[q][0][:,held])
        assert fingerprint(s)==obs["anchor"]
        for h in order(range(len(PAIRS))):
            checks=[c.pair(t.lex,j,h)for j in range(k,k+12)]
            prefix=[x["prefix"]for x in checks]
            for side in order(range(2)):
                current,rival=PAIRS[h][::(-1 if side else 1)]
                name=BRANCH[current]
                point=obs["tasks"][name]["output"]
                body=states[current]
                snapshot=fingerprint(body)
                views=pick.currents(traces[current],traces[rival])
                for view in order(pick.MODES):
                    guard()
                    other=body[0].clone()
                    other[:,held]=views[view]
                    method="own"if view=="native"else"swap"
                    r,state=read_prefix(t,body,other,point,method,prefix)
                    delta=(views[view]-views["native"]).abs().amax(1).tolist()
                    size=views[view].norm(dim=1).tolist()
                    for b,x in enumerate(checks):
                        yes,no=x["choices"][::(-1 if side else 1)]
                        for pos,level in enumerate(("raw","final")):
                            j=k+b
                            dist=freeze(r[b,pos])
                            stats=numbers(r[b,pos],yes,no,allowed)
                            if view=="native":
                                prev=baseline[j,h,side,level]
                                assert prev["state"]==state and prev["distribution"]==dist
                                assert all(prev[u]==v for u,v in stats.items())
                            row=dict(seed=i,j=j,pair=h,side=side,group=x["group"],branch=name,
                               method=view,level=level,lead=len(prefix[b]),given=pin(prefix[b]),case=pin(x),
                               yes=yes,no=no,current=freeze(views[view][b]),size=round(size[b]*1.e9),
                               delta=round(delta[b]*1.e9),state=state,distribution=dist,**stats)
                            result[j,h,side,view,level]=row
                assert fingerprint(body)==snapshot
        assert fingerprint(s)==obs["anchor"]
    assert len(result)==672*len(pick.MODES)and fingerprint(t.net.state_dict())==model["model"]
    assert pick.digest(reader.cpu().state_dict())==key["model"]
    data=[result[k]for k in sorted(result)]
    proof=dict(seed=i,files=scripts(),model=model["model"],reader=key,deck=DECK,old=pin(old),
                ticks=t.clock.ticks,items=data)
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard()
    save(dest,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-start,
                   peak=torch.cuda.max_memory_allocated(),warm=max(temps)))
    print("FOLLOWSPOT",i,phase,len(data),pin(proof)[:12],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (sys.argv[4:][::-1]if sys.argv[3]=="repeat"else sys.argv[4:]):
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
