"""ENDCAP. Isolate the writer in a frozen PLAYHOUSE simulator package."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playhouse_desk as parent
import playhouse_visits as visitor
import endcap_cases as c
from endcap_cases import SETS,ARMS,ROLE,QUIET,pin
from endcap_cell import torch,Link,excitation
from playhouse_desk import sha,read,save,fingerprint,rows
from report import output

DECK="96c22e73267686cbf7f3ee7e82ade2076f9641ae7e00440a81c926ae167795a6"
ANCESTRY="linked"


def scripts():
    return {**parent.scripts(ANCESTRY),**{k:sha(Path(__file__).with_name(k+".py"))for k in (
       "endcap_cell","endcap_cases","endcap_run","playhouse_visits","treadle_cell","guestword_cases","bynamer_cases","byname_cases")}}


def path(home,i):
    d=home/"v2endcap28"/str(i)
    assert i in (1,2,3)and d.resolve()==d and not any((q/".git").exists()for q in (d,*d.parents))
    return d


def guard(home,start):
    assert shutil.disk_usage(home).free>17*2**30 and time.monotonic()-start<3600
    assert sum(v.stat().st_size for v in (home/"v2endcap28").rglob("*")if v.is_file())<2**30


def earlier(home,i):
    root=parent.paths(home,i,ANCESTRY)
    r,=[q for q in rows("runs","playhousedesk")if q["seed"]==i and q["arm"]==ANCESTRY]
    stamps=[q for q in rows("times","playhousedesk")if q["seed"]==i and q["arm"]==ANCESTRY]
    assert pin(stamps)==r["timeproof"]
    logs=[]
    for j in range(16):
        x,y=[root/f"{stage}{j}.json"for stage in ("exam","repeat")]
        assert sha(x)==stamps[j]["first"]and sha(y)==stamps[j]["repeat"]
        p=read(x)["proof"]
        assert p==read(y)["proof"]and pin(p)==stamps[j]["data"]and p["identity"]["hash"]==r["package"]
        logs.append(p["control"])
    return r,logs


def scored(t,name,rec,next_state,lex,old):
    # Examiner-only grading of an already completed reply.
    ids=rec["tape"]["ids"][0]
    attempt=rec["tape"]["bad"][0]
    assert ids and -1 not in ids
    ended=ids[-1]==3
    text=lex.decode(ids)
    routes=rec["routes"][0]
    assert len(ids)==len(routes)
    if old is not None:
        assert pin(rec)==old["stamp"]and text==old["text"]
        assert fingerprint(next_state)==old["state"]and attempt==old["attempts"]and ended==old["ended"]
    correct=visitor.answer(t,name,text,ended)
    cheap=name in ROLE
    accessible=prefix=0
    first=target=winner=-1
    length=0
    if cheap:
        desired=c.expected(t,name)
        true=list(lex.ids(desired))+[3]
        length=len(true)-1
        assert 1<=length<=4
        ix=5*ROLE.index(name)
        visible=rec["lexical"][0][ix:ix+5]
        accessible=int(visible[:len(true)]==true)
        prefix=int(bool(text)and text!=desired and desired.startswith(text)and not correct)
        if not correct:
            first=next((j for j,(a,b)in enumerate(zip(true,ids))if a!=b),-1)
            assert first>=0
            target=ix+2+first if first<length else 1
            winner=routes[first]
    return dict(name=name,right=correct,quiet=int(name in QUIET),said=int(bool(text)),attempt=attempt,ended=int(ended),
       short=int(cheap),width=length,available=accessible,prefix=prefix,diverge=first,target=target,winner=winner,
       characters=len(text),ticks=len(ids),record=pin(rec),spoken=pin(ids),initial=ids[0],
       trace=fingerprint(next_state),signal=rec["signals"],previous=rec["tape"]["start"])


@torch.no_grad()
def measure(home,i,phase):
    start=time.monotonic()
    folder=path(home,i)
    folder.mkdir(parents=True,exist_ok=True)
    guard(home,start)
    package,prior=earlier(home,i)
    actor,q=parent.load(home,i,ANCESTRY)
    assert q["hash"]==package["package"]
    author=actor.author
    c.validate(author.lex)
    initial=fingerprint(author.net.state_dict())
    assert q["profile"]["main"]==initial
    original=author.net.treadle
    backwards=phase=="repeat"
    def order(lst):return lst[::-1]if backwards else lst
    decks={d:c.histories(i,d)for d in SETS}
    assert pin(list(decks.values()))==DECK
    data={}
    timing={}
    for d in order(SETS):
        for mode in order(ARMS):
            then=time.monotonic()
            responses={}
            new=Link(original,mode)
            check=[]
            def observe(module,args,res):
                x,old=args
                bonus=excitation(x,old,mode)
                assert 0<=bonus.min()and bonus.max()<=24.001
                if not x[0,-1]:
                    assert not bonus.any()
                    base=module.original(x,old)
                    assert all(torch.equal(a,b)for a,b in zip(res,base,strict=True))
                check.append(round(float(bonus.max())*1.e5))
            hook=new.register_forward_hook(observe)
            author.net["treadle"]=new
            for j in order(list(range(len(decks[d])))):
                state=None
                t=decks[d][j]
                for k,(name,line,_)in enumerate(t["turns"]):
                    check.clear()
                    raw,state=author.say([line],state,limit=128)
                    ref=prior[j][k]if d=="earlier"and mode=="normal"else None
                    stats=scored(t,name,raw,state,author.lex,ref)
                    assert check[0]==0 and len(check)==stats["ticks"]
                    responses[j,k]=dict(dataset=d,mode=mode,j=j,k=k,task=pin(t),pulse=max(check),
                            active=sum(h>0 for h in check),**stats)
                guard(home,start)
            hook.remove()
            author.net["treadle"]=original
            data[d,mode]=[responses[k]for k in sorted(responses)]
            timing[d+"_"+mode]=round(1000*(time.monotonic()-then))
            print("ENDCAP",i,phase,d,mode,len(responses),pin(data[d,mode])[:12],timing[d+"_"+mode],flush=True)
    assert initial==fingerprint(author.net.state_dict())
    result=dict(seed=i,profile=q["hash"],model=initial,panels=DECK,code=scripts(),
                turns=[q for d in SETS for a in ARMS for q in data[d,a]])
    dest=folder/(phase+".json")
    if backwards:assert result==read(folder/"exam.json")["result"]
    if dest.exists():assert result==read(dest)["result"]
    else:save(dest,dict(result=result,digest=pin(result),timing=timing,seconds=time.monotonic()-start))
    guard(home,start)


def report(home):
    import endcap_counts as counts
    table=dict(runs=[],timing=[],items=[])
    for i in (1,2,3):
        folder=path(home,i)
        if not (folder/"repeat.json").exists():continue
        package,_=earlier(home,i)
        x,y=[read(folder/(s+".json"))for s in ("exam","repeat")]
        result=x["result"]
        assert result==y["result"]and x["digest"]==y["digest"]==pin(result)
        assert result["profile"]==package["package"]and result["code"]==scripts()and result["seed"]==i
        assert result["panels"]==DECK
        records=result["turns"]
        table["runs"].append(dict(seed=i,package=result["profile"],model=result["model"],deck=DECK,
                     scripts=pin(scripts()),exam=x["digest"],repeat=sha(folder/"repeat.json"),turns=pin(records)))
        for d in SETS:
            for m in ARMS:
                k=d+"_"+m
                table["timing"].append(dict(seed=i,dataset=d,mode=m,exam_ms=x["timing"][k],repeat_ms=y["timing"][k]))
        table["items"].extend(dict(seed=i,**q)for q in records)
    table.update(counts.totals(table))
    for key,seq in table.items():
        for j in range(0,len(seq),352):
            output(f"endcap_{key}_{j//352+1:03d}.csv",seq[j:j+352])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="grade":report(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        for i in sys.argv[3:]:measure(home,int(i),sys.argv[2])
