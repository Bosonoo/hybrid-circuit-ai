"""WORDSPOT. Replay contacts from the frozen PROMPTBOOK writers. No answer is fed back."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordspot_cell as cell
import bookcloth_cell as ordinary
import promptbook_run as base
from bookcloth_say import freeze
from promptbook_cases import BRANCH,deck,pin
from promptbook_run import sha,torch,fingerprint,fit,save,read,rows
from report import output


def files():
    return {**base.files(),"wordspot_cell":sha(Path(cell.__file__)),"wordspot_probe":sha(Path(__file__))}


def path(home,i):
    assert i in (1,2,3)
    return base.folder(home,i).parent.parent/"v2wordspot28"/str(i)


def verify_signal(net,sig,snap):
    result=(sig@net.relay.book.t()).topk(2,dim=-1)
    out=torch.where(result.values[:,:,0]>result.values[:,:,1],result.indices[:,:,0],-1)
    if snap is not None:
        assert freeze(sig)==snap["signals"]and out.tolist()==snap["lexical"]
    return out.tolist()


def decode(ids,lex,roles):
    def hit(h,s):
        values=[*lex.ids(s),3]
        assert len(values)<=5
        return int(ids[h:h+len(values)]==values)
    return tuple(hit(k*5,s)for k,s in enumerate(roles))


def receipt(home,i):
    d=base.folder(home,i)
    paper,=[r for r in rows("runs","promptbook")if r["seed"]==i]
    x,y=(read(d/(name+".json"))for name in ("exam","repeat"))
    obj=x["proof"]
    assert pin(obj)==x["stamp"]==y["stamp"]==paper["exam"]and obj==y["proof"]
    assert obj["files"]==base.files()and paper["repeat"]==sha(d/"repeat.json")
    assert obj["deck"]==pin(deck())==base.PIN
    return obj


def probe(t,ref,rev,guard):
    net=t.net
    def see(lines):
        return tuple(v.to("cuda")for v in t.surface.lines(lines))
    data=[]
    def inspect(bank,seen,past,snap):
        memory,(sig,mode),(_,focus,q),kept,prime,marks,gain=r=ordinary.contact(
              net.floor,net.threader,bank,seen,past,"both")
        assert freeze(memory)==snap["bank"]and freeze(q)==snap["input"]
        assert freeze(kept[:,:64].contiguous())==snap["subject"]
        assert freeze(kept[:,64:].contiguous())==snap["trace_word"]
        assert marks[0].argmax(1).tolist()==snap["choice"]
        assert prime is not None
        ids=verify_signal(net,sig,snap)
        return r,ids
    for offset in base.old.order((0,12),rev):
        block=deck()[offset:offset+12]
        log=ref["events"][str(offset)]
        start=net.floor.initial(len(block))
        (bank,_,_,past,*_),_=inspect(start,see([z[0]for z in block]),cell.empty(start),log["received"])
        before=fingerprint((bank,past))
        for b in base.old.order(BRANCH,rev):
            guard()
            k=BRANCH.index(b)
            snap=log["tasks"][b]
            x=see([z[2][k][0]for z in block])
            neutral,ids=inspect(bank,x,past,snap["output"])
            after,(_,mode),(prob,focus,q),next_,prime,marks,gain=neutral
            _,later=inspect(after,see([z[3]for z in block]),next_,snap["next"])
            for view in base.old.order(cell.VIEWS,rev):
                changed=cell.contact(net.floor,net.threader,bank,x,past,"both",view=view)
                current,(s,condition),(p,weights,query),kept,send,decisions,borrow=changed
                assert all(torch.equal(a,z)for a,z in zip((current,condition,p,query,kept,send,*decisions,borrow),
                        (after,mode,prob,q,next_,prime,*marks,gain),strict=True))
                assert torch.equal(s[:,5:],neutral[1][0][:,5:])
                lead=verify_signal(net,s,snap["output"]if view=="ordinary"else None)
                if view=="ordinary":assert torch.equal(weights,focus)and lead==ids
                where=weights.argmax(1).tolist()
                words=x[2].sum(1).tolist()
                for n,(_,subjects,answers,_)in enumerate(block):
                    tool,who,site=decode(lead[n],t.lex,subjects[0])
                    aux=decode(later[n],t.lex,subjects[1])
                    choice=answers[k][1]
                    data.append(dict(j=n+offset,branch=b,view=view,target=choice,tool=tool,who=who,
                         site=site,all_three=tool*who*site,current=snap["output"]["choice"][n],
                         read=snap["output"]["location"][n],n=words[n],position=where[n],
                         next_primary=snap["next"]["choice"][n],next_item=aux[0],
                         next_person=aux[1],next_site=aux[2],signal=pin(lead[n]),actual=pin(ids[n]),
                         equal=int(lead[n]==ids[n])))
            assert before==fingerprint((bank,past))
    return sorted(data,key=lambda u:(u["j"],BRANCH.index(u["branch"]),cell.VIEWS.index(u["view"])))


@torch.no_grad()
def run(home,out,i,mode):
    d=path(home,i)
    assert d.resolve()==d and mode in ("exam","repeat")
    d.mkdir(parents=True,exist_ok=True)
    dest=d/(mode+".json")
    if dest.exists():
        obj=read(dest)
        assert obj["proof"]["files"]==files()and pin(obj["proof"])==obj["stamp"]
        return
    start=time.monotonic()
    temps=[]
    def guard():
        temps.append(fit.guard(home,start))
        assert torch.cuda.max_memory_allocated()<6.5*2**30 and time.monotonic()-start<3600
        assert sum(z.stat().st_size for z in d.parent.rglob("*")if z.is_file())<2**30
    guard()
    held=receipt(home,i)
    actor,baseline,anchor=base.anchor(home,out,i)
    assert baseline==held["model"]and anchor==held["base"]
    entries=probe(actor,held,mode=="repeat",guard)
    assert fingerprint(actor.net.state_dict())==baseline["model"]
    proof=dict(seed=i,model=baseline["model"],files=files(),exam=pin(held),items=entries)
    if mode=="repeat":assert read(d/"exam.json")["proof"]==proof
    guard()
    save(dest,dict(proof=proof,stamp=pin(proof),peak=torch.cuda.max_memory_allocated(),
                   seconds=time.monotonic()-start,warm=max(temps)))
    print("WORDSPOT",mode,i,len(entries),pin(proof)[:12],round(time.monotonic()-start,1),flush=True)


def grade(home):
    import wordspot_counts as metrics
    trials=[];runs=[]
    for i in (1,2,3):
        d=path(home,i)
        if not (d/"repeat.json").exists():continue
        x,y=[read(d/(z+".json"))for z in ("exam","repeat")]
        p=x["proof"]
        assert p==y["proof"]and p["files"]==files()and p["exam"]==pin(receipt(home,i))
        assert pin(p)==x["stamp"]==y["stamp"]
        values=[dict(seed=i,**z)for z in p["items"]]
        runs.append(dict(seed=i,model=p["model"],parent=p["exam"],source=pin(files()),items=pin(values),
             probe=pin(p),repeat=sha(d/"repeat.json"),seconds_ms=round((x["seconds"]+y["seconds"])*1000),
             warm=max(x["warm"],y["warm"]),peak=max(x["peak"],y["peak"])))
        trials.extend(values)
    for k,v in dict(runs=runs,trials=trials,**metrics.total(runs,trials)).items():
        for j in range(0,len(v),648):output(f"wordspot_{k}_{j//648+1:03d}.csv",v[j:j+648])
    metrics.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    if sys.argv[3]=="grade":grade(home)
    else:
        for i in sys.argv[4:]:run(home,out,int(i),sys.argv[3])
