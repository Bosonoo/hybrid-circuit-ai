"""SHUTTLE. Reconstruct the mixing floor transient without changing any output."""
from pathlib import Path
import sys,os,time,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import shuttle_counts as stats
import broadloom_scores as bs
import commonroom_scores as cs
import selvedge
from broadloom_scores import base,wire,train,w,runner,case,torch,read,score
from commonroom_scores import c,freeze
from loom_cell import ADDR,BODY
from tokenizers import Tokenizer


def keys(s,seq):
    return torch.stack([s.word(a)[BODY:BODY+ADDR]for a in seq])/math.sqrt(ADDR)


def source(task,k,line,v):
    # These labels are only for the post-hoc address substitution.
    if task=="write":
        item=v[2][0]if k!=4 else v[0][4].split()[3].rstrip("?")
    else:
        words={w for w,_ in base.m.Surface.parse(line)}
        pool=w.EXAM[0 if k==5 else 1]
        (item,)=words.intersection(pool)
    assert item in {u for u,_ in base.m.Surface.parse(line)}
    return item


def hearing(f,s,xs,steps,task):
    memory=f.initial(12)
    values=[]
    for k,(message,ref)in enumerate(zip(zip(*xs),steps,strict=True)):
        z=s.lines(message)
        action=f(memory,z)
        selvedge.verify(action,z,ref)
        after,mode,spelling,query=action
        assert ref["mode"]==mode[:,:3].argmax(1).tolist()
        values.append((memory,query,mode,spelling,ref))
        memory=after
    assert len(values)==6
    return values


def assay(i,f,s,task,data,proof,tok,mask):
    out=[]
    for j in range(0,len(data),12):
        item=data[j:j+12]
        if task=="write":
            rec=proof["scores"][str(j//12)]["arms"]["joint"]["steps"]
            moments=(1,2,4,3)
        else:
            rec=proof["serial"]["rows"][str(j//12)]["events"]
            moments=(1,3,5)
        results=hearing(f,s,[v[0]for v in item],rec,task)
        start=results[1][0]
        for kind,k in zip((*stats.QUESTIONS,"story"),moments):
            bank,q,mode,trace,ref=results[k]
            anchor=keys(s,[source(task,k,v[0][k],v)for v in item])
            cosine=(q*anchor).sum(1)
            def both(store,address):
                proposal,paths=f.return_signal(store,address,mode)
                return paths
            reads=both(bank,q)
            lifted=both(bank,anchor)
            initial=both(start,q)
            first=both(start,anchor)
            story=kind=="story"
            if story:
                prev=results[2][1]
                taps=torch.stack([reads,reads,lifted,initial,first,both(bank,prev),both(start,prev)])
                targets=torch.stack([s.desired([v[1][idx]for v in item]) for idx in (1,2)],1)
            else:
                idx=int(kind=="implied")
                taps=torch.stack([trace,reads[:,idx],lifted[:,idx],initial[:,idx],first[:,idx]])
                targets=s.desired([v[1][k]for v in item])
            predicted=f.spell(taps).argmax(-1)
            ok=((predicted==targets)|(targets<0)).flatten(2).all(-1).int()
            for b,v in enumerate(item):
                if task=="write":
                    spoken=cs.take(ref,b,c.LIMIT[k],mask)[0]
                else:
                    spoken=score.outcome(ref,b,mask)[0]
                if story:
                    hit=cs.score(tok,rec,mask,v,b)["consistent"]
                else:
                    hit=int(spoken==list(s.ids(v[1][k]))+[3])
                bits=ok[:,b].tolist()
                if not story:bits.extend([0,0])
                flags=dict(zip(stats.CONTROL,[hit,*bits],strict=True))
                out.append(dict(seed=i,task=task,kind=kind,j=j+b,
                    cosine=round(cosine[b].item()*10000),mode=ref["mode"][b],
                    empty=int(spoken==[3]),**flags))
    return out


@torch.no_grad()
def run(home,out):
    assert sys.flags.isolated and not sys.flags.optimize
    assert os.environ["CIRCUIT_V2_HOME"]==str(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    acc=[];index=[]
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    for i in range(1,4):
        d=cs.api.directory(out,i)
        if not (d/"repeat.json").is_file():continue
        now=time.monotonic()
        base.guard(out,now)
        loc=train.root(out,"prior")
        parent,s=base.setup(home,i)
        floor,ref=train.load(loc,s,i)
        meta,bl=score.authenticate(loc,i,"normal",runner)
        _,cm,a,b=cs.load_pair(out,i)
        pin=cm["pin"]
        assert pin["checkpoint"]==bl["pin"]["current"]==ref
        assert pin["prior"]==wire.stamp(bl)
        mask=read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"]
        assert pin["mask"]==bl["pin"]["mask"]==freeze(torch.tensor(mask,dtype=torch.bool))
        serial=w.paired(i)
        write=c.deck(i)
        assert case.old.digest(serial)==train.PINS[i-1]
        assert case.old.digest(write)==cs.job.PINS[i-1]==pin["tests"]
        events=assay(i,floor,s,"serial",serial,bl,tok,mask)+assay(i,floor,s,"write",write,cm,tok,mask)
        assert time.monotonic()-now<3600 and len(events)==480
        base.guard(out,now)
        print("SHUTTLE",i,len(events),wire.stamp(events)[:16],flush=True)
        acc+=events
        index.append(dict(seed=i,serial=meta["proof"],write=wire.stamp(cm),floor=ref["net"],
                    parent=wire.PARENTS[i-1],measurement=wire.stamp(events),code=wire.digest(Path(__file__)),
                    count=wire.digest(Path(stats.__file__))))
        del parent,s
    assert acc
    score.export(dict(items=acc,index=index,summary=stats.totals(acc),findings=stats.change(acc)),"shuttle")
    stats.test()


if __name__=="__main__":run(*map(Path,sys.argv[1:3]))
