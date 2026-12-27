"""HEMSTITCH. Offline route and answer proposals from the original contacts."""
from pathlib import Path
import sys
import io
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hemstitch as h
import hemstitch_counts as score
from hemstitch import torch,c,m,base,wire,read,save,digest,sha

B=24
LABELS=(1,2,2,1,2,2,2,1,0)


def spelling(net,trace,target):
    out=net.spell(trace)
    assert torch.isfinite(out).all()
    vals,ids=out.topk(2,dim=-1)
    tie=((vals[:,:,0]-vals[:,:,1])<=1.e-6)&(target>=0)
    return (((ids[:,:,0]==target)|(target<0))&~tie).all(1),tie.any(1)


def paired(net,s,block,start,panel):
    # Only strings reach the policy. No answers or cue positions in its inputs.
    memory=net.initial(B)
    inputs=list(zip(*(row[0]for row in block)))
    tape=[]
    for k,turn in enumerate(inputs):
        observation=s.lines(turn)
        old=memory
        seen,mode,response,query=net(old,observation)
        if k<7:memory=seen
        # A routine no-write copy and an in-memory state serialization both
        # have to leave the result unchanged. Only branch at the same old state.
        if k==3:
            assert torch.equal(old[::2],old[1::2])
            buf=io.BytesIO()
            torch.save(old,buf)
            buf.seek(0)
            back=torch.load(buf,map_location="cpu",weights_only=True)
            assert torch.equal(back,old)
            restored=net(back,observation)
            assert all(torch.equal(u,v)for u,v in zip((seen,mode,response,query),restored))
            weights=net.activity(observation)[1]
        sham=net(old.clone(),observation)
        assert all(torch.equal(u,v)for u,v in zip((seen,mode,response,query),sham))
        zero=net(torch.zeros_like(old),observation)
        single=net(old,observation,"single")
        assert torch.equal(single[0],seen)and torch.equal(single[1],mode)
        assert torch.isfinite(seen).all() and seen.abs().max()<=1
        tape.append(((mode,response),(sham[1],sham[2]),(single[1],single[2]),(zero[1],zero[2])))
    # Marker sensitivity is read after the last commitment. It never controls a deposit.
    flags=[]
    for j in range(0,B,2):
        msgs=[inputs[3][j],inputs[3][j+1]]
        obj=c.MARKER.findall(inputs[1][j])[-1]
        is_transfer=((start+j)//2)%2
        src=obj if is_transfer else block[j][1][1]
        dest=block[j+1][1][4 if is_transfer else 5]
        pos=[c.MARKER.findall(t)for t in msgs]
        assert all(p.count(src)==p.count(dest)==1 for p in pos)
        vals=[weights[j+offset,p.index(src),p.index(dest)]for offset,p in enumerate(pos)]
        effect=float(vals[1]-vals[0])
        flags.extend([(int(abs(effect)>1e-7),round(effect*1e9))]*2)
    values={key:torch.zeros(B,dtype=torch.long)for key in
            ("exact","sham","single","zero","route","quiet","tie")}
    for k,samples in enumerate(tape):
        goal=LABELS[k]
        if goal==2:
            ideal=s.desired([t[1][k] for t in block])
        for name,(mode,response)in zip(("exact","sham","single","zero"),samples):
            assert torch.isfinite(mode).all()
            chosen=mode[:,:3].argmax(1)
            reached=chosen==goal
            top=mode[:,:3].topk(2,dim=1).values
            tie=top[:,0]-top[:,1]<=1.e-6
            reached=reached&~tie
            done=reached
            if goal==2:
                good,tied=spelling(net,response,ideal)
                done=reached&good
                tie=tie|tied
            if name=="exact":
                values["route"]+=reached.long()<<k
                values["quiet"]+=(chosen==1).long()<<k
                values["tie"]+=tie.long()<<k
            values[name]+=done.long()<<k
    for j,(flag,gap) in enumerate(flags):
        yield dict(panel=panel,j=start+j,**{key:int(b[j])for key,b in values.items()},
                   different=flag,gap_ppb=gap)


def process(net,s,i,a,reverse):
    runs=[]
    deck={k:c.cases(i,k)for k in c.VIEWS}
    assert c.pin(deck)==h.DATA[i-1][0]
    for p in (c.VIEWS[::-1]if reverse else c.VIEWS):
        batch=deck[p]
        order=range(0,len(batch),B)
        for start in (reversed(order)if reverse else order):
            assert len(batch[start:start+B])==B
            for v in paired(net,s,batch[start:start+B],start,p):
                runs.append(dict(seed=i,arm=a,**v))
    return sorted(runs,key=lambda r:(r["panel"],r["j"]))


def params():
    return dict(**h.code(),hemstitch_read=sha(Path(__file__)),
                hemstitch_counts=sha(Path(score.__file__)))


@torch.no_grad()
def exam(home,out,phase,i):
    start=time.monotonic()
    h.guard(out,start)
    core,s=base.setup(home,i)
    for a in c.ARMS:
        d=h.folder(out,i,a)
        net,summary=h.obtain(s,out,i,a)
        last=d/"step1024.pt"
        proof=dict(seed=i,arm=a,signature=params(),fit=sha(d/"fit.json"),model=sha(last),
                   state=digest(net.state_dict()),deck=h.DATA[i-1][0],parent=wire.PARENTS[i-1])
        path=d/(phase+".json")
        if path.exists():
            assert read(path)["proof"]==proof
            continue
        now=time.monotonic()
        items=process(net,s,i,a,phase=="repeat")
        evidence=score.proof(items)
        assert digest(net.state_dict())==proof["state"]and wire.flat(core)==proof["parent"]
        if phase=="repeat":
            original=read(d/"exam.json")
            assert original["proof"]==proof and original["evidence"]==evidence
            # Rows are reconstructable from the earlier copy.
            items=[]
        duration=time.monotonic()-now
        h.guard(out,start)
        save(path,dict(proof=proof,evidence=evidence,items=items,seconds=duration))
        print(phase,i,a,round(duration,1),evidence[:15],flush=True)
    h.guard(out,start)


def grade(out):
    rows=[]
    runs=[]
    for i in range(1,4):
        for a in c.ARMS:
            d=h.folder(out,i,a)
            pilot=read(d/"pre.json")
            trained=read(d/"fit.json")
            main=read(d/"exam.json")
            twin=read(d/"repeat.json")
            cfg=pilot["cfg"]
            assert cfg==trained["cfg"] and cfg["code"]==h.code()
            assert pilot["pilot"]==trained["pilot"] and trained["from_step"]==100
            assert pilot["record"]["file"]==sha(d/"step100.pt")
            assert main["evidence"]==twin["evidence"]==score.proof(main["items"])
            assert main["proof"]==twin["proof"] and main["proof"]["signature"]==params()
            assert main["proof"]["model"]==trained["record"]["file"]==sha(d/"step1024.pt")
            assert main["proof"]["state"]==trained["record"]["model"]
            assert main["proof"]["fit"]==sha(d/"fit.json")
            rows.extend(main["items"])
            runs.append(dict(seed=i,arm=a,prior=cfg["prior"],first=cfg["first"],
                       count=cfg["count"],learned=cfg["learned"],extra=cfg["extra"],
                       parent=cfg["base"],deck=cfg["deck"],lessons=cfg["lessons"],
                       resumed=pilot["pilot"],final=main["proof"]["model"],
                       preview=round(pilot["seconds"],3),fit=round(trained["seconds"],3),
                       exam=round(main["seconds"],3),repeat=round(twin["seconds"],3),
                       sources=c.pin(main["proof"]["signature"]),evidence=main["evidence"]))
    score.save_tables(rows,runs)
    score.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home,out=map(Path,sys.argv[1:3])
    phase=sys.argv[3]
    if phase=="grade":
        grade(out)
    else:
        assert phase in ("exam","repeat")
        for k in sys.argv[4:]:exam(home,out,phase,int(k))
