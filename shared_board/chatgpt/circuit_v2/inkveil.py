"""INKVEIL. Which part of the writer's own activity interferes with its next answer?

Adapted from cabshift.py for the same saved MILEPOST tapes. No weight changes.
python -I -B inkveil.py INPUTS TRIALS 1 named implied
"""
from pathlib import Path
import sys,subprocess,time,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cabshift as base
from cabshift import study,m,o,LAYOUT

ORIGIN=("native","empty","rest","mean","half","residual")
DURING=("sham","mute","word","context")
MODES=ORIGIN+DURING
TESTS=tuple((q,name,swap)for q in ("live","there")for name in MODES for swap in (False,True))
VALUE=slice(-258,-130)


def path(out,i,a):
    assert i in (1,2,3)and a in study.ARMS
    f=out/f"v2inkveil{i}"/a
    assert f.resolve()==f and f.is_relative_to(out)
    return f


def carve(questions,alternative):
    """Only the single segment found by comparing examiner question strings."""
    splits=set()
    assert len(questions)==len(alternative)
    for p,q in zip(questions,alternative):
        assert len(p)==len(q)
        j,=[j for j,(x,y)in enumerate(zip(p,q))if x!=y]
        assert 0<j<len(p)-1
        splits.add(j)
    spot,=splits
    return spot


def calibrate(clock,letters):
    from seafold_read import torch,freeze
    assert len(set(letters))==len(letters)==23 and tuple(clock.layout)==LAYOUT
    raw=[]
    for batch in (list(letters[:12]),list(letters[12:])+[letters[0]]):
        _,st=clock.advance([[0,1,3,2,k,3]for k in batch])
        raw.append(st[:,VALUE].clone())
    all_rows=torch.cat(raw)
    assert torch.equal(all_rows[0],all_rows[-1])
    x=all_rows[:-1].clone()
    mean=x.double().mean(0).float()
    assert x.abs().max()<=1 and mean.abs().max()<=1 and torch.isfinite(x).all()
    var=(x.double()-mean.double()).square().mean()
    avg=x.double().square().mean()
    pair=torch.pdist(x.double().cpu())
    summary=dict(contacts=freeze(x),average=freeze(mean),spread=float(var),power=float(avg),
                 separation=float(pair.median()),smallest=float(pair.min()),distinct=int((pair>0).sum()))
    return x,mean,summary


def conditional(clock,mask,questions,place,state,value,gate):
    """Change read availability inside the question. Preserve the trace for the answer."""
    from tramline_read import choice,torch
    for active,span in zip(gate,(slice(None,place),slice(place,place+1),slice(place+1,None))):
        state[:,VALUE]=value if active else 0.
        prob,state=clock.advance([p[span]for p in questions],state)
        assert torch.equal(state[:,VALUE],value if active else torch.zeros_like(value))
    state[:,VALUE]=value
    # Same two-piece scoring as ONWARD. No proposed response was used as evidence.
    raw,rt=choice(prob)
    token,tt=choice(prob.masked_fill(~mask,-torch.inf))
    after,down=clock.advance([[v]for v in token.tolist()],state)
    last,lt=choice(after.masked_fill(~mask,-torch.inf))
    assert torch.isfinite(prob).all() and torch.isfinite(after).all()
    clock.advance([[x]for x in last.tolist()],down)
    return torch.stack([raw,rt,token,tt,last,lt],1).tolist()


def trial(clock,mask,ids,letters,block,old,calibration,reverse):
    from seafold_read import freeze,torch
    x,mean,_=calibration
    legs=o.t.seats()[2]
    qs=o.t.pack(ids,2,0)
    first=[list(qs[j])for j,k in block]
    explicit=[o.prompt(ids,o.named(*legs[k][:2]))for j,k in block]
    ask=[o.prompt(ids,o.ASK[0].format(o.label(legs[k][1]).lower()))for j,k in block]
    assert all(q==ask[j^1]for j,q in enumerate(ask))
    spot=carve(explicit,ask)
    assert all(q[spot]==ids(" there")[0]for q in ask)
    responses,_,live=o.reply(clock,mask,first)
    _,cold=clock.advance([[0]for pair in block])
    assert torch.isfinite(live).all() and torch.isfinite(cold).all()
    initial=tuple(map(freeze,(live,cold,x,mean)))
    assert torch.count_nonzero(cold[:,VALUE])==0
    for j,item in enumerate(old):
        assert responses[j]==item["replies"]["first"] and freeze(live[j])==item["saved"]
    true=live[:,VALUE]
    assert true.abs().max()<=1
    def flipped(v):return v.reshape(6,2,-1).flip(1).reshape_as(v)
    result={}
    for q,mode,swap in (reversed(TESTS) if reverse else TESTS):
        prompts=explicit if q=="live"else ask
        state=live.clone()
        y=flipped(true)if swap else true
        if mode in DURING:
            gate=dict(sham=(1,1,1),mute=(0,0,0),word=(0,1,0),context=(1,0,1))[mode]
            chosen=conditional(clock,mask,prompts,spot,state,y,gate)
        else:
            if mode=="rest":state[:,-130:]=cold[:,-130:]
            state[:,VALUE]={"native":y,"empty":0.,"rest":y,"mean":mean,
                             "half":y*.5,"residual":(y-mean)*.5}[mode]
            assert state[:,VALUE].abs().max()<=1
            chosen,_,_=o.reply(clock,mask,prompts,state)
        result[q,mode,swap]=chosen
    for q in ("live","there"):
        assert result[q,"native",False]==[z["replies"][q]for z in old]
        for swap in (0,1):assert result[q,"sham",swap]==result[q,"native",swap]
        for method in ("empty","mean"):assert result[q,method,0]==result[q,method,1]
    assert tuple(map(freeze,(live,cold,x,mean)))==initial
    ret=[]
    for j,line in enumerate(responses):
        answer=o.parse(line,letters)
        identical=int(torch.equal(true[j],x[answer]))if answer>=0 else -1
        ret.append(dict(same=identical,answers=[result[key][j]for key in TESTS]))
    return ret


def run(src,out,i,a,phase):
    assert phase in ("exam","repeat") and src.resolve()==src and out.resolve()==out
    assert Path(os.environ["CIRCUIT_V2_HOME"])==out
    m.split(src,out)
    d=path(out,i,a)
    d.mkdir(exist_ok=True,parents=True)
    f=d/(phase+".json")
    assert not f.exists()
    begin=time.monotonic()
    t,r=study.install(study.Input(a))
    w,torch=r.w,r.torch
    studyroot=study.dest(out,i,a)
    def read(name):return w.read(studyroot/name)["proof"]
    main=read("exam.json")
    original=read("trips_exam.json")
    assert main==read("repeat.json") and original==read("trips_repeat.json")
    assert original["source"]==w.stamp(w.read(studyroot/"forms_exam.json"))
    assert original["trips"]==w.stamp(o.cases())and original["code"]==r.scripts()
    older=base.path(out,i,a)
    control=w.read(older/"exam.json")["proof"]
    assert control==w.read(older/"repeat.json")["proof"]and control["source"]==w.stamp(original)
    assert control["tests"]==w.stamp(base.TESTS)
    rev=phase=="repeat"
    events=o.cases()
    with torch.no_grad():
        net,ref=r.identify(src,out,i,"after",studyroot)
        assert main["ref"]==ref and original["writer"]==ref["whole"]==w.flat(net)
        _,mask,letters,_,_=r.make_views(src,i)
        ids=r.blue.b.encoder(src)
        assert list(letters)==original["alphabet"]and w.stamp(mask.tolist())==original["mask"]
        clock=r.Clock(net,"cuda")
        assert clock.proof==main["layout"]
        flags=calibrate(clock,letters)
        answers=[None]*len(events)
        heat=[r.guard(out)]
        starts=range(0,len(events),12)
        for j in (reversed(starts)if rev else starts):
            block=events[j:j+12]
            history=original["records"]["original"][j:j+12]
            n=len(block)
            assert n in (6,12) and len(history)==n
            batch=lambda z:z+z[:2]*((12-n)//2)
            saved=trial(clock,mask,ids,letters,batch(block),batch(history),flags,rev)
            answers[j:j+n]=saved[:n]
            heat.append(r.guard(out))
            assert time.monotonic()-begin<7200 and max(heat)<86
        peak=torch.cuda.max_memory_allocated()
        assert peak<=t.k.LIMIT and all(answers)and w.flat(net)==ref["whole"]
        result=dict(seed=i,arm=a,writer=ref["whole"],source=w.stamp(original),
                code=w.digest(Path(__file__)),tests=w.stamp(TESTS),alphabet=list(letters),
                calibration=flags[2],control=w.stamp(control),layout=clock.proof,ticks=clock.ticks,records=answers)
        if rev:assert result==w.read(d/"exam.json")["proof"]
        seconds=time.monotonic()-begin
        assert seconds<7200
        r.s.note(f,dict(proof=result,seconds=seconds,peak=peak,maximum=max(heat)))
        print("INKVEIL",i,a,phase,clock.ticks,w.stamp(result),round(seconds,2),flush=True)


def supervise(src,out,i,arms):
    assert arms and all(a in study.ARMS for a in arms)
    data=m.inputs(out,i,"combined")
    for a in arms:
        for phase in ("exam","repeat"):
            file=path(out,i,a)/(phase+".json")
            if file.is_file():
                print("kept",a,phase,flush=True)
                continue
            cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),str(src),str(out),str(i),a,"child",phase]
            subprocess.run(cmd,input=data,check=True,timeout=7500)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    src,out=map(Path,sys.argv[1:3])
    i=int(sys.argv[3])
    if sys.argv[5:6]==["child"]:run(src,out,i,sys.argv[4],sys.argv[6])
    else:supervise(src,out,i,sys.argv[4:])
