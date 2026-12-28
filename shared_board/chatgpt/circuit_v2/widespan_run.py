"""WIDESPAN. Branch the same unprompted state, changing only two relative-position biases."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordfront_run as ref
from wordfront_run import fit,torch,parts,contact,yes,decode,order,fingerprint,sha,pin,save,read,rows
import widespan_cases as trial
from widespan_cases import prompts,labels,deck,FIRST,PANELS,PAIRS,WINDOW,audit
METHODS=("normal","sham","previous","forward")
STAMP="c4a216ec91a803a1e95dff06e67c672fe8dcd1fb1a222867d60d7e7100a363e4"
ROOT="v2widespan28"


def code():
    return dict(base=pin(ref.code()),cases=sha(Path(trial.__file__)),study=sha(Path(__file__)))


def place(h,i):
    assert h.is_dir()and h==h.resolve()and i in (1,2,3)
    p=h/ROOT/str(i)
    assert p==p.resolve()and not any((q/".git").exists()for q in (p,*p.parents))
    return p


def guard(h,t0):
    assert time.monotonic()-t0<3600 and ref.shutil.disk_usage(h).free>17*2**30
    assert sum(q.stat().st_size for q in (h/ROOT).rglob("*")if q.is_file())<2**30


def current(stack,lines,state,method):
    m=stack[-1]
    lag=m.gap
    saved=lag.clone()
    assert lag.numel()==2*WINDOW+1
    if method!="normal":
        sign=-1 if method=="previous"else 1
        a=WINDOW+3*sign
        b=WINDOW+4*sign if method!="sham"else a
        lag[a]=saved[b]
        lag[b]=saved[a]
    try:
        first,after,_=contact(stack,lines,state)
    finally:
        lag.copy_(saved)
    assert torch.equal(lag,saved)
    return first,after


def measure(stack,j,panel,state,method):
    batch=deck()[j:j+12]
    s=stack[2]
    lines=[prompts(j+b)[panel]for b in range(len(batch))]
    first,after=current(stack,lines,state,method)
    mid=fingerprint(after)
    later,final,_=contact(stack,[z[7]for z in batch],after)
    assert mid==fingerprint(after)
    # Derive diagnostic labels only after all contacts are complete.
    goal=[x[6][0]for x in batch]
    other=[x[6][1]for x in batch]
    selected=decode(s,first[1][0])
    right=yes(s,selected,goal)
    wrong=yes(s,selected,other)
    end=yes(s,decode(s,later[1][0]),other)
    route,start,scores,sites,_,readout,hold,signal=first[-1]
    early=yes(s,decode(s,signal),goal)
    command=first[5][0].argmax(1)
    links=scores.softmax(2)
    focus=start.softmax(1)
    assert links.isfinite().all()and sites.isfinite().all()
    results=[]
    for b,x in enumerate(batch):
        def quantity(q):return round(float(q)*1.e6)
        v,tools,marks,t,f=labels(j+b,panel)
        w,r=tools[t],marks[t]
        hits=[int(scores[b,u].argmax()==k)for u,k in zip(marks,tools)]
        rival=scores[b,r].clone()
        rival[w]=-float("inf")
        results.append(dict(j=j+b,panel=panel,words=len(v),gap=r-w,prompt=pin(lines[b]),
             query=int(f>=0 and start[b].argmax()==f),available=int(f>=0),
             focus=quantity(focus[b,f])if f>=0 else -1,
             matched=hits[t],both=hits[0]*hits[1],first=hits[0],last=hits[1],
             weight=quantity(links[b,r,w]),gap_score=quantity(scores[b,r,w]-rival.max()),
             idle=int(links[b,r].argmax()==links.shape[-1]-1),target=quantity(sites[b,w]),
             peak=int(sites[b].argmax()==w),command=int(command[b]==0),choice=int(command[b]),
             read=int(readout[b,0]>0.),protect=int(hold[b,0]>0.),tool=int(right[b,0]),
             separate=int(early[b].all()),internal=int(right[b].all()),other=int(wrong[b].all()),
             later=int(end[b,2]),response=pin(selected[b].tolist())))
    return dict(before=fingerprint(state),request=fingerprint(first),mid=mid,
                later=fingerprint(later),last=fingerprint(final),items=results)


@torch.no_grad()
def run(h,out,i,phase):
    start=time.monotonic()
    assert phase in ("exam","repeat")and audit()==(STAMP,33,51)
    rev=phase=="repeat"
    d=place(h,i)
    d.mkdir(exist_ok=True,parents=True)
    guard(h,start)
    f=d/(phase+".json")
    stack,cfg=parts(h,out,i)
    cfg.update(deck=STAMP,code=code(),offset=[round(float(v)*1.e6)for v in stack[-1].gap])
    if f.exists():
        old=read(f)
        assert old["proof"]["cfg"]==cfg and old["stamp"]==pin(old["proof"])
        if rev:assert old["proof"]==read(d/"exam.json")["proof"]
        return
    tasks=[(j,p)for j in range(FIRST,96,12)for p in PANELS]
    records={}
    for j in order(range(FIRST,96,12),rev):
        _,state,_=contact(stack,[x[5]for x in deck()[j:j+12]])
        stamp=fingerprint(state)
        for p in order(PANELS,rev):
            m={k:measure(stack,j,p,state,k)for k in order(METHODS,rev)}
            assert m["normal"]==m["sham"]and stamp==fingerprint(state)
            records[j,p]=m
        guard(h,start)
    assert cfg["reader"]==fingerprint(stack[-1].state_dict())
    proof=dict(cfg=cfg,batches=[records[k]for k in tasks])
    if rev:assert proof==read(d/"exam.json")["proof"]
    save(f,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start))
    guard(h,start)
    print("WIDESPAN",i,phase,pin(proof)[:16],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    fit.setup()
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
