"""CABSHIFT. Frozen-state diagnosis on the recorded MILEPOST conversations.

python -I -B cabshift.py INPUTS TRIALS 1 named
python -I -B cabshift.py INPUTS TRIALS 1 implied
Original full tapes and the deterministic model restoration are compulsory.
"""
from pathlib import Path
import sys,subprocess,time,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import milepost as study
from milepost import o,m

GROUPS=("bottom","upper","rivet","rolling","goal","pen")
WIDTHS=(2560,12800,6145,6176,258,258)
BITS=tuple(1<<j for j in range(6))
SWAPS=(0,*BITS,3,12,48,63)
LAYOUT=12*((640,640),)+((6144,1),(6144,32),(128,128,1,1),(128,128,1,1))
TESTS=tuple((k,b)for k in ("live","there")for b in range(64))+tuple(("swap",b)for b in SWAPS)


def path(out,i,a):
    assert i in (1,2,3)and a in study.ARMS
    f=out/f"v2cabshift{i}"/a
    assert f.resolve()==f and f.is_relative_to(out)
    return f


def groups(torch,layout,device):
    assert tuple(map(tuple,layout))==LAYOUT
    assert WIDTHS==tuple(map(sum,(sum(list(LAYOUT[:2]),()),sum(list(LAYOUT[2:12]),()),*LAYOUT[12:])))
    flags=torch.tensor(BITS,device=device)
    labels=torch.arange(64,device=device)
    each=flags.repeat_interleave(torch.tensor(WIDTHS,device=device))
    take=(labels[:,None]&each[None,:])!=0
    assert take.shape==(64,28197) and not take[0].any() and take[-1].all()
    assert torch.equal(take,~take.flip(0))
    return take


def trial(clock,mask,ids,letters,block,old,flags,reverse):
    from seafold_read import freeze,torch
    legs=o.t.seats()[2]
    qs=o.t.pack(ids,2,0)
    first=[list(qs[j])for j,k in block]
    explicit=[o.prompt(ids,o.named(*legs[k][:2]))for j,k in block]
    ask=[o.prompt(ids,o.ASK[0].format(o.label(legs[k][1]).lower()))for j,k in block]
    assert all(q==ask[j^1]for j,q in enumerate(ask))
    responses,_,live=o.reply(clock,mask,first)
    _,cold=clock.advance([[0]for pair in block])
    donor=live.reshape(6,2,-1).flip(1).reshape_as(live)
    assert torch.isfinite(live).all() and torch.isfinite(cold).all()
    assert torch.equal(cold,cold[:1].expand_as(cold))
    initial=tuple(map(freeze,(live,cold,donor)))
    for j,item in enumerate(old):
        assert responses[j]==item["replies"]["first"] and freeze(live[j])==item["saved"]
    measured={}
    for k,bits in (reversed(TESTS) if reverse else TESTS):
        other=donor if k=="swap"else cold
        state=torch.where(flags[bits],other,live)
        chosen,_,_=o.reply(clock,mask,explicit if k=="live"else ask,state)
        if bits in (0,63):
            which={"live":("live","separate"),"there":("there","empty0"),"swap":("there","there")}[k][int(bits>0)]
            inv=int(bits==63 and k=="swap")
            assert all(row==old[j^inv]["replies"][which]for j,row in enumerate(chosen))
        measured[k,bits]=chosen
    assert tuple(map(freeze,(live,cold,donor)))==initial and len(measured)==len(TESTS)
    return [[measured[key][j]for key in TESTS]for j in range(len(block))]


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
        flags=groups(torch,clock.layout,"cuda")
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
                layout=clock.proof,ticks=clock.ticks,records=answers)
        if rev:assert result==w.read(d/"exam.json")["proof"]
        seconds=time.monotonic()-begin
        assert seconds<7200
        r.s.note(f,dict(proof=result,seconds=seconds,peak=peak,maximum=max(heat)))
        print("CABSHIFT",i,a,phase,clock.ticks,w.stamp(result),round(seconds,2),flush=True)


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
    if sys.argv[1:]==["test"]:
        import torch
        take=groups(torch,LAYOUT,"cpu")
        assert len(TESTS)==139 and len(set(TESTS))==139
        for j,b in enumerate(BITS):
            assert int(take[b].sum())==WIDTHS[j]
        print("All six partitions, masks, complements and control counts verified")
    else:
        src,out=map(Path,sys.argv[1:3])
        i=int(sys.argv[3])
        if sys.argv[5:6]==["child"]:run(src,out,i,sys.argv[4],sys.argv[6])
        else:supervise(src,out,i,sys.argv[4:])
