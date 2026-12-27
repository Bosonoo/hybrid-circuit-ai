"""SCENECHECK. The writer only sees requests, its own answers and the prior state.
python -I -B scenecheck_read.py INPUTS TRIALS exam 1/parent 1/whole
Repeat in a fresh process with 'repeat' in place of 'exam'.
"""
import sys, time, gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scenecheck_cases as c
import briar_read as r
from briar_read import w, torch, s, g, blue, guard, Clock, Tokenizer, split
from seafold_read import freeze
from incharacter_grade import sentences

FIXED="a97d6f18f0a10d632e66fff306e406e19545e13ddb656f9cd7ba19199e6150e5"
HORIZON=96


def code():
    return dict(r.stamp(), **{v:w.digest(Path(__file__).with_name(v+".py"))
                             for v in ("scenecheck_read","scenecheck_cases")})


def present(inputs,ids,opening=False):
    assert len(inputs)==12
    return [[0]*int(opening)+[1,*ids(line),3,2] for line in inputs]


def stimuli(ids):
    assert c.digest(c.deck())==FIXED
    short={(kind,z):present([v["first"] for v in c.short(kind,z)],ids,True)
           for kind in c.KINDS for z in range(2)}
    single={k:present([u]*12,ids)for k,u in dict(item=c.ITEM,quiet=c.PAUSE,**c.PREPS).items()}
    long=r.displayed("new",ids)
    return short,single,long


def solution(clock,legal,lines,state,limit=HORIZON):
    """Same masked greedy sampler as seafold_read.answer, with a larger turn budget."""
    assert state is not None and limit in (12,HORIZON)
    logits,state=clock.advance(lines,state)
    start=freeze(state)
    slots=[]
    hits=[]
    live=torch.ones(12,dtype=torch.bool)
    for _ in range(limit):
        assert torch.isfinite(logits).all()
        take=logits.masked_fill(~legal,-torch.inf).argmax(-1)
        assert legal[take].all()
        slots.append(torch.where(live,take,-1))
        hits.append(live & ~legal[logits.argmax(-1)])
        clock.x[:,0].copy_(take)
        value=clock.one()
        state=torch.where(live[:,None].to(state.device),value[:,4096:],state)
        clock.buf.copy_(state)
        logits=value[:,:4096].cpu().clone()
        clock.ticks+=1
        live=live & take.ne(3)
        if not live.any():break
    return dict(start=start,end=freeze(state),ids=torch.stack(slots,1).tolist(),
                bad=torch.stack(hits,1).sum(1).tolist()),state


def ask(clock,legal,lines,state,key):
    if key=="solution":return solution(clock,legal,lines,state)
    return s.answer(clock,legal,lines,state)


def ordered(keys,reverse):
    return tuple(reversed(keys))if reverse else keys


def generate(clock,mask,stim,reverse,check):
    short,single,long=stim
    quick={}
    for kind in ordered(c.KINDS,reverse):
        quick[kind]={}
        for z in ordered((0,1),reverse):
            check()
            first,state=s.answer(clock,mask,short[kind,z],None)
            bundle=dict(first=first)
            for task in ordered(("item","quiet","solution"),reverse):
                out,tail=ask(clock,mask,single[task],state.clone(),task)
                if kind=="known" and z==0 and task=="item":
                    trial,probe=solution(clock,mask,single[task],state.clone(),12)
                    assert trial==out and torch.equal(tail,probe)
                assert freeze(state)==first["end"]
                bundle[task]=out
            quick[kind][str(z)]=bundle
    writings={q:{} for q in c.PATHS}
    draws=torch.from_numpy(s.c.noise())
    for z in ordered((0,1),reverse):
        first,state=s.answer(clock,mask,long[z][0],None)
        for path in ordered(c.PATHS,reverse):
            check()
            shared=state.clone()
            extra=None
            if path!="direct":
                extra,shared=ask(clock,mask,single[path],shared,path)
            boundary=freeze(shared)
            record=dict(first=first,extra=extra)
            for branch in ordered(("story","discuss"),reverse):
                live=shared.clone()
                seq=[]
                for j,request in enumerate(long[z][1][branch]):
                    sample=draws if branch=="story" and j==0 else None
                    out,live=s.answer(clock,mask,request,live,sample)
                    seq.append(out)
                record[branch]=seq
                assert boundary==freeze(shared)
            writings[path][str(z)]=record
            assert freeze(state)==first["end"]
    return dict(quick=quick,writing=writings)


def reported(meta,answer):
    acts=g.action(meta,sentences(answer["text"]))
    pick=int(acts[0][2])if acts else 0
    return dict(service=int(pick==1),wrong=int(pick==2),consequence=s.ground(meta,sentences(answer["text"])),
                both_actors=int(len({a[2]for a in acts})>1),
                object=int(meta["tool"]in s.score.c.words(answer["text"])),
                possessor=int(meta["worker"].lower()in s.score.c.words(answer["text"])),
                ended=int(answer["reason"]=="end"),emitted=len(answer["ids"])+int(answer["reason"]=="end"),
                blocked=answer["blocked"])


def compare(library,tok,legal):
    def decode(row,budget=12):return list(s.decode(row,tok,legal,budget))
    brief=[]
    long=[]
    for kind in c.KINDS:
        for z in (0,1):
            sample=library["quick"][kind][str(z)]
            views=[decode(sample[k],HORIZON if k=="solution" else 12)for k in ("first","item","quiet","solution")]
            for card,(owner,thing,stop,reply)in zip(c.short(kind,z),zip(*views,strict=True),strict=True):
                out=reported(card,reply)
                who=s.exact(owner,card["worker"])
                item=s.exact(thing,card["tool"])
                quiet=int(not stop["ids"]and stop["reason"]=="end")
                brief.append(dict(kind=kind,z=z,j=card["j"],solver=who,detail=item,silent=quiet,
                    all=int(who and item and quiet and out["ended"]and out["consequence"]),
                    probe=w.stamp([owner,thing,stop,reply]),**out))
    for path in c.PATHS:
        for z in (0,1):
            tape=library["writing"][path][str(z)]
            if path=="direct":
                assert tape["extra"]is None
                extras=[None]*12
            else:extras=decode(tape["extra"],HORIZON if path=="solution" else 12)
            who=decode(tape["first"])
            act=list(zip(*(decode(v,s.c.CAP if j==0 else 12)for j,v in enumerate(tape["story"])),strict=True))
            say=list(zip(*(decode(v)for v in tape["discuss"]),strict=True))
            for card,first,reply,story,discussion in zip(c.b.panel(z),who,extras,act,say,strict=True):
                main,_,_=s.judge(card,first,story,discussion)
                planned=reported(card,reply or dict(text="",ids=[],reason="omitted",blocked=0))
                ok=int(path=="direct" or (path=="solution" and planned["consequence"]and planned["ended"]) or
                       (path=="aside" and (s.exact(reply,"4")or s.exact(reply,"four"))))
                fields=("service","wrong","both_actors","object","possessor")
                performed=reported(card,story[0])
                required={k:main[k] for k in ("words","form","cause","active","calc","final","quiet","both",
                                              "stated","named","final2","ended","tape")}
                long.append(dict(path=path,z=z,j=card["j"],**required,
                   **{k:performed[k]for k in fields},**{"pre_"+k:v for k,v in planned.items()},
                   pre_ok=ok,visit=ok*main["both"],ground=main["form"]*main["cause"],
                   failed_plan=planned["consequence"]*(1-main["cause"]),
                   shared_error=planned["wrong"]*performed["wrong"]))
    assert len(brief)==96 and len(long)==72
    return dict(brief=brief,writing=long)


def matrix(views):
    x,y,z=views
    return w.stamp([[kind,bit,x[kind,bit]]for kind in c.KINDS for bit in range(2)]+[y,z])


def run(home,i,a,phase):
    assert sys.flags.isolated and not sys.flags.optimize and i in (1,2,3)
    assert a in ("parent","short","whole","emphasis")and phase in ("exam","repeat")
    dest=home/f"v2scenecheck{i}"/a
    prior=home/f"v2briar_eval{i}"/a
    start=time.monotonic()
    rooms=[]
    def check():
        rooms.append(guard(home))
        assert time.monotonic()-start<3600
    check()
    ref=w.read(prior/"exam.json")["proof"]
    assert ref==w.read(prior/"repeat.json")["proof"] and ref["scripts"]==r.stamp()
    assert c.digest(c.deck())==FIXED
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/(phase+".json")
    if path.exists():
        assert w.read(path)["proof"]["scripts"]==code()
        if phase=="repeat":assert w.read(path)["proof"]==w.read(dest/"exam.json")["proof"]
        return
    net,receipt=r.source(home,i,a)
    assert ref["ref"]==receipt
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
    assert ref["mask"]==w.stamp(mask.tolist())
    views=stimuli(blue.b.encoder(home))
    again=phase=="repeat"
    with torch.no_grad():
        clock=Clock(net,"cuda")
        library=generate(clock,mask,views,again,check)
        assert clock.proof==ref["clock"] and w.flat(net)==receipt["whole"]
        ticks=clock.ticks
    check()
    # Fresh baseline before any scoring. Compare every request state and output.
    plain={z:{u:v for u,v in row.items() if u!="extra"}for z,row in library["writing"]["direct"].items()}
    assert w.stamp(plain)==ref["stories"]["new"]["contents"]
    assert plain==w.read(prior/"new_voices.json")
    for col in library["writing"].values():
        assert all(col[z]["first"]==plain[z]["first"]for z in ("0","1"))
    rows=compare(library,tok,mask)
    raw=r.store(dest/"responses.json",library,again)
    proof=dict(ref=receipt,study=FIXED,ticks=ticks,mask=ref["mask"],inputs=matrix(views),
               scripts=code(),results=rows,raw=raw,body=w.stamp(library),
               original=w.stamp(ref),direct=w.stamp(plain))
    if again:assert w.read(dest/"exam.json")["proof"]==proof
    check()
    s.note(path,dict(proof=proof,seconds=time.monotonic()-start,high=max(rooms)))
    print("SCENECHECK",i,a,phase,ticks,round(time.monotonic()-start,2),w.stamp(proof),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home=split(*map(Path,sys.argv[1:3]))
    assert not c.check()
    for item in sys.argv[4:]:
        seed,arm=item.split("/")
        run(home,int(seed),arm,sys.argv[3])
        gc.collect()
        torch.cuda.empty_cache()
