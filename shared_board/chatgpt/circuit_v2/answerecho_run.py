"""ANSWERECHO. Re-enter one pre-answer state, vary only the efferent token feedback."""
from pathlib import Path
from time import monotonic
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import firsttell_run as other
import braidr_run as initial
from braidr_run import c,w,fit,data,tokenizer,cards,readback,Clock,freeze,draw,record,prepare

ORIG=("twice","once","gru")
NEW=("forward","reverse")
ARMS=ORIG+NEW
MASKS=dict(actual=0,opposite=2,similar=3,absent=0)
QUESTIONS=dict(voice="Which job did you say? One word.",world="Which job can help? One word.")
NECK=c.FIELD+c.RANK+1


def site(h,i,k):
    assert k in ARMS and i in (1,2,3)
    return h/f"v2answerecho{i}"/k


def src(h,i,k):
    return (initial if k in ORIG else other).root(h,i,k)


def trace(x):
    return freeze(x[:,:NECK]),freeze(x[:,NECK:])


def sequence(block,hide=False):
    lines=[]
    for row in block["ids"]:
        words=[q for q in row if q>=0]
        assert words and row[:len(words)]==words and (words[-1]==3 or len(words)==12)
        assert all(j>=8 for j in words[:-1])
        actual=words if not hide else [j for j in words if j==3]
        lines.append([2]+actual)
    return lines


def branch(clock,tok,mask,noise,state,deck,facts,d,k,back,quick):
    source=d^MASKS[k]
    row=facts[d]
    chosen=sequence(facts[source]["job"],k=="absent")
    entry=freeze(state)
    _,after=clock.advance(chosen,state)
    assert freeze(state)==entry==row["job_post"]["acquired"]
    if k=="actual":assert freeze(after)==row["job"]["end"]
    assert trace(after)[0]==trace(state)[0]
    result=dict(echo=w.stamp(chosen),lengths=[len(r)-1 for r in chosen],
                before=entry,after=freeze(after),field=trace(after)[0],change=trace(after)[1])
    greet=deck[1]
    x,result["hello_post"]=prepare(clock,tok,greet,after)
    result["hello"],ready=draw(clock,mask,x)
    result["afterhello"]=trace(ready)[0]
    if k=="actual":
        assert result["hello_post"]==row["hello_post"]and result["hello"]==row["hello"]
    def ask(q):
        pieces=[j+8 for j in tok.encode(q).ids]
        assert readback(tok,pieces)==q
        return [[1,*pieces,3,2]for _ in range(12)]
    frozen=freeze(ready)
    for col in tuple(QUESTIONS)[::-1]if back else QUESTIONS:
        contact,result[col+"_post"]=prepare(clock,tok,ask(QUESTIONS[col]),ready)
        result[col],_=draw(clock,mask,contact)
        assert freeze(ready)==frozen
    start,result["story_post"]=prepare(clock,tok,deck[2],ready)
    result["askfield"]=trace(start)[0]
    if k=="actual":assert result["story_post"]==row["story_post"]
    if not quick:
        result["story"],tail=draw(clock,mask,start,noise)
        end,result["name_post"]=prepare(clock,tok,deck[3],tail)
        result["name"],_=draw(clock,mask,end)
        if k=="actual":
            assert all(result[u]==row[u]for u in ("story","name_post","name"))
    return result


@torch.no_grad()
def run(h,i,k,phase):
    data.check(h)
    assert phase in ("check","exam","replay")
    quick=phase=="check"
    again=phase=="replay"
    start=monotonic()
    source=src(h,i,k)
    older,ref=[w.read(source/(n+".json"))["proof"]for n in ("exam","replay")]
    assert older==ref and ref["seed"]==i and ref["arm"]==k
    root=site(h,i,k)
    root.mkdir(parents=True,exist_ok=True)
    file=root/(phase+".json")
    assert not file.exists() and (quick or (root/"check.json").exists())
    if again:assert (root/"exam.json").exists()
    net,book,extra,policy=(initial if k in ORIG else other).load(h,i,k)
    tok=tokenizer(h)
    deck=cards(tok,book,extra)
    noise=torch.tensor(book["noise"],dtype=torch.float64)[:,:12]
    assert noise.shape==(192,12)
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    clock=Clock(net,"cpu")
    assert policy.items()<=ref.items()
    assert (ref["clock"],ref["deck"],ref["width"])==(clock.proof,w.stamp(deck),clock.buf.size(1))
    spec=dict(seed=i,arm=k,policy=w.stamp(policy),seen=w.digest(source/"replay.json"),
              params=ref["total"],net=ref["net"],dim=ref["width"],prompts=w.stamp(QUESTIONS),
              scores=freeze(noise),script=w.digest(Path(__file__)),parents={},saved={},panels={})
    if not quick:
        chk=w.read(root/"check.json")["proof"]
        assert all(spec[z]==v for z,v in chk.items()if z not in ("parents","saved","panels","steps"))
        spec["check"]=w.digest(root/"check.json")
    order=-1 if again else 1
    states={}
    prior={}
    cases=tuple(range(4))
    for d in cases[::order]:
        name="return_"+str(d)
        panel=source/(name+".json")
        assert w.digest(panel)==ref["panels"][name]
        spec["parents"][name]=w.digest(panel)
        prior[d]=w.read(panel)
        assert len(deck[name])==4
        state,link=prepare(clock,tok,deck[name][0])
        assert link==prior[d]["job_post"]
        speech,after=draw(clock,mask,state)
        assert speech==prior[d]["job"]
        _,same=clock.advance(sequence(speech),state)
        assert torch.equal(same,after)
        if quick:
            states[d]=state
        else:
            tile=root/("state"+str(d)+".npy")
            if not tile.exists():
                assert not again
                with tile.open("xb")as fp:np.save(fp,state.cpu().numpy(),allow_pickle=False)
            restored=torch.from_numpy(np.load(tile,allow_pickle=False))
            assert torch.equal(state,restored)
            spec["saved"][name]=w.digest(tile)
            states[d]=restored
    for d in ((0,)if quick else cases[::order]):
        name="return_"+str(d)
        data.free(h)
        trials={}
        for which in tuple(MASKS)[::order]:
            values=branch(clock,tok,mask,noise,states[d],deck[name],prior,d,which,again,quick)
            trials[which]=values
            path=root/(which+str(d)+".json")
            if not quick:
                if again:assert path.exists()
                spec["panels"][path.stem]=record(path,values)
            else:spec["panels"][path.stem]=w.stamp(values)
            print("ANSWERECHO",i,k,phase,d,which,clock.ticks,round(monotonic()-start,2),flush=True)
        for f in ("field","afterhello","askfield"):
            assert len({r[f]for r in trials.values()})==1
        for p in ("hello_post","voice_post","world_post","story_post"):
            for q in ("mass","post","permission","field","drive"):
                assert all(v[p][q]==trials["actual"][p][q]for v in trials.values())
    assert w.flat(net)==ref["net"]
    spec["steps"]=clock.ticks
    if again:assert spec==w.read(root/"exam.json")["proof"]
    fit.write(file,dict(proof=spec,seconds=monotonic()-start))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
