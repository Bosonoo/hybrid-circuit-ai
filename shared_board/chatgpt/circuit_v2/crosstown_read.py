"""Independent examiner for CROSSTOWN. No training or answer choices before generation.
python -I -B crosstown_read.py INPUTS RETURNS OUTPUT SEED ARM exam
Use a new process and 'repeat' to recheck in reverse order. All paths stay private.
"""
from pathlib import Path
import os,sys,gc,time,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosstown_pack as pack
import crosstown_core as model
from crosstown_core import w,torch,c
import tramline_read as tr
import campfire_run as story
from campfire_run import blue,guard,Clock,Tokenizer,grade,totals,note


def site(arc,i,arm):
    d=arc/f"v2crosstown{i}"
    if (d/arm/"return.json").is_file():return d/arm
    live=[p.parent for p in d.glob(f"leased_{arm}_*/return.json")]
    assert len(live)==1
    return live[0]


def identity(inputs,arc,i,arm):
    assert i in (1,2,3)and arm in (*pack.ALLOW,"baseline")
    ref=dict(seed=i,split=arm,parent=w.PARENTS[i-1],active=0,whole=w.PARENTS[i-1],n=0)
    source=inputs/f"v2seafoldcourse{i}"
    curve=None
    net=model.create(source,i,"open")
    if arm!="baseline":
        d=site(arc,i,arm)
        raw=bytearray()
        info=pack.verify(d,i,arm,raw)
        fit=w.read(d/"fit.json")
        ref.update(n=model.END,whole=info["whole"],recipe=w.stamp(fit["config"]),file=w.digest(d/"return.json"),
                   active=fit["config"]["protocol"]["active"],fit=w.digest(d/"fit.json"))
        assert sys.byteorder=="little"and len(raw)==4*w.AMOUNT
        x=torch.frombuffer(raw,dtype=torch.float32)
        start=0
        with torch.no_grad():
            for q in net.parameters():
                q.copy_(x[start:start+q.numel()].view(q.shape))
                start+=q.numel()
        assert start==w.AMOUNT and w.flat(net)==info["whole"]
        del x,raw
        curve=fit["curve"]
    assert w.flat(net)==ref["whole"]
    net.requires_grad_(False).eval()
    blue.fast.enable(False)
    return net,ref,curve


def causal(clock,home,ids,tok,mask,d,again):
    story.fixture()
    cards=[story.inputs(story.c.rows(j),ids)for j in (0,1)]
    assert cards==[story.inputs([{k:x[k] for k in ("story","discuss")}for x in story.c.rows(j)],ids)
                   for j in (0,1)]
    draws=torch.from_numpy(story.c.noise())
    out={}
    for j in ((1,0)if again else (0,1)):
        out[str(j)]=story.produce(clock,mask,draws,cards[j],again,home)
        guard(home)
    cases=grade(out,tok,mask)
    tape=d/"voices.json"
    if not tape.is_file():
        assert not again
        note(tape,out)
    assert w.read(tape)==out and len(cases)==24
    return dict(cases=story.CASES,noises=story.RANDOM,passed=w.stamp(cards),file=w.digest(tape),
                contents=w.stamp(out),items=cases,summary=totals(cases))


def exam(home,net,ref,d,phase,curve):
    i=ref["seed"]
    again=phase=="repeat"
    book=w.read(home/f"v2seafoldcourse{i}"/"queries.json")
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=blue.b.encoder(home)
    letters=c.stations(ids)
    assert mask[letters].all() and mask[3] and c.c.seal(model.make_inputs(ids))==pack.STIMULUS
    clock=Clock(net,"cuda")
    panels={}
    if curve is not None:
        for j in (range(3,-1,-1)if again else range(4)):
            lines=c.pack(ids,2,j)
            panels[str(j)]=dict(question=c.c.seal(lines),reply=tr.reply(clock,lines,mask))
        gold=[letters[v]for v in c.labels("decay")[2]]
        for z in panels.values():z["score"]=tr.test(z["reply"],gold)
        res=c.c.measure(curve,panels["0"]["score"]["raw"])
        stability=c.c.stability(curve,res)
    else:
        res,stability={},{}
    sealed=d/("routes_"+phase+".json")
    result=dict(ref=ref,panels=panels,criteria=res,stability=stability)
    if not sealed.exists():
        note(sealed,result)
    assert result==w.read(sealed)
    if again:assert result==w.read(d/"routes_exam.json")
    print("route checks",i,ref["split"],phase,[panels[str(j)]["score"]["complete"]
          for j in range(len(panels))],flush=True)
    guard(home)
    old=blue.old.evaluate(clock,book,tok,mask,[],again)
    marks=blue.old.totals(old)
    assert sum(v["n"]for v in marks.values())==96
    tape=d/"old.json"
    if not tape.exists():
        assert not again
        note(tape,old)
    assert old==w.read(tape)
    # The exact writer used for the rule is also tested with free answers in the
    # ordinary and story studies. Generation is driven only by emitted tokens.
    calls=clock.ticks
    fire=causal(clock,home,ids,tok,mask,d,again)
    witness=dict(layout=clock.proof,calls=calls,additional_calls=clock.ticks-calls)
    del clock
    gc.collect()
    torch.cuda.empty_cache()
    guard(home)
    blue.daily(home,i,ref["n"],phase,d,net,ref)
    daily=w.read(d/f"ordinary{ref['n']}_{phase}.json")["proof"]
    assert daily["ref"]==ref and daily["whole"]==w.flat(net)==ref["whole"]
    programs=("crosstown_read","crosstown_core","crosstown_pack","tramline_read","tramline_cases",
              "grover_cases","campfire_cases","campfire_run","blueleaf_read","seafold_read","seafold_verify",
              "worldschool_read","incharacter_grade","incharacter_cases","foreshadow_grade")
    return dict(ref=ref,clock=witness,panels=panels,result=res,stability=stability,retained=marks,
                old_file=w.digest(tape),ordinary=daily["summary"]["all"],ordinary_proof=w.stamp(daily),
                fire=fire,scripts={k:w.digest(Path(__file__).with_name(k+".py"))for k in programs})


@torch.no_grad()
def run(home,arc,out,i,arm,phase):
    assert phase in ("exam","repeat")
    assert not any((x/".git").exists()for x in (out,*out.parents))
    d=out/f"v2crosstown_eval{i}"/arm
    d.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    temperature=guard(out)
    net,ref,curve=identity(home,arc,i,arm)
    path=d/(phase+".json")
    if not path.exists():
        proof=exam(home,net,ref,d,phase,curve)
        if phase=="repeat":assert w.read(d/"exam.json")["proof"]==proof
        note(path,dict(proof=proof,seconds=time.monotonic()-start,temperatures=[temperature,guard(out)]))
    x=w.read(path)["proof"]
    assert x["ref"]==ref and x["scripts"]["crosstown_read"]==w.digest(Path(__file__))
    if phase=="repeat":assert x==w.read(d/"exam.json")["proof"]
    print("CROSSTOWN",i,arm,phase,x["result"],[x["panels"][str(j)]["score"]["complete"]
          for j in range(len(x["panels"]))],x["ordinary"]["complete"],x["fire"]["summary"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(*map(Path,sys.argv[1:4]),int(sys.argv[4]),*sys.argv[5:])
