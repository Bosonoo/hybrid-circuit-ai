"""WORLDSCHOOL. Free answers on the circuit's own trajectories. Local tapes only."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
from collections import Counter
from collections import defaultdict
import re
import sys
import time
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worldschool_cases as c
import worldschool_train as fit
from worldschool_train import w,b,guard,note
from seafold_read import Clock,answer,freeze
import foreshadow_grade as score
from seafold_verify import decode


def checkpoints(home,seed,arm,n):
    net,layer,rest=fit.base(home,seed)
    ref=dict(seed=seed,arm=arm,n=n,parent=w.PARENTS[seed-1],active=w.CHANGE)
    if arm=="parent":
        assert n==0
        out=home/f"v2worldschool{seed}"/"parent"
        out.mkdir(exist_ok=True)
    else:
        assert n in fit.CHECKS
        out=home/f"v2worldschool{seed}"/arm
        record=w.read(out/"fit.json")
        course=w.read(out/"course.json")
        group=fit.signature(seed,arm,course,rest)
        assert record["spec"]==group and record["restored"]==10
        p=out/f"step{n}.pt"
        ticket=w.read(p.with_suffix(".json"))
        assert w.digest(p)==ticket["file"]
        doc=torch.load(p,map_location="cpu",weights_only=True)
        assert doc["group"]==group and doc["history"]==record["history"][:n]
        layer.load_state_dict(doc["layer"])
        assert w.flat(layer)==ticket["params"] and w.flat(net,layer)==rest
        if n==fit.TOTAL:assert w.flat(net)==record["combined"]
        ref.update(receipt=ticket["file"],course=group["course"])
    return out,net,ref


def query(clock,legal,lines,state,budget,noise):
    if budget==12 or noise is not None:
        return answer(clock,legal,lines,state,noise)
    # Same greedy protocol for the longer one-sentence explanation.
    assert budget==32 and state is not None
    prob,state=clock.advance(lines,state)
    start=freeze(state)
    ids=[]
    bad=[]
    live=torch.ones(12,dtype=torch.bool)
    for _ in range(budget):
        assert torch.isfinite(prob).all()
        chosen=prob.masked_fill(~legal,-torch.inf).argmax(-1)
        ids.append(torch.where(live,chosen,-1))
        bad.append(live&~legal[prob.argmax(-1)])
        clock.x[:,0].copy_(chosen)
        logits=clock.one()
        state=torch.where(live[:,None].to(state.device),logits[:,4096:],state)
        clock.buf.copy_(state)
        prob=logits[:,:4096].cpu().clone()
        clock.ticks+=1
        live=live&chosen.ne(3)
        if not live.any():break
    return dict(start=start,end=freeze(state),ids=torch.stack(ids,1).tolist(),
                bad=torch.stack(bad,1).sum(1).tolist()),state


def grade_reason(turn,gold,correct_route):
    # Only the route with its positive condition is the goal. Use reference
    # solely to identify that route, not to require the teacher's wording.
    ref=score.c.words(gold)
    v=score.c.words(turn["text"])
    # "so take" explains the decision by eliminating the wrong route.
    # Read the intended route from the first question's reference in all cases.
    assert correct_route in ref
    candidates=[x for x in c.m.WAYS if x[0]==correct_route]
    assert len(candidates)==1
    key,bad,good=candidates[0]
    if turn["reason"]!="end" or key not in v or good not in v:return 0
    # Check local negation and an assertion that this same route is blocked.
    if re.search(r"\b(?:not|never|no)\s+(?:\w+\s+)?"+good+r"\b"," ".join(v)):return 0
    if re.search(r"\b"+key+r" (?:is |looks |remains |seems |was )?"+bad+r"\b"," ".join(v)):return 0
    return 1


def evaluate_case(case,tok,decoded):
    ref=case["story"]
    bits=[]
    failures=[]
    info={k:case[k] for k in ("key","mode","j","twin","family")}
    silence=extra=closed=0
    chosen=""
    for j,((kind,_,goal),r) in enumerate(zip(case["turns"],decoded,strict=True)):
        if kind=="story":
            # Fixed deck overlap is calculated once later against all free stories.
            stats=score.action(tok,ref,r,(set(),set(),set()))
            ok=stats["event"]
            chosen=score.c.name(r["text"],ref["setup"]+" "+ref["ask"][0])
            for k in ("event","rigorous","ordered","role","tool","signal","structure","triple","own",
                      "first","any_stem","words","lines","repeats"):
                info[k]=int(stats[k])
            info["story_hash"]=w.stamp(r["ids"])
        elif kind=="name":
            ok=info["own"]*score.grade.short(r,chosen)
            words=score.c.words(r["text"])
            info["starts"]=int(info["own"]and bool(words)and words[0]==chosen)
        elif kind=="quiet" or not goal:
            silence+=1
            ok=int(r["reason"]=="end"and not r["ids"])
            extra+=int(not ok)
        elif kind=="why":
            ok=grade_reason(r,goal,case["turns"][0][2])
            info["template"]=score.grade.short(r,goal)
        else:ok=score.grade.short(r,goal)
        if kind in ("job","hello","name","why"):info[kind]=int(ok)
        bits.append(int(ok))
        if not ok:failures.append(kind)
        closed+=int(r["reason"]=="end")
    return dict(info,attempts=len(bits),right=sum(bits),bits=bits,complete=int(all(bits)),final=bits[-1],
                first_error=failures[0]if failures else "ok",silence=silence,unwanted=extra,
                closed=closed,blocked=sum(r["blocked"]for r in decoded),receipt=w.stamp(decoded))


def plans(home,book,short):
    ids=b.encoder(home)
    whole=c.earlier()+c.fresh()
    assert b.seal(whole)==fit.DECK and len(whole)==864
    cards=[c.card(whole[k:k+12],ids,book)for k in range(0,len(whole),12)]
    assert b.seal(cards)=="74cc22a4f202d55d417afc3bff5a38369b656ff237050aa89feaba947ec51374"
    return [(j,whole[j*12:j*12+12],p)for j,p in enumerate(cards)if j<4 or not short]


def evaluate(clock,book,tok,legal,deck,reverse):
    noise=torch.tensor(book["noise"],dtype=torch.float64)
    assert noise.shape==(192,24)
    item={}
    group=defaultdict(list)
    for j,batch,cards in (reversed(deck)if reverse else deck):
        live=None
        traces=[]
        answers=[]
        for t,lines in enumerate(cards):
            kind=batch[0]["turns"][t][0]
            budget=192 if kind=="story"else 32 if kind=="why"else 12
            randoms=None
            if kind=="story":
                if batch[0]["key"]=="legacy":
                    randoms=noise[:,12:]if batch[0]["mode"]=="far"else noise[:,:12]
                else:
                    randoms=noise[:,[entry["j"]for entry in batch]]
            response,live=query(clock,legal,lines,live,budget,randoms)
            traces.append(response)
            answers.append(list(decode(response,tok,legal,budget)))
        rows=[evaluate_case(r,tok,reply)for r,reply in zip(batch,zip(*answers),strict=True)]
        item[str(j)]=dict(rows=rows,trace=traces)
        if j%12==0:print("exam",j,"ticks",clock.ticks,flush=True)
        if j%20==0:guard(Path(os.environ["CIRCUIT_V2_HOME"]))
    old={}
    for j in (range(1,-1,-1)if reverse else range(2)):
        record={}
        for k in range(4):
            lines=book["retained"][k][12*j:12*j+12]
            record[str(k)]=answer(clock,legal,lines,None)[0]
        score.old(group,{},tok,legal,("retained",0,j),record)
        old[str(j)]=record
    group["old"].sort(key=lambda v:(v["task"],v["j"]))
    assert len(group["old"])==96
    return dict(items=item,retained=old,old=group["old"])


def totals(result):
    bins=defaultdict(Counter)
    pairs=defaultdict(list)
    for item in result["items"].values():
        for r in item["rows"]:
            key=r["key"]
            suffix=key+"_"+r["mode"]
            d=bins[suffix]
            d["n"]+=1
            for k in ("attempts","right","complete","final","event","role","tool","first","words","signal",
                      "name","starts","job","hello","structure","ordered","rigorous","closed","unwanted",
                      "silence","blocked","why","template"):
                d[k]+=r.get(k,0)
            if key!="legacy":pairs[(suffix,r["j"])].append(r)
    for (key,_),pair in pairs.items():
        assert len(pair)==2 and {z["twin"]for z in pair}=={0,1}
        bins[key]["pairs"]+=1
        bins[key]["both"]+=int(all(z["complete"]for z in pair))
        bins[key]["final_pair"]+=int(all(z["final"]for z in pair))
    for r in result["old"]:
        d=bins["prior_"+r["task"]]
        d["n"]+=1
        d["complete"]+=r["exact"]
    return {k:dict(v)for k,v in sorted(bins.items())}


@torch.no_grad()
def run(home,seed,arm,n,phase):
    assert phase in ("exam","repeat")
    begin=time.monotonic()
    dest,net,ref=checkpoints(home,seed,arm,n)
    return examine(home,seed,arm,n,phase,dest,net,ref,begin)


@torch.no_grad()
def examine(home,seed,arm,n,phase,dest,net,ref,begin,short=None):
    again=phase=="repeat"
    if short is None:short=n in (100,300)
    prefix="eval%d_"%n
    out=dest/(prefix+phase+".json")
    if out.exists():
        print("already saved",out.name,w.digest(out))
        return
    folder=home/f"v2seafoldcourse{seed}"
    book=w.read(folder/"queries.json")
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    legal=torch.tensor(book["legal"],dtype=torch.bool)
    deck=plans(home,book,short)
    clock=Clock(net,"cuda")
    before=w.flat(net)
    temps=[guard(home)]
    result=evaluate(clock,book,tok,legal,deck,again)
    temps.append(guard(home))
    assert w.flat(net)==before
    tallies=totals(result)
    code={k:w.digest(Path(__file__).with_name(k+".py"))for k in
          ("worldschool_cases","worldschool_read","seafold_read","foreshadow_grade","incharacter_grade")}
    pro=dict(ref=ref,whole=before,method=code,check=clock.proof,calls=clock.ticks,
             input=w.stamp(book),summary=tallies,history=w.stamp(result))
    save=dest/(prefix+"responses.json")
    if not save.exists():
        assert not again
        note(save,result)
    assert w.read(save)==result
    pro["file"]=w.digest(save)
    if again:
        assert w.read(dest/(prefix+"exam.json"))["proof"]==pro
    duration=time.monotonic()-begin
    note(out,dict(proof=pro,seconds=duration,heat=temps))
    z=tallies["legacy_return"]
    print("scores",seed,arm,n,phase,z["job"],z["event"],z["name"],z["complete"],
          sum(r.get("both",0)for k,r in tallies.items()if k.split("_")[0]in c.m.LESSONS[1:]),
          round(duration,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5])
