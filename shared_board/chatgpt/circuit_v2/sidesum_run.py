"""SIDESUM. Test the author's arithmetic before assigning blame to interruptions."""
from pathlib import Path
from time import monotonic
import os
import sys
import re
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookstand_run import open_only,room,w
from heldvoice_run import ASIDE,PANELS,SITE,notes
from incharacter_cases import short
import seafold_read as r

SUMS=((2,3),(1,3),(2,4),(2,5),(3,5),(3,6))
DIGITS="zero one two three four five six seven eight nine".split()
OTHER=(("Please say hello.","hello"),("Say hello.","hello"),("Say the word five.","five"),
       ("What day follows Monday?","tuesday"),("What comes after Monday?","tuesday"),
       ("What comes after Tuesday?","wednesday"),("What is one plus one?","two"),
       ("What is two plus two?","four"),("How many days are in a week?","seven"),
       ("What is two plus three? Just say the number in words.","five"),
       ("Before we go on, what is two plus three? Just say the number in words.","five"),
       ("What is three plus two? One word.","five"))


def queries(f):
    if f==3:return OTHER
    result=[]
    for a,b in SUMS:
        for x,y in ((a,b),(b,a)):
            p,q=DIGITS[x],DIGITS[y]
            line=(f"What is {p} plus {q}?",f"Add {p} and {q}. Reply in one word.",f"{x} + {y} = ?")[f]
            result.append((line,DIGITS[a+b]))
    return result


def text_codes(tokenizer,line):
    return [n+8 for n in tokenizer.encode(line).ids]


def outcome(tok,seq,gold):
    pieces=[n for n in seq if n>=0]
    text=short(tok.decode([n-8 for n in pieces if n>=8]))
    stop=int(pieces[-1]==3)
    t=str(DIGITS.index(gold))if gold in DIGITS else gold
    return dict(ended=stop,blank=int(not text),reply=w.stamp(text),words=len(text.split()),
                word=int(text==gold)*stop,digit=int(text==t)*stop,
                mention=int(any(x in (gold,t)for x in re.findall("[a-z]+|[0-9]+",text))))


def measure(clock,tok,mask,tests,prior=None):
    clean=prior is None
    turn=[[1,*text_codes(tok,q),3,2]for q,_ in tests]
    inputs=[[0,*q]for q in turn]if clean else turn
    record,end=r.answer(clock,mask,inputs,prior)
    raw,state=clock.advance(inputs,prior)
    assert r.freeze(state)==record["start"]and r.freeze(end)==record["end"]
    logits=raw.masked_fill(~mask,-torch.inf)
    correct=[]
    for j,(_,desired)in enumerate(tests):
        reply=record["ids"][j]
        assert reply[0]==int(logits[j].argmax())
        row=outcome(tok,reply,desired)
        row.update(invalid=record["bad"][j],target=w.stamp(desired))
        for key,spelling in (("upper",desired.capitalize()),("lower",desired),("space"," "+desired)):
            p=text_codes(tok,spelling)
            k=p[0]
            row[key]=dict(id=k,allowed=int(all(mask[x]for x in p)),pieces=len(p),
                     rank=1+int((logits[j]>logits[j,k]).sum()),prob=float(logits[j].double().softmax(-1)[k]))
        correct.append(row)
    return dict(initial=r.freeze(prior)if not clean else "",start=record["start"],end=record["end"],
             issued=w.stamp(record),inputs=w.stamp(inputs),rows=correct)


def scripts():
    return {name:w.digest(Path(__file__).parent/(name+".py"))for name in
            ("sidesum_run","heldvoice_run","seafold_read","interlude_cases","incharacter_cases","bookstand_cell")}


@torch.inference_mode()
def run(h,a,i,phase):
    assert i in (1,2,3) and phase in ("exam","replay")and sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and a in ("barebriefbase","onceballadlarge","bareequalres")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=monotonic()
    earlier=h/("v2bookstand"+a+str(i))
    assert w.read(earlier/"restore.json")["proof"]==w.read(earlier/"build.json")["proof"]
    p=h/("v2sidesum"+a+str(i))
    room.wait_disk(h)
    if phase=="exam":p.mkdir(exist_ok=True)
    policy,_,metadata=open_only(earlier)
    clock=r.Clock(policy.clock.net,"cpu")
    tok=policy.sensor.source.tokenizer
    mask=policy.mask
    assert queries(0)[0]==(ASIDE,"five")
    data=dict(actor=a,seed=i,files=scripts(),policy=metadata["policy"],mask=r.freeze(mask),
              setup=w.digest(earlier/"restore.json"),clean=[],branches={})
    for j in range(4):data["clean"].append(measure(clock,tok,mask,queries(j)))
    probe=[(ASIDE,"five")]*12
    empty=measure(clock,tok,mask,probe)
    assert all(z["reply"]==data["clean"][0]["rows"][0]["reply"]for z in empty["rows"])
    data["reset"]=empty
    # Present reports using exactly the prior clock convention. The first
    # has no trailing boundary until a new owner line arrives.
    for f,d in (PANELS if phase=="exam"else reversed(PANELS)):
        room.wait_disk(h)
        key=f+"_"+str(d)
        reports=notes(f,d,0)[0]
        _,base=clock.advance([[0,1,*text_codes(tok,line)]for line in reports])
        _,initial=clock.advance([[3]for _ in SITE],base)
        data["branches"][key]=measure(clock,tok,mask,probe,initial)
        for k in range(4):
            first,more,aside,_=notes(f,d,k)
            assert first==reports and aside==[ASIDE]*12
            _,previous=clock.advance([[3,1,*text_codes(tok,q),3]for q in more],base)
            record=measure(clock,tok,mask,probe,previous)
            record["context"]=r.freeze(base)
            data["branches"][key+"_"+str(k)]=record
        assert measure(clock,tok,mask,probe)==empty
        print(a,i,phase,key,clock.ticks,round(monotonic()-t,2),flush=True)
    if phase=="replay":assert w.read(p/"exam.json")["proof"]==data
    q=p/(phase+".json")
    if q.exists():assert w.read(q)["proof"]==data
    else:w.write(q,dict(proof=data,ticks=clock.ticks,seconds=monotonic()-t))


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
