"""A1. Complete speaker, ordinary event updates, matched counterfactual questions."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from lessons import WORK,load_json,save_json,words,CODES
from guest_book import KNOWN,ACK,EMPTY,PET
from guest_panels import N,LABELS,SALT,build,verify
from paper import step
from alias_model import Linked,load
from project import Spoken
from assemble import digest
from train import setup,clock

TICKS = 20
BATCH = 48
MISSING,STALE,OTHER = "-", "s", "."
COLUMNS = ("word","mention","offer0","offer1","ended","move","ink","invented")


def event(agent,prompts,state,position,alternative=None):
    # The only intervention is on the new connection in the A1 study.
    if alternative is None:
        turn,eye = agent.observe(prompts,state)
    else:
        turn,eye = agent.exchange(prompts,state,alternative)
    replies,aux = agent.generate(turn)
    st = turn.state
    hand = position
    active = torch.zeros((len(replies),2),device=hand.device,dtype=torch.bool)
    for _ in range(TICKS):
        move,velocity,pen,st = agent.net.event(st,hand,eye,agent.motor_fixed,agent.visual)
        hand = step(hand,move,velocity)
        active |= torch.stack((move>0,pen>0),1)
    actual = [dict(said=s,ended=b,offers=v,source=m,move=a,ink=i) for s,b,v,m,(a,i) in zip(
        replies,aux["finished"],aux["read"],aux["source"],active.tolist())]
    return turn,st,hand,actual


def describe(row,result):
    pets = row["values"]
    n = len(pets)
    def kind(word):
        return str(pets.index(word)) if word in pets else STALE if word==row["stale"] else OTHER
    q = result["said"]
    ans = row["targets"]
    y = OTHER
    if result["ended"]:
        if q==EMPTY:
            y = MISSING
        elif q==KNOWN.format(v=row["stale"]):
            y = STALE
        elif q in ans:
            y = str(ans.index(q))
    options = tuple(map(kind,result["offers"]))
    if y.isnumeric() or y==STALE:
        assert y in options and len(result["source"])==1
        assert options[result["source"][0]]==y
    mentions = [kind(w) for w in words(q) if kind(w)!=OTHER]
    # A conservative false claim count. Any nonempty utterance other
    # than the expected refusal counts, even a generic acknowledgement.
    invent = bool(q.strip()) and y!=MISSING
    mark = lambda v:"1" if v else "0"
    return (y,(mentions+[OTHER])[0],*options,mark(result["ended"]),
            mark(result["move"]),mark(result["ink"]),mark(invent))


def inquiry(agent,batch,st,hand,kind,control=False,earlier=None):
    k = len(batch[0]["values"])
    b,r = len(batch),k+1
    # Keep each matched set in the SAME row of the same-size matrix
    # product. Some CPUs round rows of an incomplete tile differently.
    columns,signals,outputs = [],[],[]
    same = True
    letters = list("".join(PET))
    subset = [CODES[c] for c in letters+[t.upper() for t in letters]]
    for i in range(r):
        text = [row["queries"][i] for row in batch]
        alternate = None
        if control:
            alternate = [row["queries"][(i+1)%k if i<k else k] for row in batch]
        q,stop,pos,answers = event(agent,text,st,hand,alternate)
        if earlier is not None:
            old,last,previous = earlier[i]
            same &= (previous==answers and torch.equal(pos,last)
                     and all(torch.equal(x,y) for x,y in zip(old,stop)))
        assert q.spelling.shape[1]==2 and q.state.matrix.shape[1]==2
        signals.append(dict(vocabulary=agent.tensor(text)[...,0],select=q.select,key=q.key,
                            write=q.write,voltage=q.state.voltage,pet=q.spelling[:,:,:8,subset],
                            any_letter=q.spelling))
        columns.append(answers)
        if not control:
            outputs.append((stop,pos,answers))
    stats = {t:max(float((s[t]-signals[0][t]).abs().max()) for s in signals) for t in signals[0]}
    assert stats["vocabulary"]==0
    if earlier is not None:
        stats["identical"] = same
    return list(map(list,zip(*columns))),stats,outputs


def collect(agent,cases,k,after):
    n = len(cases[0]["values"])
    assert len(cases)==N and N%BATCH==0
    encoded = {mode:[] for mode in (("live","next","series") if k=="D" and after else ("live",))}
    stats = []
    example = {}
    counts = dict(history=0,ack=0,move=0,ink=0)
    for j in range(0,N,BATCH):
        batch = cases[j:j+BATCH]
        st = agent.net.start(BATCH)
        position = st.voltage.new_full((BATCH,2),63.5)
        history = []
        for lines in zip(*(row["history"] for row in batch)):
            _,st,position,out = event(agent,list(lines),st,position)
            counts["history"] += len(out)
            counts["ack"] += sum(x["ended"] and x["said"]==ACK for x in out)
            for key in ("move","ink"):
                counts[key] += sum(x[key] for x in out)
            if not j:
                history.append(out[0])
        if not j:
            example.update(case=cases[0],history=history)
        normal,checks,reference = inquiry(agent,batch,st,position,k)
        branches = dict(live=normal)
        if "next" in encoded:
            branches["next"],diagnosis,_ = inquiry(agent,batch,st,position,k,True,reference)
            checks["identical"] = diagnosis["identical"]
            # The sequence comes from the state before ANY of the forks.
            series = [[None]*(n+1) for _ in batch]
            for index in range(n+1):
                order = [row["order"][index] for row in batch]
                prompts = [row["queries"][z] for row,z in zip(batch,order)]
                _,st,position,out = event(agent,prompts,st,position)
                for dest,i,x in zip(series,order,out):
                    dest[i] = x
            branches["series"] = series
        del reference
        stats.append(checks)
        for mode,trials in branches.items():
            if not j:
                example[mode] = trials[0]
            encoded[mode].extend(describe(row,q) for row,qs in zip(batch,trials) for q in qs)
    packed = {mode:{c:"".join(seq) for c,seq in zip(COLUMNS,zip(*v))} for mode,v in encoded.items()}
    return dict(n=N,known=n,history=counts,checks=stats,**packed),example


@torch.inference_mode()
def evaluate(name,c,prefix="A1b",device="cpu",loader=load,session=Linked,panels=build):
    before = prefix=="A1b"
    source = "Q1R" if before else prefix
    net,meta = loader(name,c,device,source)
    assert meta["name"]==name and meta["model_hash"]==digest(net.state_dict())
    assert not net.training and net.edit.continuous
    agent = session(net,c)
    info = dict(name=name,meta=meta,prefix=prefix,started=clock(),ticks=TICKS)
    example = {}
    for k in ("D" if before else LABELS):
        cases,h = panels(int(name[1]),k)
        for row in cases:
            assert all(t.lower() not in c.inp and t not in c.out for t in row["who"]+row["values"]+[row["stale"]])
        info[k],example[k] = collect(agent,cases,k,not before)
        info[k]["inputs"] = h
        print(clock(),prefix,name,k,"finished",flush=True)
    info["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_guest_result.json",info)
    save_json(WORK/f"{prefix}_{name}_guest_examples.json",example,compact=True)


def check(d,p,c):
    verify(d,p,c)
    sample,h = build(1,"D")
    row = sample[0]
    ref = dict(said=row["targets"][1],ended=True,offers=[row["values"][1],"other"],source=[0],
               move=False,ink=False)
    assert describe(row,ref)==("1","1","1",".","1","0","0","1")
    assert describe(row,dict(ref,ended=False))[0]=="."
    assert describe(row,dict(ref,said=EMPTY,source=[]))[0]=="-"
    assert describe(row,dict(ref,said=KNOWN.format(v=row["stale"]),offers=[row["stale"],""]))[0]=="s"
    for a in "CG":
        from alias_model import Blended
        net = Blended(a,c,1).eval()
        agent = Linked(net,c)
        st = net.start(2)
        hand = st.voltage.new_full((2,2),63.5)
        with torch.inference_mode():
            for text in zip(*(t["history"] for t in sample[:2])):
                _,st,hand,_ = event(agent,list(text),st,hand)
            _,obs,_ = inquiry(agent,sample[:2],st,hand,"D")
            print(a,obs)
            assert all(obs[k]==0 for k in ("vocabulary","select","write","key","voltage","pet"))
            assert obs["any_letter"]>0
            print(a,"untrained premises checked")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--prefix",default="A1b")
    opt = ap.parse_args()
    setup("cpu")
    torch.set_num_threads(1)
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    if opt.names==["check"]:
        check(d,load_json(WORK/"panels.json"),c)
    elif opt.prefix=="A1b":
        for name in opt.names:
            evaluate(name,c)
    else:
        from guest_model import restore,Guests
        for name in opt.names:
            evaluate(name,c,opt.prefix,loader=restore,session=Guests)
