"""Q1. Whole spoken exchanges, with every word and hand tick from one model."""
from pathlib import Path
import argparse
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json,words
from social_course import CODES
from social_panels import cases,check,SETS,B
from train import setup,clock
from paper import step
from project import Spoken
from alias_model import Linked,load
from alias_test import speak

TICKS = 60
KEYS = ("together","join","other","remember","bye")
LATE = KEYS[1:]


def sample(v):
    return dict(n=len(v),exact=int(v.sum()),sets=int(v.reshape(-1,4).all(1).sum()))


def report(rows,answers,finished,motion,contact):
    n = len(rows)
    keys = [tag for tag,_,_ in rows[0]["script"]]
    assert [k for k in keys if k!="filler"]==list(CODES) and keys.count("filler") in (0,24)
    tagged = [keys.index(k) for k in CODES]
    assert all(len(a)==n for a in answers)
    assert all([t for t,q,y in row["script"]]==keys for row in rows)
    exact = {}
    for k,j in zip(CODES,tagged):
        goal = np.array([r["script"][j][2] for r in rows])
        exact[k] = finished[j]&(goal==answers[j])
    trials = np.stack([exact[k] for k in CODES],1)
    core = np.stack([exact[k] for k in KEYS],1)
    name,activity = {},{}
    for k in KEYS:
        j = keys.index(k)
        def expected(r):
            if k=="together":
                return r["owner"],r["present"]
            if k=="bye":
                return (r["owner"],)
            return (r["other"] if k=="other" else r["present"],)
        name[k] = sum(all(x in words(a) for x in expected(r)) for a,r in zip(answers[j],rows))
        if k in ("join","other"):
            activity[k] = sum(" "+r["activity"]+" " in " "+" ".join(words(a))+" "
                              for a,r in zip(answers[j],rows))
    quiet = ~(motion|contact)
    scores = dict(speech={k:sample(v) for k,v in exact.items()},
                  all=sample(trials.all(1)),late=sample(core[:,1:].all(1)),
                  main=sample(core.all(1)),exact=int(trials.sum()),turns=int(trials.size),
                  finished=int(np.stack(finished)[tagged].sum()),literal=name,activity=activity,
                  hand=dict(n=int(motion.size),quiet=int(quiet.sum()),ink=int(contact.sum()),
                            move=int(motion.sum()),no_false_events=int(quiet.all(1).sum())))
    first = [[dict(turn=tag,q=q,expected=a,said=str(answers[j][i]),finished=bool(finished[j][i]),
                   movement=bool(motion[i,j]),contact=bool(contact[i,j]))
              for j,(tag,q,a) in enumerate(row["script"])] for i,row in enumerate(rows[:4])]
    return scores,first


def greeting(system,st,prompt,goals):
    donor = np.roll(np.arange(B),B//2)
    assert all(goals[i]!=goals[j] for i,j in enumerate(donor))
    data = {}
    examples = {}
    for label,value in (("transfer",st.matrix.roll(B//2,0)),("erase",torch.zeros_like(st.matrix))):
        turn,_ = system.observe(prompt,st._replace(matrix=value))
        said,meta = system.generate(turn)
        y,ok = np.array(said),np.array(meta["finished"])
        data[label] = dict(n=B,own=int((ok&(y==goals)).sum()),donor=int((ok&(y==goals[donor])).sum()))
        examples[label] = [dict(q=prompt[j],own=goals[j],donor=goals[donor[j]],said=said[j]) for j in range(4)]
    return data,examples


def exchange(system,rows,control=False):
    system.net.eval()
    st = system.net.start(B)
    hand = st.voltage.new_full((B,2),63.5)
    move,press,answer,done = [],[],[],[]
    extra = None
    for col in zip(*(r["script"] for r in rows)):
        key = col[0][0]
        lines = [q for k,q,a in col]
        if control and key=="together":
            assert all(r["pet"]==rows[(i+B//2)%B]["pet"] for i,r in enumerate(rows))
            extra = greeting(system,st,lines,np.array([a for k,q,a in col]))
        st,hand,y,ok,path = speak(system,lines,st,hand,ticks=TICKS)
        answer.append(y)
        done.append(ok)
        move.append((path[:,:,2]>0).any(1))
        press.append((path[:,:,3]>0).any(1))
    moved,ink = (torch.stack(x,1).cpu().numpy() for x in (move,press))
    result,first = report(rows,answer,done,moved,ink)
    if control:
        assert extra is not None
        result["control"] = extra[0]
    return result,first,None if extra is None else extra[1]


@torch.inference_mode()
def evaluate(name,d,p,device,source,prefix,loader=load,session=Linked,factory=cases):
    c = Spoken(d)
    net,meta = loader(name,c,device,source)
    system = session(net,c)
    stories,tests,checksum = factory(d,p,c,int(name[1]))
    out = dict(meta=meta,source=source,name=name,started=clock(),inputs=checksum,ticks=TICKS)
    examples = {}
    for k in ("F","B","L"):
        out[k],examples[k],extra = exchange(system,stories[k],k=="F")
        if extra is not None:
            examples["A"] = extra
        print(clock(),prefix,name,k,"scored",flush=True)
    small = [r["q"] for r in p["test"] if r["set"]=="small talk new"]
    prompt = [q for q,_ in tests]+small
    t,_ = system.observe(prompt)
    actual,info = system.generate(t)
    examples["C"] = [dict(q=q,expected=a,said=actual[i],finished=bool(info["finished"][i]))
                     for i,(q,a) in enumerate(tests)]
    examples["old"] = [[q,a] for q,a in zip(small,actual[len(tests):])]
    out["C"] = dict(n=len(tests),exact=sum(x["expected"]==x["said"] and x["finished"] for x in examples["C"]),
                    finished=sum(x["finished"] for x in examples["C"]))
    out["ended"] = clock()
    save_json(WORK/f"{prefix}_{name}_social_examples.json",examples)
    save_json(WORK/f"{prefix}_{name}_social_result.json",out)
    print(clock(),prefix,name,"complete")


def validate(d,p):
    print(check(d,p))
    for seed in (1,2,3):
        stories,tests,digest = cases(d,p,Spoken(d),seed)
        for k,rows in stories.items():
            # Score a perfect synthetic answer, then corrupt one finish and one word.
            y = [np.array([v[2] or "irrelevant" for v in col]) for col in zip(*(r["script"] for r in rows))]
            clean = np.zeros((B,len(y)),bool)
            flags = ~clean.T
            original = report(rows,y,flags,clean,clean)[0]
            assert original["all"]["sets"]==SETS and original["all"]["exact"]==B
            assert original["hand"]["quiet"]==B*len(y)
            assert all(v==B for v in original["literal"].values())
            assert all(v==B for v in original["activity"].values())
            flags[5,0] = False
            y[-3][4] = "wrong"
            clean[0,1] = True
            other = report(rows,y,flags,clean,clean)[0]
            assert other["all"]["sets"]==SETS-2 and other["all"]["exact"]==B-2
            assert other["late"]["sets"]==SETS-1 and other["hand"]["quiet"]==B*len(y)-1
        print("Names, targets, four-way contrast, punctuation, motion and counting checked",seed,digest)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--source",default="Q1")
    ap.add_argument("--prefix",default="Q1")
    args = ap.parse_args()
    setup(args.device)
    d,p = [load_json(WORK/f"{v}.json") for v in ("practice","panels")]
    if args.runs==["check"]:
        validate(d,p)
    else:
        for run in args.runs:
            evaluate(run,d,p,args.device,args.source,args.prefix)
