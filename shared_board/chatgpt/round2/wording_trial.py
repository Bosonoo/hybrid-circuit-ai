"""QX. Hold the meaning fixed. Cross a single prompt with its previous conversation."""
from pathlib import Path
import sys
import argparse

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

from lessons import WORK,load_json,save_json,words
from project import Spoken
from social_course import ACTS,CODES,FORMS,group,lines
from social_panels import panel,SETS,B
from varied_panels import cases,SALT,FRESH,reserve
from silent_night import fingerprint
from social_test import KEYS,TICKS,speak,report
from alias_model import Linked
from varied_fit import broader
from train import clock,setup

NEW = 4913269
ORDINARY = ("FF","FH","HF","HH")
CONTROLS = ("matched","donor")
TAGS = ("original","fresh")


def familiar(d,seed,rows,rep):
    rng = np.random.default_rng([NEW,seed,rep,3])
    lengths = [len(FORMS[group(k)]) for k in CODES]
    result = []
    for i,row in enumerate(rows):
        # Answer keys only reconstruct the paired experimental stimuli.
        if i%4==0:
            picks = rng.integers(lengths)
        roll = [row["present"],row["other"]][::1-2*row["pet"]]
        vals = dict(me=row["owner"],dog=roll[0],cat=roll[1])
        left = row["script"][2][2]
        order = 0 if roll[0] in words(left) else 1
        assert roll[order] in words(left)
        script = lines(d,FORMS,row["pet"],ACTS.index(row["activity"]),order,picks)
        filled = [(k,q.format(**vals),a.format(**vals)) for k,(q,a) in zip(CODES,script)]
        assert len(filled)==len(row["script"])==12
        for (k,q,a),(tag,r,t) in zip(filled,row["script"]):
            assert k==tag and a==t and q!=r
            assert 0<len(words(q))<=16
        result.append(dict(row,script=filled))
        if i%4:
            ref = result[(i//4)*4]["script"]
            changed = [j for j,(x,y) in enumerate(zip(ref,filled)) if x[1]!=y[1]]
            assert changed==([],[7],[4],[4,7])[i%4]
        other = rows[(i+B//2)%B]
        assert other["pet"]==row["pet"]
        assert not set(vals.values())&{other[k] for k in ("owner","present","other")}
    return result


def experiments(d,p,c,seed):
    old,_,ref = cases(d,p,c,seed)
    block = reserve(d,p,c,seed)
    for k in ("F","B","L"):
        assert panel(d,p,c,seed,k,block,SALT,FRESH)==old[k]
    panel(d,p,c,seed,"F",block,SALT+1,FRESH)
    assert len(block)==27*SETS
    fresh = panel(d,p,c,seed,"B",block,NEW,FRESH)
    assert len(block)==30*SETS
    results = {}
    for rep,(tag,held) in enumerate(zip(TAGS,(old["B"],fresh))):
        sample = {"F":familiar(d,seed,held,rep),"H":held}
        results[tag] = (sample,fingerprint(sample))
    return ref,results


def collect(agent,rows):
    initial = {k:agent.net.start(B) for k in "FH"}
    position = {k:v.voltage.new_full((B,2),63.5) for k,v in initial.items()}
    history = initial
    results = dict(patterns={},events={})
    recordings = {k:[] for k in ORDINARY}
    examples = [[] for _ in range(4)]
    for turn,key in enumerate(CODES):
        inputs = {tag:[x["script"][turn][1] for x in r] for tag,r in rows.items()}
        want = np.array([x["script"][turn][2] for x in rows["H"]])
        modes = ORDINARY+(CONTROLS if key in KEYS else ())
        bits = np.zeros(B,np.int64)
        current = [dict(turn=key,F=inputs["F"][i],H=inputs["H"][i],goal=want[i],out={}) for i in range(4)]
        new,at = {},{}
        events = {}
        for j,code in enumerate(modes):
            if code in ORDINARY:
                old,ask = code
                state = history[old]
            else:
                old = ask = "H"
                x = history["F"].matrix
                if code=="donor":
                    x = x.roll(B//2,0)
                state = history["H"]._replace(matrix=x)
            next_state,hand,actual,ended,path = speak(agent,inputs[ask],state,position[old],ticks=TICKS)
            correct = (actual==want)&ended
            motion,ink = [(path[:,:,col]>0).any(1).cpu().numpy() for col in (2,3)]
            bits += (2**j)*correct
            events[code] = dict(exact=int(correct.sum()),complete=int(ended.sum()),
                      movement=int(motion.sum()),contact=int(ink.sum()),quiet=int((~(motion|ink)).sum()))
            if code in ORDINARY:
                recordings[code].append((actual,ended,motion,ink))
                if old==ask:
                    new[old],at[old] = next_state,hand
            for i,story in enumerate(current):
                story["out"][code] = dict(said=actual[i],ended=bool(ended[i]),moved=bool(motion[i]),ink=bool(ink[i]))
        for row,entry in zip(examples,current):
            row.append(entry)
        history,position = new,at
        results["patterns"][key] = np.bincount(bits,minlength=2**len(modes)).tolist()
        results["events"][key] = events
    # Only FF and HH are whole conversations. The other histories are
    # parallel single questions, and have no "whole conversation" credit.
    for mode in ("FF","HH"):
        y,z,m,k = zip(*recordings[mode])
        results[mode] = report(rows[mode[0]],y,z,np.stack(m,1),np.stack(k,1))[0]
    return results,examples


@torch.inference_mode()
def evaluate(name,d,p,device):
    c = Spoken(d)
    prefix = "Q1R"
    net,meta = broader(name,c,device,prefix)
    assert net.edit.continuous and not net.training
    agent = Linked(net,c)
    ref,exp = experiments(d,p,c,int(name[1]))
    row = dict(name=name,meta=meta,started=clock(),salt=NEW,ticks=TICKS,base=ref,order=list(ORDINARY+CONTROLS))
    examples = {}
    for tag,(rows,h) in exp.items():
        row[tag],examples[tag] = collect(agent,rows)
        row[tag]["inputs"] = h
        print(clock(),"QX",name,tag,"recorded",flush=True)
    row["ended"] = clock()
    save_json(WORK/f"QX_{name}_result.json",row)
    save_json(WORK/f"QX_{name}_examples.json",examples,compact=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    d,p = [load_json(WORK/f"{k}.json") for k in ("practice","panels")]
    if a.names==["check"]:
        for i in (1,2,3):
            base,exp = experiments(d,p,Spoken(d),i)
            print(i,base,*[exp[k][1] for k in TAGS])
    else:
        for name in a.names:
            evaluate(name,d,p,a.device)
