"""B1t. No extra training or input features. Compare four continuations."""
from pathlib import Path
import argparse
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json,CODES
from typing_cases import ROOT,N,SALT,KINDS,LETTERS,question,check,fingerprint
from paper import step
from train import setup,clock
from candidate_model import NAMES,MouseStream,unpack
from assemble import digest

TICKS = 40
BATCH = 48


def event(agent,qs,st,hand):
    q = agent.tensor(qs)
    t,e = agent.observe(qs,st)
    out,m = agent.generate(t)
    st = t.state
    log = torch.zeros((len(qs),2),dtype=torch.bool,device=hand.device)
    for _ in range(TICKS):
        move,v,press,st = agent.net.event(st,hand,e,agent.motor_fixed,agent.visual)
        log |= torch.stack((move>0,press>0),1)
        hand = step(hand,move,v)
    rows = [dict(voice=s,done=a,offer=b,via=u,move=y,ink=z)
            for s,a,b,u,(y,z) in zip(out,m["finished"],m["read"],m["source"],log.tolist())]
    letters = LETTERS+"u"
    sample = [CODES[c] for c in letters+letters.upper()]
    signals = dict(codes=q[...,0],selection=t.select,key=t.key,write=t.write,
                   voltage=t.state.voltage,names=t.spelling[:,:,:8,sample],full=t.spelling)
    return st,hand,rows,signals


def question_set(agent,batch,conditions):
    n = len(batch)
    st = agent.net.start(n)
    hand = st.voltage.new_full((n,2),63.5)
    initial = []
    for qs in zip(*(row["hist"] for row in batch)):
        st,hand,out,_ = event(agent,list(qs),st,hand)
        initial.append(out)
    hist = list(map(list,zip(*initial)))
    answer = {}
    checks = {}
    for kind in conditions:
        # Same starting language state and hand, including after an intervention
        # on the wording. S alone continues from one answer to another.
        s,at = st,hand
        res = [[None]*4 for _ in batch]
        signal = []
        for j in range(4):
            order = [r["order"][j] if kind=="S" else j for r in batch]
            qs = [question(kind,r["form"],i) for r,i in zip(batch,order)]
            t,p,out,features = event(agent,qs,s,at)
            for dst,i,x in zip(res,order,out):
                dst[i] = x
            if kind=="S":
                s,at = t,p
            if kind in "CKV":
                signal.append(features)
        if signal:
            checks[kind] = {k:max(float((z[k]-signal[0][k]).abs().max()) for z in signal)
                            for k in signal[0]}
        answer[kind] = res
    return hist,answer,checks


def observe(agent,book):
    result = {}
    for label,kinds in (("base","CFKS"),("shared","V")):
        history = []
        records = {k:[] for k in kinds}
        checks = []
        for j in range(0,N,BATCH):
            rows = book[label][j:j+BATCH]
            x,y,z = question_set(agent,rows,kinds)
            history.extend(x)
            for k in kinds:
                records[k].extend(y[k])
            checks.append(z)
        result[label] = dict(history=history,records=records,checks=checks)
    return result


def load(name):
    before = load_json(HERE/"results"/"B1p"/f"B1_{name}_package_result.json")
    file = WORK/"preview"/"B1"/f"{name}.pt"
    net,c,identity,fp = unpack(torch.load(file,map_location="cpu",weights_only=True))
    assert name==identity and fp[:32]==before["identity"]
    assert before["checked"]["exact"] and before["checked"]["perturbed"]
    assert digest(net.state_dict())==before["model_hash"] and not net.slow.any()
    return MouseStream(net,c),before["identity"]


@torch.inference_mode()
def evaluate(name,loader=load,label="B1t"):
    agent,stamp = loader(name)
    book = load_json(ROOT/f"questions{name[1]}.json")
    check(book)
    assert book["seed"]==int(name[1]) and book["salt"]==SALT
    for group in ("base","shared"):
        for row in book[group]:
            assert all(v.lower() not in agent.c.inp and v not in agent.c.out
                       for v in row["values"]+[row["stale"]])
    r = dict(name=name,identity=stamp,started=clock(),inputs=fingerprint(book),ticks=TICKS)
    r.update(observe(agent,book))
    r["ended"] = clock()
    save_json(WORK/f"{label}_{name}_typing_result.json",r,compact=True)
    print(clock(),label,name,"checked",flush=True)


if __name__=="__main__":
    setup("cpu")
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="*",default=NAMES)
    a = ap.parse_args()
    for name in a.names:
        assert name in NAMES
        evaluate(name)
