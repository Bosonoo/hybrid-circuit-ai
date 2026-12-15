"""B1s. Compare all-event hashes, output bits and moves in two different processes."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from resume_run import NAMES,HERE,WORK,SALT,COUNT,FIRST,MORE,LATER,EVENTS,problem,load_json,save_json
from resume_world import ANSWER
from lessons import words
from contact_mark import summarize,count

KEYS = ("original","same","exchange","empty")
N = COUNT*2


def root(states):
    assert len(states)==EVENTS+1 and all(len(x)==64 for x in states)
    return hashlib.sha256(b"".join(bytes.fromhex(x) for x in states)).hexdigest()


def compress(row,keep):
    y = dict(row)
    if "continued" in y:
        y["continued"] = compress(y["continued"],keep)
        return y
    hashes = y.pop("states")
    y.update(handover=hashes[0],last=hashes[-1],chain=root(hashes))
    if keep:
        y["states"] = hashes
    return y


def records(path,meta,export):
    if export:
        x = load_json(WORK/path.name)
        for k in KEYS:
            if k in x:
                x[k] = [compress(t,True) for t in x[k]]
        save_json(path,x,compact=True)
    r = load_json(path)
    assert all(meta[k]==r[k] for k in ("identity","name"))
    assert meta["state"]==r["fields"] and r["salt"]==SALT
    assert meta["ended"]<=r["started"]<=r["ended"]
    return r


def recheck(item):
    assert len(item["path"])==MORE+LATER
    b = hashlib.sha256()
    for i,t in enumerate(item["path"]):
        if i==MORE:
            b.update(json.dumps(item["answer"]).encode())
        xy = np.array(t[:2],np.float32)
        assert xy.tolist()==t[:2] and len(t)==3 and type(t[2]) is bool
        assert (xy>=0).all() and (xy<=127).all()
        b.update(xy.tobytes())
        b.update(bytes([t[2]]))
    assert b.hexdigest()==item["outputs"]
    assert all(len(item[k])==64 for k in ("chain","handover","last"))
    assert item["chain"]==root(item["states"])
    assert item["handover"]==item["states"][0] and item["last"]==item["states"][-1]


def analyze(name,before,after,lines):
    assert before["stage"]=="save" and after["stage"]=="load"
    assert before["ended"]<=after["started"]
    rows,start,pixels,fp = problem(int(name[1]))
    assert before["inputs"]==fp
    key = [v for row in rows for v in row["names"]]
    assert len(set(key))==N
    answer = [ANSWER.format(v=v) for v in key]
    path = np.asarray([row["path"] for row in before["original"]],np.float32)
    assert path.shape==(N,FIRST,3)
    base = np.repeat(start.numpy(),2,axis=0)
    runs = {"original":[x["continued"] for x in before["original"]]}
    runs.update({k:after[k] for k in KEYS[1:]})
    for i in range(N):
        assert runs["original"][i^1]["handover"]==runs["exchange"][i]["handover"]
    assert len(set(v["handover"] for v in after["empty"]))==1
    exact = {}
    rows_ok = 0
    for live,resumed in zip(runs["original"],runs["same"],strict=True):
        rows_ok += int(live==resumed)
    for k,run in runs.items():
        assert len(run)==N
        for item in run:
            recheck(item)
        responses = [item["answer"] for item in run]
        donor = k=="exchange"
        n = sum(y==[answer[i^int(donor)],True] for i,y in enumerate(responses))
        original = sum(key[i] in words(y[0]) for i,y in enumerate(responses))
        exact[k] = n
        if donor:
            kept = original
        future = np.asarray([row["path"] for row in run],np.float32)
        full = np.concatenate((path,future[:,:MORE]),1)
        motion = (np.diff(np.concatenate((base[:,None],full[:,:,:2]),axis=1),axis=1)!=0).any(-1)
        pressed = full[:,:,2].astype(bool)
        measure = lambda x:(x[:,:FIRST].any(1).sum(),x[:,FIRST-1].sum(),x[:,FIRST:].any(1).sum())
        trace = np.concatenate((full[:,:,:2],motion[:,:,None],pressed[:,:,None]),-1)
        goals = np.repeat(np.array([r["goal"] for r in rows],np.float32),2,axis=0)
        success = count(summarize(trace,goals,np.zeros(N,int)),True)[0]["pass_count"]
        late = int(future[:,MORE:,2].any(1).sum())
        lines.append(f"{name} {k:8} {n:3d} {original:3d}  "+
                     " ".join(f"{i:3d}" for i in (*measure(motion),*measure(pressed),success,late)))
    d = (10*min(exact["original"],exact["exchange"])>=9*N and 20*kept<=N and
         5*(exact["original"]-exact["empty"])>=4*N)
    lines.append(f"   {rows_ok}/{N} identical over every event including state and output.")
    return dict(S=rows_ok==N,D=d)


def report(export=False):
    folder = HERE/"results"/"B1s"
    grades = {}
    lines = ["B1s | Interrupt after tick four. 48 histories per seed, 167 subsequent events per history.",
             "Ordinary, resumed, donor and cleared. First four ticks unchanged for all counterfactuals.",
             "Exact = entire reply for own name (donor on exchange). Mention counts original name.",
             "Motion and pressure counts for any first four, fourth tick, remaining 146. Click uses J2.",
             "Late counts pressure on the final 20 blank ticks. Click is descriptive only.",
             "Run condition exact mention motion4 at4 rest press4 at4 rest click late"]
    for name in NAMES:
        meta = load_json(HERE/"results"/"B1p"/f"B1_{name}_package_result.json")
        assert meta["checked"]["exact"] and meta["checked"]["perturbed"]
        x,y = [records(folder/f"B1s_{name}_{phase}_result.json",meta,export) for phase in ("save","load")]
        grades[name] = analyze(name,x,y,lines)
        if name[0]=="G":
            src = meta["source"]
            assert load_json(HERE/"results"/"B1p"/f"B1_C{name[1]}_package_result.json")["source"]==src
            a,b = [load_json(HERE/"results"/src/f"{src}_{arm}{name[1]}_language_result.json")["meta"]
                   for arm in "CG"]
            assert a["practice"]==b["practice"] and abs(a["total"]/b["total"]-1)<.01
    for arm in "CG":
        for k in "SD":
            values = [grades[arm+s][k] for s in "123"]
            pred = k=="S" or arm=="C"
            lines.append(f"{arm} {k} "+"".join("P" if x else "F" for x in values)+
                         (" PASS" if all(values) else " FAIL")+(" RIGHT" if all(values)==pred else " WRONG"))
    text = "\n".join(lines)+"\n"
    dest = folder/"digest.txt"
    if export:
        dest.write_text(text,encoding="utf-8",newline="\n")
    assert dest.read_text(encoding="utf-8")==text
    print(text)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
