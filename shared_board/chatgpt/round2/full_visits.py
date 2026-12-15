"""Read every saved B1c message and pen step, and the exact generated B1f inputs.

Defaults to the published evidence. No new inference or control of a desktop.
Run --export or --compare only in the presence of the original experiment archive.
"""
import argparse
from pathlib import Path
import json
import os
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidate_seal import fingerprint
from visit_report import extract,check_public,seal,NAMES,LENS,PAIRS

BASE = Path(__file__).resolve().parent
DATA = BASE/"checks"/"visits"
PUBLIC = BASE/"results"
BLOCK = 12
N = 2*PAIRS
SAFE = re.compile(r"""[A-Za-z0-9 .,?()"'!/\-:]{0,256}""")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def put(file,value):
    file.parent.mkdir(parents=True,exist_ok=True)
    if file.exists():
        assert read(file)==value,file.name
    else:
        text = json.dumps(value,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n"
        file.write_text(text,encoding="utf-8",newline="\n")


def forms(source,export):
    total = 0
    for seed in "123":
        key = read(PUBLIC/"B1f"/f"{seed}_key.json")
        if source:
            original = read(source/"reading"/f"{seed}_inputs.json")
            assert key["inputs"]=={label:fingerprint(val) for label,val in original.items()}
        items = {}
        assert sorted(key["inputs"])==[format(i,"03b") for i in range(8)]
        for label,code in key["inputs"].items():
            f = DATA/"B1f"/f"{seed}_{label}.json"
            if export:
                put(f,original[label])
            x = read(f)
            assert fingerprint(x)==code and len(x)==128
            if source:
                assert x==original[label]
            assert all(len(turns)==30 and all(SAFE.fullmatch(line) for line in turns)
                       for turns in x)
            total += len(x)
            items[label] = x
        if source:
            assert original==items
    print("Verified",total,"B1f histories of 30 messages against their original seals.")


def visits(source,export):
    ticks,visits = 0,0
    assert N%BLOCK==0
    for name in NAMES:
        evidence = read(PUBLIC/"B1c"/f"B1c_{name}_result.json")
        check_public(evidence)
        rows = evidence["cases"]
        if source:
            archive = source/"visits"
            assert read(archive/f"{name[1]}_key.json")==rows
            outputs = []
            for phase,head,kind,start in (("evening","day","before",slice(7)),
                                          ("morning","morning","after",slice(7,None))):
                questions = [dict(screen=t[kind],texts=t["texts"][start]) for t in rows]
                assert questions==read(archive/f"{name[1]}_{phase}.json")
                raw = read(archive/f"{name}_{phase}_outputs.json")
                records = raw.pop("records")
                assert len(records)==N and raw["prompts"]==seal(questions)
                raw["base"],raw["frozen"] = raw["base"][:32],raw["frozen"][:32]
                assert raw==evidence[head]
                for i,snapshot in enumerate(records):
                    assert set(snapshot)=={"initial","final","outputs"}
                    assert snapshot["final"][:32]==evidence["parents"][i]
                    assert snapshot["initial"][:32]==(raw["base"] if head=="day"
                                                       else evidence["parents"][i])
                outputs.append(records)
            for rec1,rec2 in zip(*outputs,strict=True):
                assert rec1["final"]==rec2["initial"]==rec2["final"]
            original = [x["outputs"]+y["outputs"] for x,y in zip(*outputs,strict=True)]
        for i in range(0,N,BLOCK):
            path = DATA/"B1c"/f"{name}_{i:03d}.json"
            if export:
                put(path,original[i:i+BLOCK])
            batch = read(path)
            assert len(batch)==BLOCK
            if source:
                assert batch==original[i:i+BLOCK]
            for j,events in enumerate(batch,i):
                assert len(events)==len(LENS)
                for turn,event in enumerate(events):
                    expected = {"clicked","end","initial_contact","points","reply","start"}
                    if turn==4:
                        expected.add("future")
                    assert set(event)==expected and SAFE.fullmatch(event["reply"])
                    assert all(type(t) is int for t in event["clicked"])
                    ticks += len(event["points"])
                if j%PAIRS==0:
                    assert events==evidence["first"][j//PAIRS]
                assert extract(rows[j],events,None)==evidence["rows"][j]
                visits += 1
    summary = f"{visits} visits, {visits*len(LENS)} replies, {ticks} action ticks."
    print("Verified every B1c outcome.",summary)
    assert visits==len(NAMES)*N and ticks==visits*sum(LENS)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export",action="store_true")
    parser.add_argument("--compare",action="store_true")
    opts = parser.parse_args()
    assert __debug__
    root = Path(os.environ["CIRCUIT_WORK"]) if opts.export or opts.compare else None
    forms(root,opts.export)
    visits(root,opts.export)
