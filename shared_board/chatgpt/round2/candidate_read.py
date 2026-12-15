"""B1f. Generate before grading. This script never opens a test answer file."""
from pathlib import Path
import sys
import argparse
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from candidate_factsets import GROUPS,ROOT,N
from candidate_extra import from_package
from candidate_model import NAMES,MouseStream
from candidate_seal import verify_input
from project import Spoken
from lessons import WORK,save_json,load_json
from silent_night import fingerprint
from train import clock,setup


@torch.inference_mode()
def converse(system,rows):
    assert len(rows)==N and all(len(s)==30 for s in rows)
    state = system.net.start(N)
    sample = []
    spoken = [[] for _ in rows]
    for j,lines in enumerate(zip(*rows)):
        y,state,aux = system.live(list(lines),state)
        said = [[v,bool(w)] for v,w in zip(y,aux["finished"],strict=True)]
        sample.append([lines[0],*said[0]])
        if j>=22:
            for items,v in zip(spoken,said,strict=True):
                items.append(v)
    return dict(inputs=fingerprint(rows),outputs=spoken,first=sample)


def main(names,source):
    setup("cpu")
    loader = from_package(source)
    c = Spoken(load_json(WORK/"practice.json"))
    for name in names:
        assert name in NAMES
        started = clock()
        net,meta = loader(name,c,"cpu",source)
        system = MouseStream(net,c)
        inputs = load_json(ROOT/f"{int(name[1])}_inputs.json")
        verify_input(int(name[1]),inputs)
        record = dict(source=source,name=name,meta=meta,started=started)
        for k in GROUPS:
            record[k] = converse(system,inputs[k])
            print(clock(),name,k,"complete",flush=True)
        record["ended"] = clock()
        save_json(WORK/f"B1f_{name}_result.json",record,compact=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="*",default=NAMES)
    ap.add_argument("--source",choices=("J2","J2R"),default="J2")
    args = ap.parse_args()
    main(args.names,args.source)
