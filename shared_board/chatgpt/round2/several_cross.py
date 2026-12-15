"""VX. Change statement or question on the exact same three-name cases."""
from pathlib import Path
import sys
import argparse
import json
import hashlib
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from several_cases import build,N,ASK_NEW,ASK,ROLES,FORMS,say
from several_test import Linked,collect,setup,Spoken,digest,clock,WORK,load_json,save_json
from several_model import restore
from several_limit import ORDER
from lessons import words,Q

CELLS = ("00","10","01","11","rot")


def change(seed,cell):
    assert cell in CELLS
    w,original = build(seed,"W")
    out = []
    for i,r in enumerate(w):
        roles,names = r["role"],r["current"]
        familiar = [say(FORMS[0],roles,names)]
        held = r["history"]
        f = ASK_NEW[(i+1)%len(ASK_NEW)] if cell=="rot" else ASK[0]
        q = [f.format(r=ROLES[k]) for k in roles]
        y = dict(r,history=familiar if cell[0]=="0" else held,
                 queries=r["queries"] if cell[1]=="1" else q)
        assert (y["history"]==held)==(cell[0]!="0")
        assert (y["queries"]==r["queries"])==(cell[1]=="1")
        assert len(set(y["queries"]))==3
        assert y["targets"]==r["targets"] and all(len(words(s))<=Q for s in y["queries"]+y["history"])
        out.append(y)
    h = hashlib.sha256(json.dumps(out,separators=(",",":"),sort_keys=True).encode()).hexdigest()[:32]
    assert (h==original)==(cell=="11")
    return out,h


@torch.inference_mode()
def run(name,c,tag,device):
    net,m = restore(name,c,device,tag)
    assert m["model_hash"]==digest(net.state_dict()) and net.edit.continuous
    agent = Linked(net,c)
    saved = dict(meta=m,tag=tag,name=name,started=clock())
    for k in CELLS:
        rows,h = change(int(name[1]),k)
        r = collect(agent,rows,"W")
        r["inputs"] = h
        saved[k] = r
    saved["ended"] = clock()
    save_json(WORK/f"VX_{tag}_{name}_result.json",saved,compact=True)
    print(clock(),tag,name,"wording pairs saved")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=ORDER+["check"])
    p.add_argument("--device",default="cpu")
    a = p.parse_args()
    setup(a.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    for n in a.names:
        if n=="check":
            for i in (1,2,3):
                assert len(set(change(i,k)[1] for k in CELLS))==5
            print("All three sets of wording contrasts checked.")
        else:
            c = Spoken(load_json(WORK/"practice.json"))
            for tag in ("V2","V2u"):
                run(n,c,tag,a.device)
