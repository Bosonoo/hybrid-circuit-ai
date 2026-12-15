"""Check movement handover on fabricated weights without writing any files."""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import io
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from resume_run import Desk,EVENTS,MORE,LATER,WORK,load_json,setup,problem,handover,resume
from resume_report import analyze,compress,N,ANSWER
from candidate_model import encode,unpack,Circuit
from modulation import expand
from project import Spoken


def test_pair():
    torch.set_num_threads(1)
    rows,starts,pixels,fp=problem(1)
    c=Spoken(load_json(WORK/"practice.json"))
    with torch.inference_mode():
        for arm in "CG":
            model=Circuit(arm,c,901).eval()
            expand(model,901)
            prototype=encode(arm+"1",model,c)
            u=Desk(*unpack(prototype))
            side={k:v.numel() for k,v in u.state._asdict().items()}
            r=rows[0]
            pair=[]
            live=[]
            for line in r["statements"]:
                x,y=handover(u,side,pixels[:1],starts[:1],line,r["request"])
                live.append(x)
                pair.append(y)
            buf=io.BytesIO()
            torch.save(dict(pixels=pixels[:1].clone(),pair=pair),buf)
            record=torch.load(io.BytesIO(buf.getvalue()),map_location="cpu",weights_only=True)
            w=Desk(*unpack(prototype))
            for i in range(2):
                check=resume(w,side,record["pixels"],record["pair"],i,"same")
                assert check==live[i]["continued"]
                other=resume(w,side,record["pixels"],record["pair"],i,"exchange")
                assert other["states"][0]==live[1-i]["continued"]["states"][0]
                new=resume(w,side,record["pixels"],record["pair"],i,"empty")
                assert new["states"][0]!=check["states"][0]
            print(arm,len(side),sum(side.values()),'handover equivalent')


def test_report():
    rows,starts,frames,fp = problem(1)
    labels = [ANSWER.format(v=v) for row in rows for v in row["names"]]
    def trial(x,idx,i):
        path=[[31.,36.,False]]*(MORE+LATER)
        b=hashlib.sha256()
        for j,z in enumerate(path):
            if j==MORE:b.update(json.dumps(x).encode())
            b.update(np.asarray(z[:2],np.float32).tobytes())
            b.update(bytes([0]))
        raw=dict(states=[f"{idx:064x}"]*(EVENTS+1),answer=x,outputs=b.hexdigest(),path=path)
        return compress(raw,i<2)
    x=dict(stage="save",ended="1",inputs=fp,original=[
        dict(continued=trial([labels[i],True],i+1,i),path=[[31.,36.,False]]*4) for i in range(N)])
    y=dict(stage="load",started="2",same=[deepcopy(t["continued"]) for t in x["original"]],
           exchange=[trial([labels[i^1],True],(i^1)+1,i) for i in range(N)],
           empty=[trial(["No.",True],0,i) for i in range(N)])
    assert analyze("C1",x,y,[])==dict(S=True,D=True)
    y["same"][7]["chain"]="e"*64
    assert analyze("C1",x,y,[])==dict(S=False,D=True)
    for i in range(3):
        y["exchange"][i]=trial([labels[i],True],(i^1)+1,i)
    assert analyze("C1",x,y,[])==dict(S=False,D=False)
    print("All events, mismatch, stale name and strict paired answers checked")


if __name__=="__main__":
    setup("cpu")
    test_report()
    test_pair()
