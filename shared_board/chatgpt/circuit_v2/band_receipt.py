"""Recover the first interrupted receipt by comparing already written checkpoints."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from fit_comparison import ck, read, fp, now


def verify(a):
    original="v2bandinherit3"
    attempt=original+"verify"
    t=ck.private(attempt)
    p=ck.private(original)
    earlier=json.loads((p/"settings.json").read_bytes())
    other=json.loads((t/"settings.json").read_bytes())
    assert other["verify"] and (other["first"],other["last"])==(101,110)
    assert other["resume"]==original+"/u000100.pt"
    for k in ("digest","practice","modules","added_modules","reference","seed"):
        assert earlier[k]==other[k]
    assert earlier["added_modules"]["fit_band.py"]=="babf9960913221eab901448f96fef457fdbd71f682f52015b30dbc23c88249d9"
    paths=[folder+"/u000110.pt" for folder in (original,attempt)]
    x,y=(read(z,"cpu") for z in paths)
    assert x["step"]==y["step"]==110 and len(y["replay"])==10
    assert x["digest"]==y["digest"]==other["digest"]
    delta=ck.differences(x,y)
    result=dict(checkpoint=paths[1],sha256=fp(paths[1]),replay_target=paths[0],control=fp(paths[0]),
                digest=other["digest"],practice=other["practice"],seed=3,method="inherit",
                first=101,last=110,steps=10,recovered=True,delta=delta,
                identical=x["replay"]==y["replay"],at=now(),sources=ck.source())
    path=ck.private(a.name)
    path.mkdir(exist_ok=False)
    ck.record(path/"replay.json",result)
    print("Saved comparison",delta,result["identical"])
    assert delta==0. and result["identical"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    torch.set_num_threads(1)
    verify(p.parse_args())
