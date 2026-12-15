"""R1R. Untaught smoke tests, repeatability, null path and artificial grades."""
from pathlib import Path
import argparse
import os
import sys
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from echo_test import setup,load_json,WORK,Spoken,checks
from echo_panels import fresh
from echo_model import Echo,Speaking
from echo_report import score,SIZE,KIND
from reply_test import Scene,evaluate_history,ans


def counts():
    a = dict(valid=768,red=256,green=256,blue=256,different=220,partners=220,
             quiet=768,contact=0,whole=768,own=768,user=768,dog=768,reach=768,
             user_diff=440,dog_diff=440,change=440,relevant=440,speech_pair=220)
    z = {(k,"untouched"):dict(a) for k in KIND}
    for k in "DL":
        z[k,"swap"] = dict(a,change=0)
        z[k,"donor"] = dict(a)
        z[k,"interrupt"] = dict(a,change=264)
    assert all(score(z,False,0,False).values())
    assert not score(z,True,0,True)["I"]
    z["L","interrupt"]["change"] += 1
    y = score(z,True,26,False)
    assert not y["B"] and not y["R"] and y["A"]
    for k in "DL":
        z[k,"untouched"]["speech_pair"] = 0
    assert score(z,True,25,True)["I"]
    assert not score(z,False,25,True)["I"]
    assert SIZE==768


@torch.inference_mode()
def run(device):
    checks()
    counts()
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    for arm in "CG":
        net = Echo(arm,c,1).to(device).eval()
        sp = Speaking(net,c)
        for k in "DL":
            histories,v,draws,_ = fresh(1,k)
            screen = Scene(*(x[:2] for x in v))
            for blocked in (True,False):
                net.blocked = blocked
                def roll(op):
                    return evaluate_history(sp,histories[:2],screen,draws[:,:2],op,ans(d,0))
                a = roll("untouched")
                assert a==roll("untouched")
                assert a[1]["before"]
                if blocked:
                    assert all(a[1].values()) and a==roll("swap")
                assert all(roll("interrupt")[1].values())
            print(arm,k,"new input, repeat, control and interruption verified")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device",default="cuda")
    device = ap.parse_args().device
    setup(device)
    torch.use_deterministic_algorithms(True)
    run(device)
