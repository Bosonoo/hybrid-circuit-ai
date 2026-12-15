"""R1. Artificial positive, negative and single-error controls.
Never run a trained model or read exam answers here.
"""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reply_test as test
import numpy as np
import torch
from reply_report import measure,grade,earned,check_examples,SIZE
from reply_panels import scenarios,N
from reply_book import USER,OWN,OK
from reply_model import Reply,Replies
from lessons import WORK,load_json,ans
from project import Spoken
from train import setup


def positives():
    rows,view,_,_ = scenarios(2,"L")
    # All valid, all differing and balanced, hand quiet and held.
    first = np.arange(SIZE)%3
    first[N:] = (first[:N]+1)%3
    other = np.array([r["latest"] for r in rows]*2)
    raw = dict(first=test.encode(first),self_answer=test.encode(first),other_answer=test.encode(other),
               dog="1"*SIZE,ack="1"*SIZE,finished="1"*SIZE,held=test.encode(first),
               fine=test.encode(first),filler=[24]*SIZE,motion="0"*SIZE,ink="0"*SIZE,press="0"*SIZE)
    one = measure(raw,rows)
    assert earned(one) and one["whole"]==one["every"]==SIZE and one["partners"]==N
    goal = np.roll(first,N)
    changed = test.encode(goal)
    replaced = dict(raw,self_answer=changed,held=changed,fine=changed)
    two = measure(replaced,rows)
    donor = measure(replaced,rows,True)
    assert not earned(two) and earned(donor) and donor["change"]==SIZE and two["change"]==0
    panels = dict(D=one,W=one,L=one,swap=two,donor=donor,interrupt=two)
    assert all(grade(panels,True,25,False).values())
    assert not grade(panels,True,26,False)["R"]
    assert not grade(panels,True,25,True)["I"]
    bad = measure(dict(raw,dog="0"+raw["dog"][1:]),rows)
    assert bad["whole"]==bad["every"]==SIZE-1 and bad["partners"]==N-1
    invalid = measure(dict(raw,first="3"+raw["first"][1:]),rows)
    assert invalid["valid"]==invalid["joint"]==invalid["every"]==SIZE-1
    assert invalid["different"]==invalid["partners"]==N-1
    assert not earned(dict(one,different=191,partners=191))
    assert earned(dict(one,different=192,partners=135))
    assert not earned(dict(one,different=192,partners=134))
    assert not earned(dict(one,red=153))
    assert not earned(dict(one,whole=614))
    assert earned(dict(one,whole=615))
    print("Scoring and denominator checks OK")


@torch.inference_mode()
def stream(device):
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    # Only untrained networks. This verifies plumbing, not performance.
    rows,v,rnd,h = scenarios(2,"D")
    assert test.PACK%32==0
    n = 16
    rows = rows[:n]
    v = test.Scene(*(x[:n] for x in v))
    rnd = rnd[:,:n]
    for arm in "CG":
        for quiet in (True,False):
            torch.manual_seed(435231)
            net = Reply(arm,c,194,quiet).eval().to(device)
            s = Replies(net,c)
            def run(op):
                return test.evaluate_history(s,rows,v,rnd,op,ans(d,0))
            initial = run("untouched")
            swapped = run("swap")
            for (record,same,ex) in (initial,swapped):
                assert len(record["first"])==2*n and same["before"]
                assert [e["user"] for e in ex]==[rows[0]["user"]]*2
                assert all(len(e["path"])==150 for e in ex)
                if quiet:
                    assert all(same.values())
                else:
                    assert not same["after"]
            if quiet:
                assert initial==swapped
            else:
                assert initial[0]["first"]==swapped[0]["first"]
                for key in ("self_answer","other_answer","held","dog","ink","motion","press"):
                    assert initial[0][key][n:]+initial[0][key][:n]==swapped[0][key]
                assert [x["utterance"][1:] for x in initial[2]]==[x["utterance"][1:] for x in swapped[2][::-1]]
                muted = run("interrupt")
                assert all(muted[1].values())
            print(arm,"blocked",quiet,"reply and intervention paths checked")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--stream",action="store_true")
    opts = ap.parse_args()
    setup(opts.device)
    torch.use_deterministic_algorithms(True)
    test.checks()
    positives()
    if opts.stream:
        stream(opts.device)
