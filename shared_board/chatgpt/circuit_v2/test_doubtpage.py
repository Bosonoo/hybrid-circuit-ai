"""DOUBTPAGE. Matched-rate, opportunity cost and twin direction checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import doubtpage_run as r


def test_summary():
    fake=[]
    for j in range(48):
        on=j%2
        z=dict(proposed=on,matched=j//2,panel="one",j=j//2,draw=on,high=on,
           blocked=1-on,inspect=1,correct=1,seen=on,measured_gain=on,measured_harm=0,
           strict=on,hazard=0,gate_grade=1,text_grade=1,peak=.99 if on else .8,
           exact_refusal=0,deviation=0.,modes={k:{"tap":on} for k,_,_ in r.grid()})
        fake.append(z)
    out=r.summarize(fake)
    assert sum(x["better"] for x in out["pairs"])==24
    assert out["gate"]["passed"]==0  # ten percent of 24 wasted looks is only 2.4
    assert abs(out["gate"]["actual"]-45.6)<1.e-8
    assert abs(out["gate"]["random"]-33.6)<1.e-8
    assert out["gate"]["versus_low"]==24
    assert out["by_mode"][-1]["miss"]==24


if __name__=="__main__":
    test_summary()
    print("DOUBTPAGE",r.lock())
