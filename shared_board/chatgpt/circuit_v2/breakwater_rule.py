"""BREAKWATER. Only training step and condition determine the schedule."""
import math

ARMS=("even","settle","tight","joint")
END=48000
START=8000
COOL=32000
MAX=0.0003
LOW=0.001
SAVES=(100,8000,16000,32000,40000,48000)


def schedule(arm,step):
    assert arm in ARMS and type(step)==int and 1<=step<=END
    cap=LOW if arm in ("tight","joint")and step>START else 1.
    scale=1.
    if arm in ("settle","joint")and step>COOL:
        scale=.01+.495*(1+math.cos(math.pi*(step-COOL)/(END-COOL)))
    return cap,MAX*scale
