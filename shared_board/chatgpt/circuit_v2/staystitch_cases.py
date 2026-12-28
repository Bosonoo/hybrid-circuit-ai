"""Frozen continued decision probes, After sources only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinlamp_cases as c

BRANCHES=("same","switch","quiet")


def deck():
    data=[]
    for panel,j,p,goal,rival in c.deck():
        if panel!="after":continue
        left=int(p.index(goal)>p.index(rival))
        choice=c.CHOOSE[j%8]
        common=p+" My final decision is this."
        data.extend((("same",j,common+choice[left],goal,rival),
                     ("switch",j,common+choice[1-left],rival,goal),
                     ("quiet",j,common+c.CANCEL[j%4],"","")))
    assert len(data)==576
    return data
