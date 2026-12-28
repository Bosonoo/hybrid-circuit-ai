"""PAPERCLIP. Tests on existing simulated accounts, independent of policy."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from streetcar_cases import cases as streets,pin,deck,transfer
from endcap_cases import histories,expected
from functools import lru_cache

PANELS=("earlier","fresh","split","return","cancel")
CUTS=("present","native","skip","double")
LANG=("present","native","forward","joint")


@lru_cache(None)
def tasks(i,panel):
    assert i in (1,2,3)and panel in PANELS
    if panel in PANELS[:2]:return histories(i,panel)
    if panel=="split":return sum([streets(i,f"split{k}")for k in range(3)],[])
    return streets(i,panel)


def syllabus(i):
    return pin([tasks(i,d)for d in PANELS])


def intended(p,t,k):
    name=t["turns"][k][0]
    if name=="account":return -1,""
    if name in ("stop","cancel","demo","aside"):return 1,""
    if p in PANELS[:2]:
        if name=="story":return 0,""
        return ("story","stop","pick","holder","place").index(name),expected(t,name)
    j=t["index"]
    roles=deck()[j][6]if p=="split"else transfer()["cross"][j][7]
    if name=="place":return 4,roles[1][2]
    if k==2:return 0,""
    assert name=="pick"
    return 2,roles[0][0]


def original(panel,j):
    if panel=="fresh":return None
    if panel=="split":return "split"+str(j//16),j%16
    return panel,j


if __name__=="__main__":
    for i in (1,2,3):
        print(i,syllabus(i),[len(tasks(i,d))for d in PANELS])
        for d in PANELS:
            for t in tasks(i,d):
                for k in range(len(t["turns"])):intended(d,t,k)
