"""BACKSTAY. Layer-state offsets and donor controls. No dependency on saved weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
FULL=(1<<24)-1
VOLTAGE=sum(1<<(2*k)for k in range(12))
GROUP={name:255<<(8*k)for k,name in enumerate(("first","middle","last"))}
MASK={"remote":0,"layers":FULL,**GROUP,**{"omit_"+n:FULL^m for n,m in GROUP.items()},
      "voltage":VOLTAGE,"lag":FULL^VOLTAGE}
ROTATED=("opposite","next","prior","remote_next","remote_prior")
CROSS={**MASK,**{k:FULL for k in ROTATED}}
PART={**{k:"omit_"+k for k in GROUP},"voltage":"lag","lag":"voltage"}


def lane(arm,j):
    assert arm in CROSS and 0<=j<12
    if arm=="opposite":return j^2
    if arm in ("next","remote_next"):return (j+4)%12
    if arm in ("prior","remote_prior"):return (j+8)%12
    return j


def index(arm,j):
    assert 48<=j<96
    return j//12*12+lane(arm,j%12)
