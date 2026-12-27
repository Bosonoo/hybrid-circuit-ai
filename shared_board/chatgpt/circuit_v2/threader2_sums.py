"""THREADER2. Repeat the original admission rules exactly."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from threader_sums import count, rows

def verify():
    data={k:list(rows(k,"threader2"))for k in ("fits","contacts","steps")}
    recheck=count(data)
    for k,v in recheck.items():assert v==list(rows(k,"threader2")),k
    print("THREADER2",len(data["contacts"]),"intended-action checks",recheck["admission"])
    return recheck


if __name__=="__main__":verify()
