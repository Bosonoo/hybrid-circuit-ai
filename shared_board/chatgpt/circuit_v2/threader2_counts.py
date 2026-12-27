"""THREADER2. Repeat the same criteria for free replies."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from threader_counts import count, rows
MAIN="threader2"

def verify():
    assert list(rows("admission",MAIN))[0]["test_writer"]
    doc={k:list(rows(k,MAIN))for k in ("runs","visits")}
    for r in doc["runs"]:
        if r["arm"]!="parent":
            src,=[f for f in rows("fits",MAIN)if (f["seed"],f["arm"])==(r["seed"],r["arm"])]
            assert r["trained"]==src["final"]
    out=count(doc)
    for k,v in out.items():assert v==list(rows(k,MAIN)),k
    print("THREADER2",len(doc["visits"]),"exam rows",len(out["decision"]),"models")
    for r in out["decision"]:
        if r["arm"]=="rc":print(r)


if __name__=="__main__":verify()
