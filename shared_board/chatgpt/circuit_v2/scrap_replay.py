"""Verify held-level counts on a previously scored synthetic trial.

Preserve the first result verbatim. Supplement it only if every original
record including the hash over ALL proposed and applied levels is identical.
"""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import checkpoint
from scrap_trial import record


def compare(original,retest):
    for key in ("source","study","deck","updates","actuated","seed","body","weights","units","limit"):
        assert original[key]==retest[key]
    assert set(original["turns"])==set(retest["turns"])
    for key,old in original["turns"].items():
        new=retest["turns"][key]
        assert old["replay"]==new["replay"] and old["delta"]==new["delta"]
        for past,present in zip(old["rows"],new["rows"],strict=True):
            assert all(v==present[k] for k,v in past.items())
            assert len(past["levels"])==64
            assert "raw_ticks" in present and "applied_ticks" in present


if __name__=="__main__":
    torch.set_num_threads(1)
    root=checkpoint.private("v2scrap_bookmarkwide1_control")
    old=json.loads((root/"result.json").read_bytes())
    dest=root/"supplement.json"
    if dest.exists():
        raise FileExistsError("supplement exists")
    new=record("bookmarkwide1","control")
    compare(old,new)
    with dest.open("x",encoding="utf8") as out:
        json.dump(new,out,allow_nan=False)
    print("All 96 paths matched.")
