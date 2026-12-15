"""Inspect the proposed J2 and B1 dimensions without weights, examples or test scores."""
from pathlib import Path
import sys
from types import SimpleNamespace
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from state_map import ITEMS,rows
from candidate_model import Circuit
from modulation import expand
from contact_model import DRIVES,Mouse
from lessons import HERE,load_json


def verify():
    torch.set_num_threads(1)
    expected,text = rows()
    c = SimpleNamespace(inp=range(3722),lex=[""]*4015+["windmill"])
    total = []
    for index,arm in enumerate("CG"):
        for seed in (1,2,3):
            j = Mouse(arm,c,seed)
            expand(j,seed)
            b = Circuit(arm,c,seed)
            b.load_state_dict(j.state_dict(),strict=True)
            assert hasattr(b.think,"product")
            fields = {k:x.numel() for k,x in b.start(1)._asdict().items()}
            old = {k:x.numel() for k,x in j.start(1)._asdict().items()}
            added = DRIVES+1+j.pressure.r
            assert fields==dict(**old,gram=8192,coactivity=4096)
            assert len(fields)==19 and set(old)==set(sum(ITEMS,()))
            counted = [sum(old[k] for k in r) for r in ITEMS]
            counted[2] -= added
            assert counted==[r[index] for r in expected]
            size = sum(v.numel() for v in b.parameters())
            assert sum(v.numel() for v in j.parameters())==size
            count = sum(fields.values())
            assert count==sum(counted)+added+12288
            assert f"{size:,}" in text and f"{count:,}" in text
            for tag in ("J2","B1p"):
                name = arm+str(seed)
                folder = HERE/"results"/tag
                if not (folder/"digest.txt").exists():
                    continue
                if tag=="J2":
                    meta = load_json(folder/f"J2_{name}_language_result.json")["meta"]
                    assert (size,sum(old.values()))==(meta["total"],meta["state"])
                else:
                    report = load_json(folder/f"B1_{name}_package_result.json")
                    if report["source"]=="J2":
                        assert (fields,size)==(report["state"],report["parameters"])
        total.append(size)
        print(arm,size,"parameters,",count,"state values,",added,"more hand values")
    assert abs(total[0]/total[1]-1.)<.01


if __name__=="__main__":
    verify()
