"""Verify the DESIGN counts from untrained modules and published metadata alone."""
import re
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from lessons import HERE,load_json
from alias_model import Blended,Relational

ITEMS = (("voltage",),("matrix",),("intention","motion","influence"),
         ("program","link","origin","axes","pulse"),("page",),
         ("image","positions","age","done"),("metric","coupling"))


def rows():
    text = (HERE/"DESIGN.md").read_text(encoding="utf-8")
    table = re.findall(r"^\| [^|]*\| ([\d,]+) \| ([\d,]+) \|$",text,re.M)
    assert len(table)==len(ITEMS)
    return tuple(tuple(int(v.replace(",","")) for v in pair) for pair in table),text


def verify():
    torch.set_num_threads(1)
    expected,text = rows()
    # Only size and the final vocabulary extension enter construction.
    c = SimpleNamespace(inp=range(3722),lex=[""]*4015+["windmill"])
    counts = []
    for index,arm in enumerate("CG"):
        target = [v[index] for v in expected]
        for seed in (1,2,3):
            for cls in (Relational,Blended):
                net = cls(arm,c,seed)
                state = net.start(1)._asdict()
                used = sum(ITEMS,())
                assert len(set(used))==len(used)==len(state) and set(used)==set(state)
                got = [sum(state[field].numel() for field in section) for section in ITEMS]
                assert got==target
                total = sum(x.numel() for x in net.parameters())
                assert f"{total:,}" in text and f"**{sum(target):,}**" in text
            for stage in ("H1","H1R","Q1","Q1R"):
                folder = HERE/"results"/stage
                if not (folder/"digest.txt").exists():
                    continue
                meta = load_json(folder/f"{stage}_{arm}{seed}_language_result.json")["meta"]
                assert (meta["total"],meta["state"])==(total,sum(target))
        counts.append(total)
        print(arm,"parameters",total,"state",sum(target),"components",target)
    assert abs(counts[0]/counts[1]-1.)<.01


if __name__=="__main__":
    verify()
