"""Independent fingerprints of the untrained tensors. No weights on the board."""
from pathlib import Path
import sys
import argparse
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_starts import design,compare,WORK,load_json,save_json
from lessons import HERE

FOLDER = HERE/"results"/"CADx"


def check(tag,export=False):
    file = FOLDER/f"{tag}_starts_result.json"
    if export:
        old = compare(tag,WORK,WORK/"native")
        assert old==load_json(WORK/file.name)
        save_json(file,old)
    data = load_json(file)
    names,factory = design(tag)
    assert set(data)==set(names)
    for n,d in data.items():
        for k in ("first","second"):
            assert re.fullmatch("[0-9a-f]{64}",d[k])
        assert (d["first"]!=d["second"])==(d["bits"]>0)
        net = factory(n[0],int(n[1]))
        assert d["count"]==sum(p.numel() for p in net.parameters())
        assert 0<=d["changed"]<=d["bits"]<=d["count"]
        assert 0.<=d["mean"]<=d["maximum"]<1.e-5
        if tag=="CA1":
            assert load_json(HERE/"results"/tag/f"{tag}_{n}_result.json")["meta"]["model_parent"]==d["first"]
        if n[0]=="C":
            assert d==data["F"+n[1]]
    return data


def report(export=False):
    out = FOLDER/"initial.txt"
    lines = ["Before scores. First and second initialization, same scripts and seeds.",
             "First torch 2.14.1 and NumPy 2.5.5. Second torch 2.9.1 and NumPy 2.3.4.",
             "Both CPU draws before moving to the training device.",
             "CA1R and CAD require the first. CADx and CW1 require the second.",
             "Model values positions_with_different_bits unequal_values max_absolute mean_absolute"]
    for tag in ("CA1","CW1"):
        x = check(tag,export)
        for n,d in sorted(x.items()):
            lines.append(f"{tag} {n} {d['count']} {d['bits']} {d['changed']} "+
                         f"{d['maximum']:.11g} {d['mean']:.11g}")
    result = "\n".join(lines)+"\n"
    if export:
        out.write_text(result,encoding="utf-8",newline="\n")
    assert out.read_text(encoding="utf-8")==result
    print(result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    report(p.parse_args().export)
