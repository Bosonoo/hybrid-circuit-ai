"""K1. Recreate the shipping check from aggregate observations on disk."""
from pathlib import Path
import sys
import argparse

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json


def report(export=False,prefix="I1R"):
    folder = HERE/"results"/"K1"
    lines = [f"K1 | Offline packages against {prefix} on CPU. Simulated pen on a blank square.",
             "Checksums include the exact vocabulary. Practice exchanges are absent from the package.",
             "One held conversation per run including a restore after five messages. 1,424 ticks.",
             "Counts of contact ticks describe execution only. No picture or language accuracy grade.",
             "Run    bytes     tensors   messages   ticks   contact   parity    resume    length limit"]
    inputs = {}
    bundles = set()
    for s in "123":
        for arm in "CG":
            name = arm+s
            f = f"K1_{name}_result.json"
            if export:
                save_json(folder/f,load_json(WORK/f))
            x = load_json(folder/f)
            base = load_json(folder.parent/prefix/f"{prefix}_{name}_assembly_result.json")
            assert x["model"]==base["model_hash"] and x["source"]==prefix and x["name"]==name
            assert len(x["bundle"])==64 and x["bundle"] not in bundles
            bundles.add(x["bundle"])
            assert x["ticks"]==1424 and x["messages"]>5 and 0<=x["contact_ticks"]<=1424
            assert x["exact"] and x["resume"] and x["rejected_long"]
            if arm=="C":
                inputs[s] = x
            else:
                assert all(x[k]==inputs[s][k] for k in ("panel","words","inputs","messages","ticks"))
            lines.append(f"{name}   {x['bytes']:9d}      {x['weights']:3d}       {x['messages']:3d}    "
                         f"{x['ticks']:4d}     {x['contact_ticks']:4d}     pass      pass       pass")
    assert len(set(q["panel"] for q in inputs.values()))==3
    lines.append("C and G both passed every execution check. Both parity predictions correct.")
    digest = "\n".join(lines)+"\n"
    if export:
        (folder/"digest.txt").write_text(digest,encoding="utf-8",newline="\n")
    else:
        assert (folder/"digest.txt").read_text(encoding="utf-8")==digest
    print(digest)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix",default="I1R")
    ap.add_argument("--export",action="store_true")
    args = ap.parse_args()
    report(args.export,args.prefix)
