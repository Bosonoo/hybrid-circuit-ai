"""Index one locally produced language run, without reading a checkpoint pickle.

The adjacent JSON and flat weights are the portable format the offline
reader and examiner accept. For private runs only. Never replace files.
"""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from books_source import fingerprint


def export(run):
    if run.is_symlink():
        raise ValueError("local training output expected")
    run=run.resolve(strict=True)
    if run.is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError("weights belong outside the checkout")
    if not run.is_dir() or run.suffix:
        raise ValueError("requires an output directory with no suffix")
    dest=run.with_suffix(".json")
    copy=run.with_suffix(".f32")
    weights=run/"parameters.f32"
    plan=json.loads((run/"plan.json").read_text(encoding="utf8"))
    with (run/"progress.jsonl").open(encoding="utf8") as src:
        rows=[json.loads(s) for s in src]
    conf=plan["config"]
    tag=rows[-1]
    if rows[0]["hash"]!=plan["hash"] or plan["hash"]!=sha256(
            json.dumps(conf,sort_keys=True,allow_nan=False).encode()).hexdigest():
        raise ValueError("configuration identity")
    if tag["kind"]!="finished" or tag["step"]!=tag["through"] or sum(
            r["n"] for r in rows if r["kind"]=="train")!=tag["through"]-tag["first"]:
        raise ValueError("missing progress")
    if weights.stat().st_size!=4*conf["count"] or fingerprint(weights)!=tag["sha256"]:
        raise ValueError("weight integrity")
    if any(p.exists() or p.is_symlink() for p in (dest,copy)):
        raise FileExistsError("choose a fresh output")
    with weights.open("rb") as source,copy.open("xb") as out:
        shutil.copyfileobj(source,out)
    if fingerprint(copy)!=tag["sha256"]:
        raise ValueError("copy changed")
    with dest.open("x",encoding="utf8") as out:
        json.dump(dict(plan=plan,progress=rows),out,sort_keys=True,allow_nan=False)
    print("indexed",tag["step"],tag["sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    export(p.parse_args().run)
