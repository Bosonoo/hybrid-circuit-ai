"""Repeat the first complete timed driver under the same independent piece cap.
The original driver's files and all other inputs remain read-only.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ribbon_cases import SECTIONS,limit,questions


FIRST="v2ribbonscreenballadlarge1"
SECOND="v2ribbonrepeatballadlarge1"


class Repeat(os.PathLike):
    """Route a single output directory without changing the frozen runner."""
    def __init__(self,root):
        self.root=root

    def __fspath__(self):
        return os.fspath(self.root)

    def glob(self,pattern):
        return self.root.glob(pattern)

    def __truediv__(self,name):
        return self.root/(SECOND if name==FIRST else name)


def trace(folder,turn):
    doc=json.loads((folder/(turn+".json")).read_bytes())
    text=(folder/(turn+".private")).read_bytes()
    x=np.load(folder/(turn+".npy"),allow_pickle=False)
    assert x.dtype==np.float32 and x.shape==(doc["used"],3) and np.isfinite(x).all()
    assert sha256(x.tobytes()).hexdigest()==doc["trace"]
    assert sha256(text).hexdigest()==doc["text"]
    return doc,text,x


def audit(root):
    first=root/FIRST
    other=root/SECOND
    if not (other/"settings.json").exists():
        return []
    a,b=[json.loads((d/"settings.json").read_bytes()) for d in (first,other)]
    def src(label):
        return sha256(Path(__file__).with_name(label+".py").read_bytes()).hexdigest()
    assert a["driver"]==src("ribbon_first") and b["driver"]==src("ribbon_screen")
    assert dict(a,driver=b["driver"])==b
    out=[]
    for part in SECTIONS:
        for j in range(len(questions(0,part))):
            turn=part+str(j)
            if not (other/(turn+".json")).is_file():
                continue
            before,v,x=trace(first,turn)
            after,w,y=trace(other,turn)
            same=min(len(x),len(y))
            assert before["first"]==after["first"] and after["draws"]<=limit(part,j)[0]
            exact=np.array_equal(x[:same],y[:same])
            prefix=(v[:len(w)]==w)
            identical=len(x)==len(y) and v==w and exact
            assert exact and prefix and (identical or (after["exhausted"] and len(x)>=len(y)))
            out.append(dict(branch=part,turn=j,original=len(x),bounded=len(y),overlap=same,
                       original_sha256=before["trace"],bounded_sha256=after["trace"],
                       equal_actions=exact,equal_text_prefix=prefix,identical=identical,
                       original_chars=len(v),bounded_chars=len(w),exhausted=after["exhausted"],
                       **{"first_"+k:before[k] for k in ("fault","presses",
                           "submitted","retries","applied","wrong","early","held","clean","after","over",
                           "words","answered","restart","misses","lines","text","seconds")}))
    return out


def emit():
    import report
    rows=audit(report.DATA)
    if rows:
        report.output("ribbon_repeat.csv",rows)
    print("RIBBONPAGE verified repeats",len(rows))


def run(root):
    import torch
    import ribbon_screen
    assert all((root/FIRST/(part+".done")).is_file() for part in SECTIONS)
    with torch.inference_mode():
        ribbon_screen.simulation(Repeat(root),"balladlarge",1)
    rows=audit(root)
    assert len(rows)>=len(SECTIONS)
    for r in rows:
        print(r["branch"],r["turn"],r["overlap"],r["identical"],r["exhausted"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path,nargs="?")
    opts=cli.parse_args()
    if opts.root:
        run(opts.root)
    else:
        emit()
