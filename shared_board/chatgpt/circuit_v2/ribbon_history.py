"""Preserve and independently account for the first time-only observation."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ribbon_cases import SECTIONS,questions,stamp,grade
from ribbon_repeat import FIRST,trace


def src(name):
    return sha256(Path(__file__).with_name(name+".py").read_bytes()).hexdigest()


def reproduce(root):
    import torch
    import ribbon_first
    # Only the old file name used for a source receipt is different.
    ribbon_first.source=lambda name:src("ribbon_first" if name=="ribbon_screen" else name)
    with torch.inference_mode():
        ribbon_first.simulation(root,"balladlarge",1)


def emit():
    import report
    from ribbon_page_scores import replay
    from keyway_world import atlas
    root=report.DATA
    primary=Path(FIRST)
    if not (root/primary/"settings.json").exists():
        return
    settings=report.read(primary/"settings.json")
    assert settings["driver"]==src("ribbon_first") and settings["packet"]==stamp()
    bank,bank_hash=atlas(root)
    assert settings["bank"]==bank_hash and settings["actor"]==src("ribbon_cell")
    rows=[]
    for section in SECTIONS:
        d=Path("v2ribbondirectballadlarge1")/("desk0"+section+".json")
        if not (root/d).exists():
            continue
        proof=report.read(d)
        private=(root/d.with_suffix(".private")).read_bytes()
        assert sha256(private).hexdigest()==proof["sha256"] and settings["speech"]==proof["config"]["sha256"]
        replies=json.loads(private)
        for j in range(len(questions(0,section))):
            turn=section+str(j)
            f=primary/(turn+".json")
            if not (root/f).exists():
                continue
            record=report.read(f)
            doc,words,commands=trace(root/primary,turn)
            assert doc==record and np.isfinite(commands).all()
            simulator=replay(f,record,bank)
            original=replies[j]["text"].encode("ascii")
            common=next((p for p,(x,y) in enumerate(zip(original,words)) if x!=y),min(len(original),len(words)))
            rows.append(dict(**record,direct_chars=len(original),same_prefix=common,entry_digest=proof["sha256"],
                             visible_words=grade(0,section,j,simulator.text,"lost")["words"],
                             early_submit=simulator.early,after_ticks=simulator.checked_tail,
                             qualified=False,observation="historical"))
    if rows:
        report.output("ribbon_page_first.csv",rows)
    print("RIBBONPAGE first",len(rows),"earlier turns")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--reproduce",type=Path)
    a=p.parse_args()
    if a.reproduce:
        reproduce(a.reproduce)
    else:
        emit()
