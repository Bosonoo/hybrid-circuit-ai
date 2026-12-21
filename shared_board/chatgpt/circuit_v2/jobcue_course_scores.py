"""JOBCUE. Check the actual Independent teaching streams, including rehearsal."""
from collections import Counter
from pathlib import Path
import sys
import os
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault("RAYON_NUM_THREADS","1")
from tokenizers import Tokenizer
import report
from orchard_pack import unpack
import autograph_course as a
import jobcue_cases as c

H=report.DATA


def examine(i,codec):
    p=a.folder(H,i)
    cfg=report.read((p/"settings.json").relative_to(H))
    assert cfg["lock"]==a.SEAL and cfg["course"]==a.freeze() and cfg["seed"]==i
    assert cfg["alphabet"]==a.ALPHABET
    for code,v in cfg["code"].items():
        assert a.sha(Path(__file__).with_name(code+".py"))==v
    src=p/"independent.u16"
    mat=np.fromfile(src,dtype="<u2").reshape(a.BATCH,-1)
    assert a.digest(mat)==cfg["schedule"]["independent"]["stream"] and len(mat)==16
    raw,norm=Counter(),Counter()
    for stream in mat:
        for role,text in unpack(stream&a.CODE,codec):
            if role==1:
                raw[text]+=1
                norm[a.normalized(text)]+=1
    assert sum(raw.values())>0
    for panel in c.PANELS:
        for question,msg in c.prompts(panel).items():
            yield dict(seed=i,panel=panel,q=question,question=c.signature(msg),
              exact=raw[msg],normalized=norm[a.normalized(msg)],owner=sum(raw.values()),
              stream=cfg["schedule"]["independent"]["stream"],settings=a.sha(p/"settings.json"))


def emit():
    path=H/"v2books/edition1/alphabet.json"
    assert a.sha(path)==a.ALPHABET
    codec=Tokenizer.from_file(str(path))
    tallies=[r for i in (1,2,3) for r in examine(i,codec)]
    assert len(tallies)==144
    report.output("jobcue_course.csv",tallies)
    print("JOBCUE practice",len(tallies),[(z["seed"],z["q"],z["exact"]) for z in tallies
                      if z["panel"]=="return" and z["normalized"]])


if __name__=="__main__":
    emit()
