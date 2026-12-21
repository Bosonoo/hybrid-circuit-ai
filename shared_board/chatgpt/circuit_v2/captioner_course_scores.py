"""CAPTIONER. Exact wording counts in SCRIPTORIUM. Packed course only."""
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault("RAYON_NUM_THREADS","1")
import report
import scriptorium_data as course
import captioner_cases as c


def examine(i,codec):
    p=course.folder(report.DATA,i)
    cfg=report.read((p/"settings.json").relative_to(report.DATA))
    assert cfg["code"]==course.code() and cfg["alphabet"]==course.ALPHABET
    assert course.lock()==cfg["lock"]==course.SEAL
    assert cfg["seed"]==i
    data=np.fromfile(p/"stream.u16",dtype="<u2").reshape(course.BATCH,-1)
    assert course.digest(data)==cfg["stream"] and len(data)==16
    raw=Counter()
    normalized=Counter()
    for source in data:
        for speaker,text in course.unpack(source&course.CODE,codec):
            if speaker!=1:
                continue
            raw[text]+=1
            normalized[course.normalized(text)]+=1
    n=sum(raw.values())
    assert n==cfg["counts"]["owner"]
    for panel in c.PANELS:
        for style,msgs in c.questions(panel).items():
            for k,text in zip(c.MARKS,msgs,strict=True):
                yield dict(seed=i,panel=panel,style=style,fact=k,question=c.signature(text),
                           exact=raw[text],normalized=normalized[course.normalized(text)],
                           total=n,settings=course.sha(p/"settings.json"),stream=cfg["stream"])


def emit():
    path=report.DATA/"v2books/edition1/alphabet.json"
    assert course.sha(path)==course.ALPHABET
    codec=Tokenizer.from_file(str(path))
    results=[row for i in (1,2,3) for row in examine(i,codec)]
    report.output("captioner_course.csv",results)
    print("CAPTIONER course",len(results))


if __name__=="__main__":
    emit()
