"""Measure the unchanged released circuit before expanding the language contacts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import json
from collections import Counter
import torch

from books_raw import public_sample
import release


PROMPTS=[
 "Why does a wet shirt dry when you hang it outside?",
 "Please reply with just the word silver.",
 "I have six pears. I give two away. How many pears do I have left?",
 "Lina got here before Mira. Mira got here before Rob. Who arrived last?",
 "Give me two different uses for a paper bag.",
 "What could I say to a friend who lost a game?",
 "Tell me a story about a boat that fears water.",
 "I was thinking about writing a note. Please wait until I ask. What will you do?",
]


def coverage(sample,dw):
    rows={}
    for topic,texts in sample.items():
        lost=Counter(ch for text in texts for ch in text if ch not in dw.CHARS)
        encoded=0
        errors=0
        for text in texts:
            try:
                encoded+=int(dw.decode(dw.encode(text))==text)
            except UnicodeEncodeError:
                errors+=1
        rows[topic]=dict(n=len(texts),roundtrip=encoded,errors=errors,chars=sum(map(len,texts)),
                         missing=sum(lost.values()),distinct_missing=len(lost),
                         missing_digits="".join(s for s in "0123456789" if s in lost))
    return rows


def baseline():
    torch.set_num_threads(1)
    path=release.HOME/"v2books"/"release_floor.json"
    if path.exists():
        raise FileExistsError("Baseline already present")
    release.verify()
    old=release.legacy()
    report=dict(coverage=coverage(public_sample(),old.dw),maximum=256,questions=PROMPTS,seeds=[])
    assert all(old.dw.decode(old.dw.encode(q))==q for q in PROMPTS)
    print(report["coverage"],flush=True)
    for seed in (1,2,3):
        net=release.load(seed)
        class Arm:
            dev="cpu"
            run=staticmethod(net)
        got=[old.say_on(Arm(),[q],net.start(1),max_len=256)[0][0] for q in PROMPTS]
        exact=release.fixture(seed,net)["exact"]
        report["seeds"].append(dict(seed=seed,old_correct=exact,outputs=got))
        print(seed,exact,[len(v) for v in got],flush=True)
    with path.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    baseline()
