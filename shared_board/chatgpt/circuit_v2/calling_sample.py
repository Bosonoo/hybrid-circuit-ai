"""Reproduce a locally selected, long but incoherent draft.
The text and the answers are unmodified private outputs. No retrieval or model calls.
"""
import argparse
from pathlib import Path
import json
import hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_cases as c


def make(h,verify=False):
    def get(p):
        return json.loads(p.read_bytes())
    root=h/"v2scriptoriumrollgraphearlyonceballadlarge1"
    src=get(root/"carry.json")
    raw=(root/"carry.private").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==src["proof"]
    assert hashlib.sha256((root/"settings.json").read_bytes()).hexdigest()==src["settings"]
    docs=json.loads(raw)
    rows,stats=c.audit("carry",docs)
    assert c.signature(rows)==src["items"] and stats==src["score"]
    j,d=1,1
    r=docs[d][j]
    t=r["story"]["text"]
    task=c.cases("carry")[j]
    v=rows[j+d*12]
    assert v["screen"] and v["late_item"] and v["ready"] and not v["complete"]
    words=c.old.clean(t)
    assert (len(words),words.count("james"),words.count("diver"))==(1818,60,0)
    s=c.questions("carry")
    lines=["A writing sample from the 52M circuit","SCRIPTORIUM    early    seed 1    carry    request 2    draw 2",
                    "", "I selected this draft after scoring. It kept the name and object through 1,818 words and stopped by itself. The plot drifts and the job answer is wrong. All model text below is unedited.",
                    "", "First request",task["request"],"", "Opening written by the model",r["opening"]["text"],
                    "", "Second request",c.prompts("carry")[j],"","Continuation written by the model",t,
                    "", "Three separate questions from the same final state"]
    for k,q in s.items():
        lines+=["",q,r[k]["text"]]
    dest=h/"private_readings"/"james_and_the_pocketbook_52_1.txt"
    data=("\r\n".join(lines)+"\r\n").encode("utf8")
    if not verify and not dest.exists():
        with dest.open("xb") as f: f.write(data)
    assert dest.read_bytes()==data
    assert hashlib.sha256(data).hexdigest()=="f9773d260bee02eb3a13917fdfded8e9fa703b6040449248ef7ba873beb23f54"
    print("verified",len(data),hashlib.sha256(data).hexdigest(),v["ready"],len(words),words.count("james"),words.count("pocketbook"),words.count("diver"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("--verify",action="store_true")
    make(**vars(cli.parse_args()))
