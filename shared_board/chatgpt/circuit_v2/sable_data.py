"""SABLE. Reuse a byte-identical, verified FORESHADOW course.

No user's messages, screens, saved activations, human notes or trained deltas
are carried into the lesson. Replicate only these four approved files.
"""
from pathlib import Path
import sys
import os
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreshadow_data import mark,unique
from local_headroom import wait_disk

COURSES=["e97cc55cdc4cfd35a105d929ad2571e40d148486c9c6888ab7b1ae09a8adfda7","cacd0669f88b200bddfa673d96cd84d9de776d772ad4b9170fa9efc0d62d1ff6","66849412399a8cc9df2a1e88bd1d2248f1714e5935190a627651012d6a6b0d84"]


def copy(h,i):
    assert sys.flags.isolated and not sys.flags.optimize and i in (1,2,3)
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    source=h/("v2foreshadow"+str(i))
    root=h/("v2sable"+str(i))
    assert source.resolve()==source and root.resolve()==root
    b=(source/"deck.json").read_bytes()
    assert mark(b)==COURSES[i-1]
    deck=json.loads(b)
    assert deck["seed"]==i
    files=deck["payload"]
    assert set(files)=={"dialogue.i16","forecast.i16","branches.json"}
    wait_disk(h)
    root.mkdir(exist_ok=True)
    for k,v in files.items():
        p=source/k
        assert p.is_file()and p.resolve()==p
        x=p.read_bytes()
        assert mark(x)==v and (root/k).resolve()==root/k
        unique(root/k,x)
    assert (root/"deck.json").resolve()==root/"deck.json"
    print(i,unique(root/"deck.json",b),deck["answers"],deck["maximum"])


if __name__=="__main__":
    for i in sys.argv[2:]:copy(Path(sys.argv[1]).resolve(),int(i))
