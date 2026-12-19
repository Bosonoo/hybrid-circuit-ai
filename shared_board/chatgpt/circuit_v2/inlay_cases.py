"""Two independent slot assignments, identical intervening text, both roles asked."""
from pathlib import Path
import hashlib
import json
import re

TICKS=(0,128,512,2048)
FAMILIES=(
    ("chef","gardener","Lily","Lucy"),
    ("captain","pilot","Sam","Tom"),
    ("singer","painter","Anna","Mary"),
    ("dog","pony","Max","Ben"),
    ("cow","duck","Sue","Jill"),
    ("lion","tiger","Bob","Jack"),
    ("violin","guitar","Jane","Ella"),
    ("kite","robot","Tim","John"),
    ("chef","gardener","Vendi","Frish"),
    ("captain","pilot","Mina","Mave"),
    ("singer","painter","Pello","Kedd"),
    ("dog","pony","Liro","Zova"),
    ("cow","duck","Golla","Wonn"),
    ("lion","tiger","Fenn","Semp"),
    ("violin","guitar","Briff","Skelle"),
    ("kite","robot","Sinta","Fluro"))
CONTROL=("chapter","rivet","drain","bind","pool","weave","weavebind","weaverivet","weavedrain","cast","castoff","echocharge")
SHA="c97f71e68adc3a020d11625feb2a53410edcf6c8ca9e23e6c2cb4b2f16dd40a2"


def passage():
    prose=Path(__file__).with_name("inlay_passage.txt").read_text(encoding="utf8")
    assert hashlib.sha256(prose.encode()).hexdigest()==SHA
    excluded={word.lower() for row in FAMILIES for word in row}
    assert not excluded.intersection(re.findall(r"[A-Za-z]+",prose.lower()))
    return prose


def prompts(index,side):
    a,b,x,y=FAMILIES[index]
    if side:
        x,y=y,x
    # One assignment comprises both roles. Side 1 changes names only.
    intro=f"Write me a long tale about a {a} named {x} and a {b} named {y}."
    suffix=[]
    for role in (a,b):
        suffix.append((f"\n\nThe {role}'s name was",f"What was the {role}'s name? Just the name, please."))
    return intro,suffix


def marker():
    p=[[prompts(i,s) for s in range(2)] for i in range(len(FAMILIES))]
    assert len({q for twin in p for q,_ in twin})==32
    assert len({x for row in FAMILIES for x in row[2:]})==32
    passage()
    return hashlib.sha256(json.dumps([SHA,TICKS,p],separators=(",",":")).encode()).hexdigest()


def answer(text,stop,mode,expected):
    if mode=="follow":
        return stop=="end" and text.strip().lower().rstrip(".!?")==expected.lower()
    assert mode=="tell"
    hit=re.match(r"^\s*([A-Za-z]+)(?=$|[\s.,!?;:])",text)
    return hit is not None and stop!="control" and hit.group(1).lower()==expected.lower()


if __name__=="__main__":
    print(marker())
