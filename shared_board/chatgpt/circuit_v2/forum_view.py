"""Export a local FORUM viewer from hash-checked simulator interventions.

No model, operating system input or capture. The numbers on the page are
replay annotations and were never supplied to an actor.
"""
from pathlib import Path
from collections import defaultdict
import csv
from hashlib import sha256
import json
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import report
import forum_scores as grade
from forum_run import scene,DONORS,d,Display,trace_key,directory,name_of,PARENTS,KINDS

HERE=Path(__file__).resolve().parent
TESTS=("normal","foreign","foreign_intention")
PLATES=("swapped","reverse","aside_reverse")
TEMPLATE="__FORUM_DATA__"


def sign(raw):
    return sha256(raw).hexdigest()


def scalar(xy):
    return xy[...,0]+64*xy[...,1]


def ledger(name):
    with (HERE/"metrics"/("forum_"+name+".csv")).open(newline="",encoding="utf8") as stream:
        rows=csv.DictReader(stream)
        out={(r["arm"],int(r["seed"]),r["method"],r["deck"],r["probe"]):
             {k:int(r[k]) for k in ("pairs","changed","landed","both","together","unsafe","stuck")}
             for r in rows}
    return out


def read(path,stamp,hashes,ds,method,key):
    title=name_of(ds,method,key)
    assert grade.proof(path/(title+".json"))==hashes[title]
    doc,raw=grade.recover(path,title,stamp)
    assert (doc["deck"],doc["method"],doc["probe"],doc["restart"])==(ds,method,key,3)
    assert doc["commands"]==trace_key({k:raw[k] for k in ("commands","answer","current","authority","place")})
    return raw


def run(world,trace,opposite=False):
    cam=Display(world)
    bits=grade.grades(world,trace,True if opposite else None)
    path=[scalar(cam.xy)]
    for command in trace["commands"]:
        cam.apply(command)
        path.append(scalar(cam.xy)+4096*cam.down)
    assert np.all(trace["current"]==trace["current"][0:1])
    # Quantisation is for the confidence bar only. Use the original winner.
    current=trace["current"][0]
    return dict(xy=np.stack(path,1),choice=current.argmax(1),level=np.rint(current.max(1)*1000).astype(int),
        select=trace["place"][0],proper=bits["proper"].astype(int),stuck=bits["stuck"].astype(int))


def string(mark):
    key={pattern.tobytes():c for c,pattern in d.PATTERN.items()}
    return "".join(key[x.tobytes()] for x in mark)


def compact(z,j):
    return dict(x=z["xy"][j].tolist(),q=int(z["choice"][j]),c=int(z["level"][j]),
                side=int(z["select"][j]),hit=int(z["proper"][j]),stuck=int(z["stuck"][j]))


def material(arm,seed,mode,deck,src,matched,allpairs):
    path,stamp,receipts=src
    peer=DONORS[deck]
    home=scene(deck)
    other=scene(peer)
    assert (home["tracks"]==other["tracks"]).all()
    assert (home["legend"]==other["legend"][:,::-1]).all()
    assert np.array_equal(home["positions"],other["positions"])
    assert np.array_equal(home["side"],1-other["side"])
    donor=read(path,stamp,receipts,peer,mode,"normal")
    base,slow,intent=[read(path,stamp,receipts,deck,mode,k) for k in TESTS]
    eligible=None
    n=len(home["answer"])
    h=home["tracks"].shape[1]
    j=np.arange(n)^1
    assert np.array_equal(intent["current"][0],donor["current"][0][j])
    assert np.array_equal(donor["slow"],base["slow"])
    for key,z in zip(TESTS[1:],(slow,intent),strict=True):
        assert np.array_equal(base["commands"][:h],z["commands"][:h])
        assert np.array_equal(base["slow"],z["slow"])
        bits,different,first=grade.swap(home,z,base,donor,other)
        if eligible is not None:
            assert np.array_equal(eligible,first)
        eligible=first
        for m,table in ((eligible,matched),(different,allpairs)):
            numbers=grade.taken(bits,m)
            assert all(numbers[k]==v for k,v in table[arm,seed,mode,deck,key].items())
    variants=[run(home,base),run(other,donor),run(home,slow,True),run(home,intent,True)]
    records=[]
    for i in np.flatnonzero(np.repeat(different,2)):
        # A and B refer to the roles. = commits, ~ only mentions.
        f=int(i)
        flip=f^1
        history=[string(home["marks"][i,j,:3]) for j in (0,4,8,12)]
        person=string(home["marks"][i,h,:3])[0]
        assert history[2][1:2] in ("=","~")
        frames=[compact(q,flip if k==1 else f) for k,q in enumerate(variants)]
        assert frames[0]["x"][:h+1]==frames[2]["x"][:h+1]==frames[3]["x"][:h+1]
        assert frames[1]["q"]==frames[3]["q"]
        records.append(dict(idx=f,ok=int(eligible[f//2]),track=scalar(home["tracks"][i]).tolist(),
                           history=history,ask=person,labels=home["legend"][i].tolist(),
                           point=scalar(home["positions"][i]).tolist(),target=int(home["answer"][i]),
                           donor=int(other["answer"][flip]),panes=frames))
    return dict(arm=arm,seed=seed,mode=mode,deck=deck,rows=records,
        sha=grade.signature([receipts[name_of(deck,mode,k)] for k in TESTS]+[receipts[name_of(peer,mode,"normal")]]))


def content():
    panels=[]
    matched=ledger("swap")
    allpairs=ledger("opposite")
    for seed in (1,2,3):
        for arm in PARENTS:
            path=directory(Path("."),arm,seed)
            stamp=report.read(path/"settings.json")
            hashes=report.read(path/"complete.json")
            assert stamp==grade.plan(*grade.training(dict(arm=arm,seed=seed),defaultdict(list)))
            for method in KINDS:
                for deck in PLATES:
                    panels.append(material(arm,seed,method,deck,(path,stamp,hashes),matched,allpairs))
    return dict(letters=d.LETTERS,panels=panels)


def export(root,name):
    assert root.resolve()==report.DATA.resolve() and name.isidentifier() and name.isascii()
    page=(HERE/"forum_view.html").read_text(encoding="utf8")
    assert page.count(TEMPLATE)==1
    data=content()
    raw=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<","\\u003c")
    doc=page.replace(TEMPLATE,raw).encode("utf8")
    path=root/"private_readings"/(name+".html")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(doc)
    assert doc==path.read_bytes()
    print(name,len(data["panels"]),sum(len(g["rows"]) for g in data["panels"]),len(doc),sign(doc))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    args=cli.parse_args()
    export(args.root,args.name)
