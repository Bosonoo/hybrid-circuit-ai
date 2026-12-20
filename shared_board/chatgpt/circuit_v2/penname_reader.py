"""Build a self-contained private ink replay from real PENNAME motor trials."""
import argparse
import json
import re
from pathlib import Path
import sys
from hashlib import sha256

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from bookplate_cases import displays,FAMILIES,ROLES
from penname_cases import layout
from penname_run import score
from penname_world import Paper
from penname_fit import receipt


def read(path):
    return json.loads(path.read_bytes())


def run(root,family,seed):
    folder=root/("v2pennamebook"+family+str(seed))
    source=root/("v2bookplatebooklive"+family+str(seed))
    all_rows=read(folder/"complete.json")["parts"]
    assert len(all_rows)==144
    answer=[]
    for i,d in enumerate(displays()):
        key="exam"+str(d["group"])+"_"+str(d["role"])+d["view"]
        doc=read(folder/(key+".json"))
        assert all_rows[key]==receipt(folder/(key+".json"))
        assert doc["index"]==i and doc["file"]==receipt(source/(key+".json"))
        earlier=read(source/(key+".json"))
        assert doc["trace"]==receipt(folder/(key+".npy"))
        assert doc["text"]==receipt(folder/(key+".private"))
        raw=(folder/(key+".private")).read_bytes().decode("ascii")
        old=(source/(key+".private")).read_bytes()
        assert sha256(old).hexdigest()==earlier["text"]
        a=np.load(folder/(key+".npy"),allow_pickle=False)
        b=np.load(source/(key+".npy"),allow_pickle=False)
        n=doc["menu"]
        assert sha256(b.tobytes()).hexdigest()==earlier["trace"]
        assert n==earlier["way"]["move"] and np.array_equal(a[:n],b[:n])
        spec=layout(seed,i)
        paper=Paper(spec,doc["start"])
        def point():
            return [round(paper.x),round(paper.y),int(paper.down)]
        hand=[point()]
        dots=[]
        last=set()
        for tick,action in enumerate(a[n:],1):
            paper.step(action)
            hand.append(point())
            if len(last)<len(paper.pen):
                dots.extend([tick,x,y] for x,y in sorted(paper.pen-last))
                last.update(paper.pen)
        assert len(hand)==doc["n"]+1 and len(dots)==doc["ink"]
        metrics=score(last,raw.upper(),spec)
        assert all(doc[k]==v for k,v in metrics.items())
        way=earlier["way"]
        chosen=bool(way["choices"]==[2,1] and way["entered"] and way["doc"] and
                    way["seen"] and way["opened"]==1 and not (way["missed"] or way["held"]))
        kept=bool(doc["shape"] and doc["quiet"]==10 and doc["ended"] and doc["restart"]==10
                  and not (doc["held"] or doc["fault"] or doc["leak"])
                  and raw.strip().lower()==old.decode("ascii").strip().lower())
        answer.append(dict(id=i,role=ROLES[d["role"]],story=d["body"],ask=d["prompt"],name=d["value"],
            reply=raw.upper(),entered=bool(doc["entry"]),menu=way["choices"],time=n,
            prior=old.decode("ascii"),kept=kept,faithful=chosen and kept,
            right=chosen and kept and raw.strip().lower()==d["value"].lower(),
            hand=hand,dots=dots,spec=spec,seen=bool(way["read"])))
    return dict(family=family,seed=seed,rows=answer)


def build(root,families,seeds,name):
    root=root.resolve(strict=True)
    target=root/"private_readings"
    assert re.fullmatch("[a-z][a-z0-9_]{0,30}",name)
    target.mkdir(exist_ok=True)
    assert target==target.resolve(strict=True) and not target.is_relative_to(HERE)
    data=[run(root,family,seed) for family in families for seed in seeds]
    for block in data:
        rows=block["rows"]
        print(block["family"],block["seed"],len(rows),sum(x["entered"] for x in rows),
            sum(x["kept"] for x in rows),sum(x["right"] for x in rows),
            sum(len(x["dots"]) for x in rows),flush=True)
    page=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    assert page.count("__TRIALS__")==1
    blob=page.replace("__TRIALS__",json.dumps(data,ensure_ascii=True,
        separators=(",",":"),allow_nan=False).replace("<","\\u003c")).encode("utf8")
    file=target/(name+".html")
    assert not file.is_symlink()
    if file.is_file():
        assert file.read_bytes()==blob
    else:
        with file.open("xb") as stream:
            stream.write(blob)
    print("local",len(blob),receipt(file),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("--families",choices=FAMILIES,nargs="+",default=["balladlarge"])
    cli.add_argument("--seeds",choices=(1,2,3),nargs="+",type=int,default=[1,2,3])
    a=cli.parse_args()
    build(a.root,a.families,a.seeds,a.name)
