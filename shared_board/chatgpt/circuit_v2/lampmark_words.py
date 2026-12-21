"""Supplement LAMPMARK with a check that distinguishes word choice from left spacing."""
from pathlib import Path
from hashlib import sha256
import csv
import argparse
import io
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sidelight_lessons as practice
from lampmark_rank import returned


def count(h):
    cases=[x for x in practice.lessons("blind") if x["target"]]
    assert len(cases)==24
    for i in (1,2,3):
        for a in ("barebriefbase","bareequalres","onceballadlarge"):
            p=h/("v2lampmark"+a+str(i))
            f=p/"result.json"
            if not f.is_file():
                continue
            r=json.loads(f.read_bytes())
            raw=(p/"tables.private").read_bytes()
            assert sha256(raw).hexdigest()==r["record"]
            data=json.loads(raw)
            check=p/"restart.json"
            if check.exists():
                c=json.loads(check.read_bytes())
                assert c["source"]==sha256(f.read_bytes()).hexdigest() and c["n"]==24
                assert c["checks"]==practice.signature(data["optical"])
            for k in ("denied","blank","own","bare","twin"):
                scores=[]
                for j,x in enumerate(cases):
                    row=data["optical"][j//12]["answers"][k][j%12]
                    donor=next(w[-1] for w in practice.CHALLENGE if w[0]==x["subject"])
                    name=donor if k=="twin" else x["name"]
                    regular=returned(row,name)[0]
                    stripped=returned(dict(row,text=" "+row["text"].lstrip()),name)[0]
                    assert stripped>=regular
                    scores.append((regular,stripped))
                aligned,loose=[sum(xs) for xs in zip(*scores)]
                assert aligned==r["totals"][k]
                yield dict(actor=a,seed=i,mode=k,confirmed=int(check.is_file()),n=len(scores),
                          with_space=aligned,ignoring_left_space=loose,only_spacing=loose-aligned,
                          record=r["record"])


def work(h,build):
    stats=list(count(h))
    if not stats:
        return
    text=io.StringIO()
    w=csv.DictWriter(text,fieldnames=list(stats[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(stats)
    path=Path(__file__).with_name("metrics")/"lampmark_spacing.csv"
    if build:
        path.write_bytes(text.getvalue().encode())
    assert path.read_text(encoding="ascii")==text.getvalue()
    print(len(stats),sha256(text.getvalue().encode()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h",type=Path)
    parser.add_argument("--build",action="store_true")
    work(**vars(parser.parse_args()))
