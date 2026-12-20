"""Verify displayed contacts independently using just the HTML and public counts."""
from pathlib import Path
import argparse
import csv
import json
import math
import hashlib


def unpack(page):
    head,tail=page.split('<script type="application/json" id="records">')
    raw,after=tail.split("</script>",1)
    assert "__FORUM_DATA__" not in page
    assert head+"<script type=\"application/json\" id=\"records\">__FORUM_DATA__</script>"+after==Path(
             __file__).with_name("forum_view.html").read_text(encoding="utf8")
    return json.loads(raw)


def target(row,p):
    hands=row["labels"]
    if p==1:
        hands=hands[::-1]
    return row["point"][hands.index(row["target"] if p==0 else row["donor"])]


def check_row(row):
    home,donor,slow,key=row["panes"]
    assert row["donor"]!=row["target"]
    assert row["history"][2][1]==("~" if row["idx"]%2==0 else "=")
    assert key["q"]==donor["q"] and key["c"]==donor["c"]
    h=len(row["track"])
    assert home["x"][:h+1]==key["x"][:h+1]==slow["x"][:h+1]
    for p,z in enumerate(row["panes"]):
        assert z["q"] in range(6) and z["c"] in range(166,1001)
        x=z["x"]
        assert all(a%4096<36*64 and 0<=a<8192 for a in x)
        assert len(x)==h+15 and x[0]<4096
        xy=lambda a:(a%64,(a%4096)//64)
        assert all(max(abs(i-j) for i,j in zip(xy(a),xy(b)))<=6 for a,b in zip(x,x[1:]))
        events=[(idx+1,xy(b)) for idx,(a,b) in enumerate(zip(x,x[1:])) if a<4096<=b]
        assert bool(x[-1]>=4096)==bool(z["stuck"])
        proper=len(events)==1 and events[0][0]>h and not z["stuck"] and math.dist(events[0][1],xy(target(row,p)))<=4
        assert z["hit"]==int(proper)
    return home["q"]==row["target"] and donor["q"]==row["donor"]


def validate(data):
    assert data["letters"]=="XOHKTL"
    summary={}
    total=0
    digests=set()
    for g in data["panels"]:
        assert g["deck"] in ("swapped","reverse","aside_reverse")
        digests.add(g["sha"])
        rows=g["rows"]
        assert len(rows)==192 and len({r["idx"] for r in rows})==192
        total+=len(rows)
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            assert a["idx"]^1==b["idx"] and b["target"]==a["donor"] and a["target"]==b["donor"]
            ok,opp=check_row(a),check_row(b)
            assert a["ok"]==b["ok"]==int(ok and opp)
        for kind in ("opposite","swap"):
            used=[r for r in rows if kind=="opposite" or r["ok"]]
            for z,what in ((2,"foreign"),(3,"foreign_intention")):
                direct=[r["panes"][z]["q"]==r["donor"] for r in used]
                contact=[r["panes"][z]["hit"] for r in used]
                both=[a*b for a,b in zip(direct,contact,strict=True)]
                summary[kind,g["arm"],g["seed"],g["mode"],g["deck"],what]=dict(pairs=len(used)//2,changed=sum(direct),
                    landed=sum(contact),both=sum(both),together=sum(a*b for a,b in zip(both[::2],both[1::2])))
    assert len(summary)==144 and total==6912 and len(digests)==36
    for k in ("opposite","swap"):
        p=Path(__file__).parent/"metrics"/("forum_"+k+".csv")
        with p.open(newline="",encoding="utf8") as stream:
            for row in csv.DictReader(stream):
                if row["probe"] not in ("foreign","foreign_intention"):
                    continue
                key=k,row["arm"],int(row["seed"]),row["method"],row["deck"],row["probe"]
                r=summary.pop(key)
                assert all(int(row[w])==v for w,v in r.items())
    assert not summary
    return total


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    args=cli.parse_args()
    assert args.name.isidentifier()
    raw=(args.root/"private_readings"/(args.name+".html")).read_bytes()
    n=validate(unpack(raw.decode("utf8")))
    print(n,"visits",4*n,"trajectories, 144 matched summaries",hashlib.sha256(raw).hexdigest())
