"""CLOSINGS. Public LONGVIEW recount only. No model, private drafts or imports from training."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import csv
import io
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reread import ROOT,MODELS,LABEL,read

VERSIONS=("original","fade","steady")
PROBES=("untouched","sham","swap","erase")
KEYS=("view","arm","seed","mode")
ANSWERS=("item","job","change_ack","change_prop","change_name","sham_ack","sham_prop","sham_name")
AGG=("nwords","first100","after900","object_late","mark","all_answers","through","reached_swap",
     "stopped_reply","overuse","varied","other","needed")+tuple("get_"+k for k in ANSWERS)


def mark(row):
    def get(k):
        value=int(row[k])
        if k!="nwords" and value not in (0,1):
            raise ValueError(k)
        return value
    n=get("nwords")
    if n<0:
        raise ValueError("words")
    a=get("after900")
    b=get("object_late")
    early=get("first100")
    if n<=900 and (a or b):
        raise ValueError("late without opportunity")
    t=get("stopped_reply")
    who=get("get_change_name")*get("get_sham_name")
    item=get("get_item")
    obj=item*get("get_change_prop")*get("get_sham_prop")
    full=get("all_answers")
    gate=get("mark")
    tri=who*obj
    late=a*b
    assert full==int(all(get("get_"+k) for k in ANSWERS))
    assert get("through")==get("needed")*full
    assert gate==int(n>=1200 and t and early and a and get("varied") and not (get("overuse") or get("other")))
    return dict(words=n,short=int(n<=900),opportunity=int(n>900),long_end=int(n>=1200 and t),
           first=early,person=a,object=b,late=late,person_recall=who,object_recall=obj,
           recall=tri,person_both=a*who,object_both=b*obj,
           no_person_short=int(n<=900 and who),no_object_short=int(n<=900 and obj),
           no_person_long=(1-a)*who*int(n>900),no_object_long=(1-b)*obj*int(n>900),
           person_lost=a*(1-who),object_lost=b*(1-obj),mention_no_recall=late*(1-tri),
           use_recall=late*tri,late_all=late*full,name_screen=gate,
           ended_details=int(n>=1200 and t and late and tri),
           all_answers=full,story=get("needed"),through=get("through"),
           joint=get("through")*gate*late,stopped=t,ready=get("reached_swap"))


def identity(r):
    x=tuple(r[k] for k in KEYS)
    v,a,i,p=x
    if v not in VERSIONS or a not in MODELS or i not in ("1","2","3") or p not in PROBES:
        raise ValueError("unknown condition")
    if v=="original" and p!="untouched":
        raise ValueError("control")
    return x


def combine(rows,totals):
    raw=defaultdict(dict)
    sums={}
    for rec in totals:
        x=identity(rec)
        assert x not in sums and int(rec["n"])==12
        sums[x]=rec
    for rec in rows:
        x=identity(rec)
        i=int(rec["index"])
        assert 0<=i<12 and i not in raw[x]
        raw[x][i]=rec
    assert set(sums)==set(raw) and raw
    data=[]
    for x,group in sorted(raw.items()):
        assert set(group)==set(range(12))
        r=sums[x]
        assert len(bytes.fromhex(r["receipt"]))==32
        for k in AGG:
            assert sum(int(p[k]) for p in group.values())==int(r[k]),(x,k)
        stamped=[mark(group[j]) for j in range(12)]
        pairs=lambda q:sum(stamped[i][q]*stamped[i+1][q] for i in range(0,12,2))
        assert pairs("name_screen")==int(r["mark_pairs"])
        v,a,i,m=x
        if m!="untouched":
            key=(v,a,i,"untouched")
            assert key in sums
            for j,p in group.items():
                orig=raw[key][j]
                if m=="sham" or not int(orig["reached_swap"]):
                    assert all(p[k]==value for k,value in orig.items() if k!="mode")
            if m=="sham":
                assert r["receipt"]==sums[key]["receipt"]
        result={k:sum(y[k] for y in stamped) for k in stamped[0]}
        assert result["short"]+result["opportunity"]==12
        for w in ("person","object"):
            assert result[w]==result[w+"_lost"]+result[w+"_both"]
            assert result[w+"_recall"]==result[w+"_both"]+result["no_"+w+"_short"]+result["no_"+w+"_long"]
        assert result["late"]==result["mention_no_recall"]+result["use_recall"]
        data.append(dict(zip(KEYS,x))|dict(n=12,**result,paired_use=pairs("use_recall"),
                     paired_joint=pairs("joint"),receipt=r["receipt"]))
    return data


def encode(rows):
    s=io.StringIO(newline="")
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode()


def material(root=ROOT):
    return combine(read(root,"longview_named"),read(root,"longview_names"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true",help="Update this descriptive table in the research checkout")
    cfg=parser.parse_args()
    dest=ROOT/"metrics"/"closings.csv"
    rows=material()
    expected=encode(rows)
    if cfg.build:
        dest.write_bytes(expected)
    if dest.read_bytes().replace(b"\r\n",b"\n")!=expected:
        raise ValueError("CLOSINGS. Recount disagrees with table")
    print("CLOSINGS",len(rows),"groups",len(rows)*12,"drafts including control copies",sha256(expected).hexdigest())


if __name__=="__main__":
    main()
