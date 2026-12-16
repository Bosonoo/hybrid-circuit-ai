"""R3DCR. Evaluate the predeclared range boundary, one seed and deck per row."""
from pathlib import Path
import csv
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from relay_report import read,write,SALTS,OUT,TAGS,CODE,SOURCE,WIRE


def grade():
    root=OUT/CODE
    with (root/"range.csv").open(encoding="utf8") as f:
        data=list(csv.DictReader(f))
    rows=[]
    for tag in TAGS:
        for salt in SALTS:
            raw=[v for v in data if v["model"]+v["seed"]==tag and int(v["salt"])==salt]
            assert sorted(int(v["length"]) for v in raw)==list(range(50,145,2))
            wait=read(root/(tag+"_test.json"))["threshold"]
            for v in raw:
                expected=SOURCE*WIRE**(int(v["length"])-1)
                assert int(v["n"])==2 and bool(int(v["predicted"]))==(expected>wait)
            near=[v for v in raw if int(v["predicted"])]
            far=[v for v in raw if not int(v["predicted"])]
            def total(group,key):
                return sum(int(v[key]) for v in group)
            n,m=total(near,"n"),total(far,"n")
            good=total(near,"exact")
            quiet=total(far,"still")
            match=n-total(near,"still")+quiet
            correct=100.*match/(n+m)
            passed=bool(n and m and correct>=95 and good>=.9*n and quiet>=.9*m)
            rows.append(dict(model=tag[:2],seed=tag[2],salt=salt,inside=n,outside=m,
                     last=max([int(v["length"]) for v in near],default=-1),
                     shortest=good,wait=quiet,correct=correct,crash=total(raw,"crash"),
                     required=int(tag[1]=="S"),passed=int(passed)))
            print(tag,salt,good,n,quiet,m,correct,flush=True)
    write(root/"limits.csv",rows)


if __name__=="__main__":
    grade()
