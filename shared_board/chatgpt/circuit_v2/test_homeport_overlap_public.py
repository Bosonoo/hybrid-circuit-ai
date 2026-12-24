"""Cross-classify reference and drawn object independently from earlier counters."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table


def check():
    controls={(z["seed"],z["panel"],z["case"]):z for z in table("homeport","visits")if z["arm"]=="off"}
    turns={(z["seed"],z["panel"],z["case"],z["branch"]):z for z in table("homeport","turns")if z["arm"]=="off"}
    assert len(controls)==48
    total=Counter()
    for i in (1,2,3):
        pairs=Counter()
        for k,r in controls.items():
            if i!=k[0]:continue
            item=turns[k+("delayed",)]
            mine=item["valid"]*r["usable"]*item["match"]
            literal=item["valid"]*item["literal"]
            assert (mine,literal)==(r["own"],r["requested"])
            pairs[mine,literal]+=1
            total[r["first"]]+=1
        t=tuple(pairs[j]for j in ((1,1),(1,0),(0,1),(0,0)))
        assert t==((12,2,1,1),(6,9,0,1),(9,5,0,2))[i-1]
        print("HOMEPORT control",i,"both, page only, requested only, neither",t)
    assert total==Counter(job=30,event=12,submission=2,illustration=1,name=2,ok=1)
    print("HOMEPORT first failure",dict(total))


if __name__=="__main__":check()
