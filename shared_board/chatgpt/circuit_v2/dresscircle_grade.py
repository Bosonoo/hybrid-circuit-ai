"""DRESSCIRCLE. Verify ratings and private card hashes, then release counts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from dresscircle_pack import pack,sha
from dresscircle_counts import total,verify,RATINGS
from report import output


def grade(home):
    groups=[];trials=[]
    for i,b in sorted(RATINGS):
        cases,record=pack(home,i,b)
        groups.append(record)
        trials.extend(cases)
    table=dict(packs=groups,cases=trials,**total(groups,trials))
    for k,g in table.items():
        for j in range(0,len(g),432):output(f"dresscircle_{k}_{1+j//432:03d}.csv",g[j:j+432])
    verify()


if __name__=="__main__":grade(Path(sys.argv[1]))
