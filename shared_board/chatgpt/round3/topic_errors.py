"""Post-hoc R3YR failure localisation. No change to any experiment score."""
from collections import Counter
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from topic_revision_test import CODE,TWIN,groups,worlds
from topic_report import OUT,read,write,check


def examine():
    root=OUT/CODE
    single=groups()
    output=[]
    for seed in range(1,4):
        d=read(root,f"test_{seed}.json")
        for key in ("CY","GY"):
            for site in ("pressure","lower",*(f"{s}_{k}" for s in TWIN for k in ("title","lower"))):
                paired="_" in site
                if paired:
                    salt,style=site.split("_")
                    w=worlds(int(salt),style)
                    trial=d[key]["paired"][site]["base"]
                    indices=(6,8)
                else:
                    w=single[site]
                    trial=d[key]["blind"][site]
                    indices=(0,1,2,3,5)
                hit=check(trial,w)
                for j in indices:
                    for i,story in enumerate(w):
                        if hit[i,j]:
                            continue
                        output.append(dict(model=key,seed=seed,site=site,story=i,turn=j,
                            raw=story[j][0],heard=trial["inputs"][i][j],
                            expected=story[j][1],said=trial["sentences"][i][j],
                            capped=int(trial["limits"][i][j])))
    write(root/"errors.csv",output)
    for row in ("CY","GY"):
        print(row,Counter(v["raw"] for v in output if v["model"]==row and "_" in v["site"]))
        print(row,Counter((v["seed"],v["turn"]) for v in output if
                          v["model"]==row and v["site"]=="pressure"))


if __name__=="__main__":
    examine()
