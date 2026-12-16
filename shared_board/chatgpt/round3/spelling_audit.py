"""R3Z descriptive audit of already scored answers. No new trials."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from spelling_test import OUT,SEEDS,GAPS,stories,CODE
from topic_report import read,write,check


def audit(code=CODE,salts=SEEDS,worlds=stories,names=("CZ","GZ")):
    rows=[]
    for seed in range(1,4):
        tests=read(OUT/code,f"test_{seed}.json")
        for arm in names:
            for salt in salts:
                for condition in GAPS:
                    data=worlds(salt,condition)
                    raw=tests[arm]["pairs"][f"{salt}_{condition}"]["main"]
                    ok=check(raw,data)
                    for j,(_,_,item,_) in enumerate(data[0]):
                        if j in (2,8):
                            continue
                        a=dict(model=arm,seed=seed,salt=salt,style=condition,turn=item,asked=len(data),
                               correct=0,capped=0,unknown=0,wrong_value=0,other=0,
                               other_slot=0,second_attempt_pass=0)
                        for i,example in enumerate(data):
                            message,reply,_,_=example[j]
                            got=raw["sentences"][i][j]
                            if ok[i,j]:
                                a["correct"]+=1
                                continue
                            if raw["limits"][i][j]:
                                a["capped"]+=1
                            elif got=="I don't know.":
                                a["unknown"]+=1
                            elif got.startswith(reply.rsplit(" ",1)[0]+" "):
                                a["wrong_value"]+=1
                            else:
                                a["other"]+=1
                            home={3:0,4:0,6:1,7:5}.get(j)
                            if home is not None:
                                a["other_slot"]+=int(raw["choices"][i][j]!=raw["choices"][i][home])
                            if j==3:
                                a["second_attempt_pass"]+=int(ok[i,4])
                        assert sum(a[k] for k in ("correct","capped","unknown","wrong_value","other"))==len(data)
                        rows.append(a)
    write(OUT/code/"where.csv",rows)


if __name__=="__main__":
    audit()
