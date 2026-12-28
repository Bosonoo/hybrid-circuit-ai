"""BANDSTAND. Early simulator measurements are checks only. Retain the full reversed replay."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bandstand_mask import (digest,card,cases,pin,read,verified,depth,BITS,rows)
from bandstand_report import physical


def check(home,i):
    bag=digest(home,i)
    panel="pagedirect0"
    trial=cases(i,panel)[0]
    x=read(bag[0]/(panel+"_exam0.json"))
    source=x["proof"]
    assert source["task"]==pin(trial)and x["digest"]==pin(source)and source["identity"]==bag[1]
    probe=verified(depth,"longkeel")[i,"twelve","direct",0]
    original,=[r for r in rows("stories","longkeel")if r["seed"]==i and r["family"]=="study"
                and r["arm"]=="twelve"and r["panel"]=="direct"and r["j"]==0]
    score="".join(str(probe[k])for k in BITS)
    seen={original["signature"]:score}
    track={(panel,0):(original["signature"],probe["complete"],score)}
    # Prove new text cannot silently inherit the grade for a known account.
    ids={};values=[]
    if len(source["turns"])>=2:
        for t in [source["turns"][1]["send"],source["control"][1]["text"]]:
            c=card(panel,0,t)
            if t and pin(c)not in seen:
                k=pin((trial["turns"][1][1],c))
                if k not in ids:
                    ids[k]=len(ids)+1;values.append("00000")
    pack=seen,ids,track,values
    for k,x in enumerate(source["turns"]):
        y=source["control"][k]
        r,g=physical(pack,panel,0,trial,k,x,y)
        for field,value in (("up",0),("late",1),("wrong",1),("pending",1),("bad",1),
                            ("timeout",1),("missed",1),("recognised",2),("state","x"),("double",1)):
            trial_row,_=physical(pack,panel,0,trial,k,dict(x,**{field:value}),y)
            assert not trial_row["ok"]
        if k==0:
            noisy,_=physical(pack,panel,0,trial,k,dict(x,nonzero=1),y)
            assert noisy["excess"]and not noisy["ok"]
        if k==1:
            fake="Someone did something."
            ids[pin((trial["turns"][1][1],card(panel,0,fake)))]=len(ids)+1;values.append("00000")
            changed,attempt=physical(pack,panel,0,trial,k,dict(x,send=fake),y)
            assert not changed["ok"]and not changed["parity"]and not attempt["match"]
        print("BANDSTAND",i,k,r["parity"],r["reading"],r["state"],r["bad"],r["up"],g["match"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check(Path(sys.argv[1]),int(sys.argv[2]))
