"""SWATCHBOOK exploration. Compare which perturbations change a final colour."""
from pathlib import Path
import sys
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_swatchbook_public as test
from test_swatchbook_public import table


def count(pairs):
    z=Counter()
    for (a,x),(b,y) in pairs:
        z["n"]+=1
        if a>=2 or b>=2:
            z["incomplete"]+=1
        else:
            z["same" if a==b else "different"]+=1
            if a==x and b==y:z["both"]+=1
            elif a!=x and b!=y:z["neither"]+=1
            else:z["one"]+=1
        z["targets_same"]+=int(x==y)
    assert z["same"]+z["different"]+z["incomplete"]==z["n"]
    assert z["both"]+z["neither"]+z["one"]+z["incomplete"]==z["n"]
    return {k:z[k]for k in ("n","targets_same","both","one","neither","same","different","incomplete")}


def rows():
    deck=test.deck()
    group=defaultdict(dict)
    key=lambda v:(v["seed"],v["arm"],v["step"])
    for v in table("swatchbook","outcomes"):
        idx=v["case"]
        r=deck[idx]
        k=v["ask"]
        q=group[key(v),r["style"],v["delay"]]
        code=v["result"]
        gold=test.target(k,r["order"])
        assert (idx,k)not in q and code in range(4)
        # Normalize to one of the two actual colours before exchanging assignments.
        q[idx,k]=(code^r["flip"]if code<2 else code,gold^r["flip"])
    out=[]
    for src in table("swatchbook","sources"):
        g=key(src)
        for style in test.WORDS:
            ids=[j for j,x in enumerate(deck)if x["style"]==style]
            for delay in (0,1):
                q=group[g,style,delay]
                assert len(q)==5*96
                for k in ("named","position","pronoun","swap","order"):
                    if k=="swap":
                        pairs=[(q[j,u],q[j^2,u])for j in ids if not j&2 for u in ("owner","other")]
                    elif k=="order":
                        pairs=[(q[j,u],q[j^1,u])for j in ids if not j&1 for u in ("owner","other")]
                    else:
                        a,b={"named":("owner","other"),"position":("first","last"),
                             "pronoun":("mine","owner")}[k]
                        pairs=[(q[j,a],q[j,b])for j in ids]
                    rec=count(pairs)
                    matching=k in ("pronoun","order")
                    assert rec["n"]==96 and rec["targets_same"]==96*matching
                    assert rec["both"]+rec["neither"]==rec["same" if matching else "different"]
                    out.append(dict(**test.tag(*g),style=style,delay=delay,change=k,**rec))
    assert len(group)*len(test.QUESTIONS)==len(out)
    tags={(key(v),v["style"],v["delay"]):v for v in table("swatchbook","counts")}
    for q in out:
        item=tags[key(q),q["style"],q["delay"]]
        if q["change"]=="named":assert q["both"]==item["names_both"]
        if q["change"]=="position":assert q["both"]==item["positions"]
    return out


def emit():
    from report import output
    r=rows()
    if r:output("swatchbook_cross_001.csv",r)
    print("Colour recount",len(r))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    z=rows()
    assert z and z==list(table("swatchbook","cross"))
    print("SWATCHBOOK cross",len(z))
