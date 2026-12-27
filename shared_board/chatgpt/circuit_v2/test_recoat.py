"""Check RECOAT wording and role parity, subject interventions, both retained controls, spelling errors."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recoat_report as report
import recoat_counts as score
import recoat_cases as cases
from recoat_run import pin,ARMS,PIN,read,prior,preceding,first,later
from recoat_cases import history,STYLES,ORDER


def test():
    assert pin(cases.deck())==PIN and ARMS==score.WRITERS
    perfect=[]
    for s in STYLES:
        for j in range(48):
            x=history(j,s)
            for t,key in enumerate(ORDER[x["panel"]]):
                perfect.append(dict(style=s,j=j,t=t,name=key,message=pin(x["lines"][t]),excess=0,blocked=0,ok=1,
                                    right=1,empty=int(key in cases.QUIET),fresh=j//2%2))
    assert all(sum(y)==(0 if k in ("blocked","excess")else len(y))for k,y in score.marks(perfect).items())
    bad=next(q for q in perfect if q["name"]=="holder"and q["fresh"])
    bad["blocked"]=1
    bad["ok"]=0
    v=score.marks(perfect)
    assert sum(v["new"])==sum(v["visit"])==95 and sum(v["pairs"])==47 and sum(v["known"])==96
    print("RECOAT checked all account hashes, protected terms, single mistake costs a pair")


def controls(home):
    for i in (1,2,3):
        for a in ("w111","w000"):
            orig=a=="w000"
            d=first.path(home,i,"rc")if orig else later.path(home,i,"linked")
            p=read(d/"exam.json")["proof"]
            v={k:{"both":dict(x["both"],parity=[x["both"]["origin"]])}for k,x in p["records"].items()}
            stamp=prior.prior.reference(i,"original"if orig else "linked")["model"]
            preceding(home,i,a,stamp,v,p.get("goals"))
        print(i,"reference receipts valid")


if __name__=="__main__":
    test()
    if len(sys.argv)>1:controls(Path(sys.argv[1]))
