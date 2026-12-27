"""FRONTPORCH. Exact spelling, anti-leakage, no-answer and first-failure tests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frontporch_cases import c,ORDER,QUIET,Lexicon,STYLES,WRITERS,check,history,pin,deck
from frontporch_counts import rows,total,mark


def probes(home):
    lex=Lexicon(home,1)
    def test(j,request,written,rejected=False):
        data=history(j,"fresh")
        y=ORDER[data["panel"]].index(request)
        sent=list(lex.ids(written))+[3]
        attempt=sent.copy()
        if rejected:attempt[0]=next(k for k,x in enumerate(lex.legal)if not x)
        example=dict(tape=dict(ids=[sent],bad=[int(rejected)]),routes=[[1]*len(sent)],attempt=[attempt],
                     lexical=[[-1]*15],choice=[1],force=[1.0],location=[0],rowquery=["none"],rowsubject=["none"])
        return mark(data,0,example,lex,128)(y)
    for j in range(48):
        data=history(j,"fresh")
        assert test(j,"pick",data["pick"])["ok"]
        assert test(j,"holder",data["roles"][0][1])["ok"]
        assert test(j,"place",data["roles"][1][2])["reversed"]
        assert test(j,"account","")["ok"]
        assert test(j,"stop","",True)["excess"]and not test(j,"stop","",True)["ok"]


def tally():
    runs=[]
    trials=[]
    for a in WRITERS:
        key=dict(seed=1,arm=a)
        chosen=[]
        for sample in deck():
            j,style=sample["index"],sample["wording"]
            for h,(text,name)in enumerate(zip(sample["lines"],ORDER[sample["panel"]],strict=True)):
                denied=name in QUIET
                wrong=int(a=="linked"and style=="fresh"and j%12<2 and name=="place")
                bad=int(a=="named"and style=="usual"and j==24 and name=="aside")
                chosen.append(dict(**key,panel=sample["panel"],style=style,j=j,name=name,t=h,ok=1-wrong-bad,
                             message=pin(text),piece=pin(text),blocked=bad,ended=1,quiet=int(denied),excess=bad,
                             empty=int(denied and not bad),right=1-wrong-bad,reversed=wrong,tool=1,where=1,
                             person=1,names=0,act=0,result=0))
        z,=[r for r in rows("writers","bookcloth"if a=="original"else"playhouse")
              if r["seed"]==1 and r["arm"]==("rc"if a=="original"else a)]
        runs.append(dict(**key,n=52631190,model=z["model"],parent=z["exam"],deck=pin(deck()),answers=pin(chosen),ticks=1))
        trials+=chosen
    got=total(runs,trials)
    assert [v["passed"]for v in got["gates"]]==[1,0,0]
    assert [v["loss"]for v in got["gates"]]==[0,1,8]
    assert sum(v["first"]=="aside"for v in got["visits"])==1
    assert sum(v["first"]=="place"for v in got["visits"])==8
    fresh=[v for v in got["summary"]if v["style"]=="fresh"and v["arm"]=="linked"]
    assert len(fresh)==4 and all((v["visits"],v["pairs"])==(10,5)for v in fresh)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
    tally()
    if len(sys.argv)>1:probes(Path(sys.argv[1]))
    print("FRONTPORCH validated groups, failures and losses",len(sys.argv)>1)
