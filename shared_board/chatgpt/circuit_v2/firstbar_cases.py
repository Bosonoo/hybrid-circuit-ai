"""FIRSTBAR. Construct truly identical submitted prefixes on opposed topic pairs."""
import sys
from itertools import takewhile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from promptbook_cases import pin,deck,BRANCH,Lexicon,SCENES
from brocade_events import INTRO

PAIRS=((0,1),(0,2),(1,2),(3,4),(3,5),(4,5),(6,7))
KINDS=("own","sham","blank","swap")
ARMS=("fast","slow")


def pair(lex,j,h):
    _,roles,q,_=deck()[j]
    obj=roles[0][0]
    stems=SCENES[obj].lessons
    names=PAIRS[h]
    a,b=[q[k][1]for k in names]
    assert a!=b and min(a,b)>=0
    start=INTRO[j%8]+" * had the ~. "
    def pieces(text):
        w,g=lex.pieces(("",text,"examine",roles[0],()))
        assert w[-1]==3
        return tuple(w[:-1])
    replies=[pieces(start+stems[z][0])for z in (a,b)]
    length=sum(1 for t in takewhile(lambda t:t[0]==t[1],zip(*replies)))
    assert len(pieces(start.rstrip()))<=length<min(map(len,replies))
    prior=replies[0][:length]
    choices=[v[length]for v in replies]
    assert prior==replies[1][:length]and choices[0]!=choices[1]
    assert min(choices)>=8 and all(lex.legal[k]for k in choices)
    return dict(j=j,pair=h,group=("cue","fresh","change")[h//3],
                first=BRANCH[names[0]],second=BRANCH[names[1]],a=a,b=b,prefix=prior,choices=choices)


def cases(lex):
    return [pair(lex,j,h)for j in range(24)for h in range(7)]


def check(home):
    for i in range(1,4):
        lex=Lexicon(home,i)
        d=cases(lex)
        assert len(d)==168 and len({pin(z)for z in d})==168
        print("FIRSTBAR",i,pin(d),min(len(z["prefix"])for z in d),max(len(z["prefix"])for z in d))


if __name__=="__main__":check(Path(sys.argv[1]))
