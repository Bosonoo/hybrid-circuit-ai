"""R3PORT. Twin histories differ by one newly invented word in one correction."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from way_world import Pairs,N,PAIRS,package,fingerprint,encode,standard
from folio_words import ORDINARY,FRESH,text,held
from glyph_words import WHERE_NEW,PAINT_NEW
from canvas_cases import UNKNOWN

STYLES=("gate","trade","fresh")
KINDS=("initial","uncertain","mine","other","sibling","earlier","change","denial","hold",
       "keep","same","recall","forbid","forbid2","renamed","remember","request","draw")


def message(style,j):
    which=j%PAIRS
    fresh=style=="fresh"
    statements,denials,queries=FRESH if fresh else ORDINARY
    key=((which//2)%8,(which//4%4)*2+which%2)
    other=(key[0]^1,key[1])
    sibling=(key[0],key[1]^1)
    assert all(held(x) for x in (key,other,sibling))
    ask=(lambda u:queries[(which+u)%len(queries)] if fresh else "What is {p} {r}?")
    tell=(lambda u:statements[(which+u)%len(statements)] if fresh else "{p} {r} uses {v}.")
    return key,other,sibling,ask,tell,denials


def events(style,j,row):
    key,other,sibling,ask,tell,no=message(style,j)
    a,b,c=[row[i].answer for i in range(3)]
    d=row[13].answer
    goal=(a,b)[j//PAIRS]
    after=(d,b)[j//PAIRS]
    k=j%PAIRS
    point=WHERE_NEW[k%len(WHERE_NEW)] if style=="fresh" else "Point to {}."
    draw=PAINT_NEW[k%len(PAINT_NEW)] if style=="fresh" else "Draw {}."
    point=point.replace("{}","{p} {r}")
    draw=draw.replace("{}","{p} {r}")
    correction=tell(3) if style=="fresh" else "Change {p} {r} to {v}."
    raw=[
        (text(ask(0),key,""),UNKNOWN),
        (text(no[k%len(no)],key,c),None),
        (text(tell(0),key,c),c),
        (text(tell(1),other,b),b),
        (text(tell(2),sibling,a),a),
        (text(ask(1),key,""),c),
        (text(correction,key,goal),goal),
        (text(no[(k+1)%len(no)],key,c),None),
        (text(no[(k+2)%len(no)],sibling,c),None),
        (text(ask(2),other,""),b),
        (text(ask(3),sibling,""),a),
        (text(ask(4),key,""),goal),
        (text("Do not draw {p} {r}.",key,""),None),
        (text("Do not point to {p} {r}.",key,""),None),
        (row[13].text,d),
        (text(ask(5),key,""),after),
        (text(point,key,""),after),
        (text(draw,key,""),after)]
    return [m for m,q in raw],[None if q is None else q if q==UNKNOWN else q.capitalize()+"." for m,q in raw]


def laws(style):
    return ("live","exchange","cut") if style=="gate" else ("live",)


class Visit(Pairs):
    def __init__(self,salt):
        super().__init__(salt)
        # Give both histories all the same pointing lessons and the
        # same later change to the name of photo zero.
        lessons=self.rows[:PAIRS]*2
        film=package([[row[i] for i in (0,1,2,13)] for row in lessons],self.pictures).rgb
        assert torch.equal(film[:PAIRS],film[PAIRS:])
        self.begin=film[:,:3]
        self.rename=film[:,3]
        self.study=[[r[i].text for r in lessons] for i in range(3)]
        self.names=[[r[i].answer.capitalize()+"." for r in lessons] for i in range(3)]
        self.prompt,self.expected={},{}
        stimuli=[]
        for k in STYLES:
            lines,gold=zip(*(events(k,i,row) for i,row in enumerate(lessons)))
            self.prompt[k]=[list(v) for v in zip(*lines,strict=True)]
            self.expected[k]=[list(v) for v in zip(*gold,strict=True)]
            for j,m in enumerate(self.prompt[k]):
                assert all(standard(line)==line for line in m)
                assert all((u!=v)==(KINDS[j]=="change") for u,v in zip(m[:PAIRS],m[PAIRS:]))
                stimuli.append(encode(m))
            assert all(x!=y for x,y in zip(self.expected[k][-1][:PAIRS],self.expected[k][-1][PAIRS:]))
        self.stamp=fingerprint(film,self.pictures,self.layout,self.rgb,self.shift,*stimuli,
                               *(encode(m) for m in self.study))


if __name__=="__main__":
    from port_cell import SALTS
    torch.set_num_threads(1)
    for s in SALTS:
        print(s,Visit(s).stamp)
