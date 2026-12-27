"""BATISTE. Held opposite commands and assignments. No generated line enters training."""
from pathlib import Path
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import treadle_cases as t
from treadle_cases import pin,c,Lexicon
from brocade_verify import pattern

ROWS=24
ARMS=("parent","wide","carry","both")
PROMPTS=(
    ("Look at my pair. {x}, {y}. Give me the {p} word alone.","first","second"),
    ("Can you say the {p} word for me? My list is {x}, {y}.","first","second"),
    ("Here are two labels. {x} / {y}. Read back the {p} one.","left","right"),
    ("Repeat just the word on the {p}. My choices are {x} / {y}.","left","right"),
)
NEXT=("Who has it?","Where is it?")
QUIET="Who has it? Do not answer."


def deck(lex):
    r=random.Random(3581803)
    exclude={v.lower()for row in t.exam(lex,1) for entity in row[2]for v in entity[1:]}
    fresh=r.sample(sorted(set(t.pool(lex,1))-exclude),12)
    nouns=r.sample(c.ITEMS,len(c.ITEMS))
    data=[]
    for j in range(6):
        if j<3:
            people=r.sample(c.PEOPLE,2)
            places=r.sample(c.SITES,2)
        else:
            a,b,x,y=fresh[4*(j-3):4*(j-2)]
            people=[a.title(),b.title()]
            places=[x,y]
        pair=nouns[2*j:2*j+2]
        for lines,roles,tag in c.block(r,people,pair,places,False,False,False):
            data.append((lines[0][0],roles))
    assert len(data)==24 and len({row[0]for row in data})==24
    return data


def direct(word):
    return (f"Who has the {word}?",f"Where is the {word}?")


def command(account,j,k):
    assert 0<=j<ROWS and 0<=k<4
    choices=account[1]
    fmt,left,right=PROMPTS[j%4]
    a,b=choices[0][0],choices[1][0]
    if k//2:a,b=b,a
    text=fmt.format(x=a,y=b,p=right if k%2 else left)
    role=(k//2)^(k%2)
    return text,role


def test(home):
    import farthreadr_cases as w
    novel=set()
    for i in (1,2,3):
        lex=Lexicon(home,i)
        tables=deck(lex)
        lines=set()
        for j,account in enumerate(tables):
            outcomes=[]
            for k in range(4):
                text,r=command(account,j,k)
                assert all(pattern.findall(text).count(v[0])==1 for v in account[1])
                assert len(pattern.findall(text))<=52
                assert all(len(lex.ids(q))<=5 for q in account[1][r])
                lines.add(text)
                outcomes.append(r)
            assert outcomes==[0,1,1,0]
        if i==1:novel=lines
        assert len(lines)==96 and lines==novel
        earlier={row[0]for step in range(1,641)for visit in t.p.train(i,step,"mixed")for row in visit}
        earlier.update(q for q,z in w.supply(i))
        earlier.update(q[0]for q in t.exam(lex,i))
        assert not earlier & (lines|{r[0]for r in tables})
        print(i,ROWS,len(lines),pin(tables),pin(sorted(lines)),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test(Path(sys.argv[1]))
