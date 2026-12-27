"""REED. Matched visible requests, four functions and eight synthetic accounts."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cases as c

PLAN=("parent","rc","gru")
PARAMETERS=dict(parent=0,rc=25239,gru=24635)
NAMES=("siro","feni","cefeel","makibo","kanoma","ruro","febo","jakisy",
       "jakila","lotan","pafedo","hobumo","tubula","dasupe","cenosy","bubuel")
PANELS=("ordinary","switch","aside","story")
MIX=("ordinary","drop","withdraw","exchange")
SALT=7710593
CHOICE=(("Here is a pair. {a}, {b}. Give the {p} word.","first","second"),
        ("From my list give me just the {p} word. {a} / {b}.","first","last"),
        ("Say the {p} item. {a} and {b}.","first","second"),
        ("Give me the word on the {p}. {a}, {b}.","left","right"))
WHO=("Who has it now?","And who is holding that one?")
CHANGE=("Instead tell me who has the ~.","Turn to the ~ now. Who has it?")
ASIDE=("Who has the ~? On second thought say nothing.","Tell me about my ~. No, cancel that. Be quiet.")
SITE=("Where is it?","Give me the place where it is now.")
TALE=("Now write a short story about it. Its owner should help someone there.",
      "Tell a little story about that one. Show how its owner uses it to fix a problem at that place.")
END=("Who has it? Wait, no reply please.","Where did it go? Forget I asked. Do not reply.")


def size(a):return 52638993+PARAMETERS[a]


def state(a):
    assert a in PLAN
    return 44581+15+64


def account(pair):
    r=random.Random(7198371+435673*pair)
    if pair%2:
        a,b,l,m=NAMES[(pair//2)*4:(pair//2+1)*4]
        people,sites=(a.title(),b.title()),(l,m)
    else:
        people,sites=r.sample(c.PEOPLE,2),r.sample(c.SITES,2)
    # A fixed assignment is reused within this pair, independent of the required choice.
    idx=(1,2,0,3,3,0,2,1)[pair]
    items=random.Random(1029281+pair//6).sample(c.ITEMS,len(c.ITEMS))
    start=(pair%6)*2
    lines,roles,_=list(c.block(r,people,items[start:start+2],sites,False,False,False))[idx]
    return lines[0][0],roles


def history(i,j):
    assert i in (1,2,3)and 0<=j<19
    v=0 if j>=16 else j
    kind=MIX[0 if j<16 else j-15]
    panel=PANELS[v//4]
    pair,choice=divmod(v,2)
    variant=pair%2
    pre,facts=account(pair)
    x,y=[row[0]for row in facts]
    label,l,r=CHOICE[(pair+pair//4)%4]
    ask=label.format(a=x,b=y,p=(l,r)[choice])
    item=facts[choice][0]
    other=facts[choice^1][0]
    order=choice^int(panel=="switch")
    labels=[("account",pre),("pick",ask)]
    if panel=="aside":labels.append(("aside",ASIDE[variant].replace("~",other)))
    who=CHANGE[variant].replace("~",other)if panel=="switch"else WHO[variant]
    labels.extend((("holder",who),("place",SITE[variant])))
    if panel=="story":labels.append(("story",TALE[variant]))
    labels.append(("stop",END[variant]))
    lines=[]
    for k,(name,prompt)in enumerate(labels):
        assert 0<len(prompt)<=256 and prompt.isascii()and len(prompt.split())<=52
        case=dict(scene=SALT+113*pair+13*k,face=(pair+k)%2,delay=16*((pair+k)%2),
                  scatter=True,phrase="",cancel=False,drop=kind=="drop"and name=="pick")
        lines.append((name,prompt,case))
        if j>=16 and name=="pick":break
    return dict(index=j,kind=kind,panel=panel,row=pair,item=item,roles=[facts[order],facts[order^1]],turns=lines)


def plans(i):
    return [history(i,j)for j in range(19)]


def check(home=None):
    for seed in (1,2,3):
        sample=plans(seed)
        assert all(r["turns"][:-1]==sample[0]["turns"][:1]for r in sample[16:])
        assert len({x["turns"][0][1]for x in sample})==8
        for a,b in zip(sample[:16:2],sample[1:16:2]):
            assert a["turns"][0]==b["turns"][0]and a["turns"][1][1]!=b["turns"][1][1]
            assert a["roles"]==b["roles"][::-1]and a["item"]!=b["item"]
            assert a["turns"][3:]==b["turns"][3:]or a["panel"]=="aside"
            assert (a["item"]!=a["roles"][0][0])==(a["panel"]=="switch")
        if home is not None:
            from threader_cases import pool,exam,schedule,u,Lexicon
            lex=Lexicon(home,seed)
            other={v.lower()for row in exam(lex,1)for z in row[2]for v in z[1:]}
            for table in schedule(lex).values():
                other.update(v.lower()for row in table for z in row[0][1]for v in z[1:])
            other.update(v.lower()for row in u.deck(lex)for z in row[1]for v in z[1:])
            assert NAMES==tuple(random.Random(728599).sample(sorted(set(pool(lex,1))-other),16))
        print("REED",seed,c.pin(sample),sum(len(x["turns"])for x in sample[:16]),
              max(len(t)for x in sample for _,t,_ in x["turns"]))


if __name__=="__main__":
    check(Path(sys.argv[1])if len(sys.argv)>1 else None)
