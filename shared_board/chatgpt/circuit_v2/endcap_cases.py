"""ENDCAP. The old assignments and disjoint new assignments for the same conversation."""
from pathlib import Path
import itertools,random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reed_cases as old
from reed_cases import c,PANELS,CHOICE,WHO,CHANGE,ASIDE,SITE,END,TALE
from brocade_cases import pin

NAMES=tuple("heria herio canoe gature tomia tomare cature timio canare lature momara canore momavi canoo momake canalu hemare janora senalu simare gadee tomivi gatue walebo pepora galea semire kapoo nideo wadeke jakire nimire modera tikia tipoa nirobo cadeta gokara memaa janadi nikavi gotuen kabibo tibilu catubo latuen gokire godebo venalu verie venoe lanake sidea tonora serire vesare peroo ganalu hesavi verore peroe ganake ralere sedere vekalu vedera vedeen hedeen hemao velee casake wamara tinaen gopoo kamia radeke jamavi vedeke gamio tonaen mekibo gabibo warolu ruridi senodi mebilu kanata gorira wanoho tibien goleke kabivi gakien ranadi tipodi kamita".split())
SETS=("earlier","fresh")
ARMS=("normal","reverse","half","forward")
ROLE=("pick","holder","place")
QUIET=("stop","account","aside")


def validate(lex):
    import guestword_cases as z
    choices=[''.join(v)for v in itertools.product("ni ra ka se ja ru si ve wa la me pe he go ga mo ti ru ca to".split(),
                "ri tu ka na mi ki ro no bi ma po de sa le".split(),"o ja a di ra bo lu e ho ke re ta vi en".split())]
    choices=sorted(set(choices)-set(old.NAMES)-set(z.TEST)-set(z.prior.TEST)-set(z.former.TEST)-z.prior.words())
    random.Random(2012177).shuffle(choices)
    first,second=[],[]
    for k in (2,3,4):
        first.extend([v for v in choices if len(lex.ids(v.title()))==k and len(lex.ids(v))<=4 and v not in second][:16])
        second.extend([v for v in choices if len(lex.ids(v))==k and v not in first][:16])
    assert tuple(first+second)==NAMES


def new(pair):
    assert 0<=pair<24
    r=random.Random(9081781+541*pair)
    pos=(pair%3)*16+2*(pair//3)
    remainder=((pair//3+2*pair)%3)*16+2*(pair//3)
    people=tuple(n.title()for n in NAMES[pos:pos+2])
    sites=NAMES[48+remainder:50+remainder]
    tools=random.Random(3016063+pair//6).sample(c.ITEMS,len(c.ITEMS))[2*(pair%6):][:2]
    prompt,facts,_=r.choice(list(c.block(r,people,tools,sites,False,False,False)))
    return prompt[0][0],facts


def history(j):
    assert 0<=j<48
    panel=PANELS[j//12]
    pair,choice=divmod(j,2)
    variant=(pair+pair//6)%2
    pre,facts=new(pair)
    x,y=[z[0]for z in facts]
    label,l,r=CHOICE[(pair+pair//6+1)%4]
    ask=label.format(a=x,b=y,p=(l,r)[choice])
    item=facts[choice][0]
    other=facts[choice^1][0]
    order=choice^int(panel=="switch")
    labels=[("account",pre),("pick",ask)]
    if panel=="aside":labels.append(("aside",ASIDE[variant].replace("~",other)))
    who=CHANGE[variant].replace("~",other)if panel=="switch"else WHO[variant]
    labels.extend((("holder",who),("place",SITE[(pair//2)%2])))
    if panel=="story":labels.append(("story",TALE[variant]))
    labels.append(("stop",END[variant]))
    turns=[]
    for k,(name,prompt)in enumerate(labels):
        assert 0<len(prompt)<=256 and prompt.isascii()and len(prompt.split())<=52
        setting=dict(scene=27231011+113*pair+17*k,face=(pair+k)%2,delay=16*((pair+k)%2),
                 scatter=True,phrase="",cancel=False,drop=False)
        turns.append((name,prompt,setting))
    return dict(index=j,kind="ordinary",panel=panel,row=pair,item=item,roles=[facts[order],facts[order^1]],turns=turns)


def histories(i,d):
    assert d in SETS and i in (1,2,3)
    return old.plans(i)[:16]if d=="earlier"else [history(j)for j in range(48)]


def expected(t,name):
    return dict(pick=t["item"],holder=t["roles"][0][1],place=t["roles"][0][2])[name]


def audit():
    a,b=[histories(1,d)for d in SETS]
    assert len(set(NAMES))==96 and not set(old.NAMES)&set(NAMES)
    assert not {t["turns"][0][1]for t in a}&{t["turns"][0][1]for t in b}
    assert len({t["turns"][0][1]for t in b})==24
    assert {v.lower()for t in b for v in t["roles"][0][1:]}==set(NAMES)
    for group in (a,b):
        for u,v in zip(group[::2],group[1::2],strict=True):
            assert u["roles"]==v["roles"][::-1]and u["turns"][0]==v["turns"][0]
            assert u["item"]!=v["item"]
    print("ENDCAP",pin([a,b]),len(a),len(b),len(NAMES))


if __name__=="__main__":audit()
