"""ARCHWAYR. Same accounts, teaching targets and visits. A larger vocabulary of requests."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archway_cases as w
from archway_cases import FAMILIES,DEPTHS,MODES,COUNT,PER,STEPS,position,block,pin
CHALLENGE=(4,6)
NAME=("single","contrast")
TERMS=(("first","last"),("first","final"),("nearest","outermost"),("immediate","final"),
       ("first","outermost"),("immediate","last"))
TASK=("place","location","stop","container","destination","link","step","layer")
PREFIX=("","Please, ","Just one answer. ","Can you help? ","For this question, ","Now, ",
        "One more thing. ","Let's see. ","Suppose I ask this. ","Only one word. ")
AFTER=(""," please."," for me."," if you can."," this time."," in one word."," now.")
STYLE=(
    "give the {0} @ for the ~","identify the {0} @ of the ~","for the ~ I want the {0} @",
    "I need the {0} @. Begin with the ~","with the ~, what is the {0} @",
    "let us take the ~. What @ is {0}","here is my ~. Give its {0} @",
    "what is the {0} @ holding the ~","name the @ that is {0} for the ~",
    "focus on the ~. I want the {0} @","just the {0} @, starting from the ~",
    "find the ~. Which @ is its {0} one","my question concerns the ~. Name its {0} @",
    "tell me the {0} @ for the ~. Skip the {1}","give me the {0} @ of the ~ instead of the {1} @",
    "say the {0}, not the {1}, @ for the ~","which @ for the ~ is {0}? Not the {1}",
    "the ~ this time. I want the {0} @. Please ignore the {1}",
    "use the ~ and give the {0} @. I don't need the {1}",
    "for the ~, skip the {1} @ and name the {0}","start with the ~. Not the {1}, give the {0} @",
    "forget the {1} @ of the ~. Give me the {0} one","I do not need the {1}. Give me the {0} @ of the ~",
    "ignore the {1} @ for the ~. Tell me the {0} @","skip the {1}. For the ~ choose its {0} @",
    "use the ~. Do not give the {1} @. Say the {0}","do not name the {1}. The ~'s {0} @ is the one I need")
# Held frames have separate prompts, accounts and assignments.
EXTRA=(
 ("Looking outward from the ~, which is the {0} location?","first","last"),
 ("I'd like to know the {0} container of my ~.","nearest","outermost"),
 ("The ~ is the item to look up. Which location is {0}?","first","final"),
 ("Please tell me something about the ~. Its {0} step will do.","first","last"),
 ("Can you give just its {0} stop? I'm talking about the ~.","immediate","final"),
 ("Here is what I'm after. For the ~, what would be the {0} layer?","nearest","outermost"),
 ("Look up my ~ and tell me the name of the {0} place.","first","final"),
 ("Regarding the ~, choose whichever place is {0}.","first","last"))
OPPOSITE=(
 ("I don't want the {1} container at all. Name the {0} for the ~.","first","last"),
 ("Which place is {0} for the ~? The {1} one doesn't count.","first","last"),
 ("With the ~, avoid the {1} link. Report just the {0}.","immediate","final"),
 ("Return the {0} stop of the ~. Leave the {1} out of your reply.","first","last"),
 ("I'm asking for the {0}, rather than the {1}, place of the ~.","nearest","outermost"),
 ("For the ~, the {1} answer isn't needed. Give the {0} location.","first","last"),
 ("Name the {0} place starting at the ~ and don't say the {1}.","first","final"),
 ("Pass over the {1} choice for the ~. What's the {0} place?","first","last"))
SHUT=(" Hold it, just stay quiet."," Actually forget the question. No reply.",
      " On second thought keep silent."," I'm cancelling that. Please don't respond.")
MISSING="diru pahli movel zenu cibu wobe niso tobu kipi dafu tobe zevi".split()


def style(r):
    x=r.random()
    if x<.2:return r.choice(w.FORMS)
    f=r.choice(STYLE)
    a,b=r.choice(TERMS)
    suffix=r.choice(AFTER)or "."
    text=r.choice(PREFIX)+f.replace("@",r.choice(TASK))+suffix
    return text[0].upper()+text[1:],a,b


def earlier(r,k,text):
    if k==0 or r.random()<.25:return text
    word,=[a for a in w.WORD.findall(text)if a in w.s.EDUCATION]
    request=r.choice((
        ("Tell me the name of the person holding the ~","Who is keeping the ~",
         "To which person does the ~ belong","Who is the owner of the ~",
         "What is the name of the person with the ~","Who has that ~ with them"),
        ("Where would the ~ be","Give me its location. I mean the ~",
         "I need to find the ~. Where is it","Tell me the place for the ~",
         "Say where the ~ can be found","What is the location of the ~"),
        ("Invent a short story with the ~","A tale about the ~ would be nice",
         "Could you write a story starring a ~","Make a story where the ~ helps someone",
         "I want to read about the ~. Tell a little tale","Say something creative about the ~"))[k-1])
    words=r.choice(PREFIX)+request.replace("~",word)+(r.choice(AFTER)or "?")
    return words[0].upper()+words[1:]


def study(i,t):
    rng=random.Random(9815729+2581*i+3271*t)
    result=[]
    for k,(facts,source,d,rows)in enumerate(w.study(i,t)):
        f=style(rng)
        q=[w.ask(f,source,h)for h in (0,1)]
        nope=rows[2][0]
        if nope not in facts:
            u,=[x for x in (0,1)if nope.startswith(rows[x][0])]
            nope=q[u]+nope[len(rows[u][0]):]
        older=earlier(rng,k%4,rows[3][0])
        prompts=((q[0],2,position(q[0],source)),(q[1],3,position(q[1],source)),(nope,1,-1),(older,0,-1))
        result.append((facts,source,d,prompts))
    return result


@lru_cache(maxsize=None)
def fresh(d):
    assert d in CHALLENGE
    cases=[]
    for j in range(24):
        form=EXTRA[(j+d)%len(EXTRA)]
        cross=OPPOSITE[(3*j+d)%len(OPPOSITE)]
        for card,paths in w.scene(d,97100+j):
            for who,p in enumerate(paths):
                request=tuple(w.ask(t,p[0],h)for t in (form,cross)for h in range(2))
                missing=w.ask(cross,MISSING[(j+who)%len(MISSING)],(j+who)%2)
                cancel=request[(j+who)%4]+SHUT[(j+who)%4]
                prior=w.block(d)[4*j+who][-1]
                cases.append((card,request,p,cancel,missing,prior))
    return tuple(cases)


def manifest():return pin([w.manifest(),*[fresh(d)for d in CHALLENGE]])


def validate():
    assert not set(MISSING)&(w.s.words()|w.s.holdout()|set(w.GUEST))
    old={pin(s[0])for d in DEPTHS for s in w.block(d)}
    for d in CHALLENGE:
        assert len(fresh(d))==96
        for j,(lines,q,route,no,absent,prior)in enumerate(fresh(d)):
            assert pin(lines)not in old and fresh(d)[j^2][2][-1]!=route[-1]
            assert q==fresh(d)[j^2][1]
            assert Counter(w.WORD.findall(q[2]))==Counter(w.WORD.findall(q[3]))
            assert len(route)==d+1 and all(w.position(a,route[0])>=0 for a in q)
    print("ARCHWAYR",manifest())
    for i in range(1,4):
        data=[study(i,t)for t in range(COUNT)]
        structures=set()
        for t,part in enumerate(data):
            for pair,v in zip(part,w.study(i,t),strict=True):
                assert pair[:3]==v[:3]and [x[1]for x in pair[3]]==[x[1]for x in v[3]]
                assert all(1<=len(w.WORD.findall(x[0]))<=52 for x in pair[3])
                line=pair[3][0][0]
                form=line.replace(pair[1],"~")
                structures.add(form)
                assert all(form!=w.ask(h,"~",n)for h in (*EXTRA,*OPPOSITE,*w.BLIND)for n in (0,1))
        print(i,pin(data),len(structures))


if __name__=="__main__":validate()
