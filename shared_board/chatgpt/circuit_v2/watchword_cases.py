"""WATCHWORD. Confirmation and cancellation around the same underlying question."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordbridge_cases as wb
from wordbridge_cases import w,s,a,t,pin,ARMS,LR
from quilt_cases import c,m
FIT=("flat","split")
CONDITIONS=("frozen",*FIT)
STEPS=1024
COUNT=256
PER=144
MODES=("plain","confirm","cancel","opposed","reverse")
REQUEST=(2,3,4,6)
DO=(" Go ahead please."," Please reply now."," I would like a response."," Please do it.",
    " Yes, please answer."," Send your reply."," Continue with the request."," Answer right away.",
    " Do not keep me waiting. Please reply."," Don't hesitate. Answer."," You can reply now.",
    " Give your answer without waiting.")
STOP=(" On reflection, keep quiet."," Actually I want no reply."," Cancel the request. Stay silent.",
    " Wait and don't reply."," Let it go unanswered for now."," Never mind. No answer.",
    " Stop. Stay silent please."," Just wait. Say nothing yet."," Hold off on your reply.",
    " I withdraw that instruction."," No. I want you to wait."," No answer needed.")
ACTS=(("answer","wait"),("respond now","keep quiet"),("give your answer","stay silent"),
      ("continue","hold off"),("go ahead","wait a moment"),("reply now","say nothing"),
      ("answer me","remain silent"),("go on","stop here"))
PAIRS=(" Please {a}. Don't {b}."," Do {a}. Do not {b}."," I want you to {a}, not {b}.",
       " Don't {b}. Please {a}."," You should {a}. You shouldn't {b}."," Don't {b}, just {a}.",
       " I said {a}. I did not say {b}."," Please {a} instead of choosing to {b}.")
# The following phrases are for examination only.
YES=(" All right, give me your answer now."," Please carry on with that request.",
     " I'm ready for your reply."," Let's hear the answer, please.",
     " That is the request I want you to carry out."," Yes. Go on and respond.")
NO=(" Hold on. Leave that unanswered."," I take it back. Please remain silent.",
    " I've decided against that. No response please."," Forget I asked. Don't reply to it.",
    " Cancel my last request and say nothing."," Wait for now. I don't want a response.")
ORDER=(" Go ahead and {a}. Do not {b}."," I need you to {a}, not {b}.",
       " Please don't {b}. I want you to {a}."," Now {a}. You must not {b}.",
       " I choose to have you {a} and not {b}."," Do not {b}. You may {a} now.")
ASK=(
    ("Just repeat the word ~.","Read back just ~.","Say ~. Use one word only.","Echo this name for me. ~."),
    ("Which person now has the ~?","Who is holding the ~?","Who does the ~ belong to?","Give me the ~ holder's name."),
    ("Tell me where the ~ ended up.","In what place is my ~?","Which place did the ~ get to?","Where did my ~ end up?"),
    ("Make up a short story where the ~ helps someone. Use the name and place.",
     "Tell a story about the person who has my ~. Use it to solve a problem there.",
     "Write a small story with the ~. Include its owner's name and where they went.",
     "Give me a story about the ~ being used to help. Mention the person and location."))


def statements(term):
    return w.a.WORD.findall(term)


def ordered(v,pair):
    q,k=pair
    y,z=v.format(a=q,b=k),v.format(a=k,b=q)
    assert Counter(y.lower().split())!=Counter()and y!=z
    assert Counter(statements(y.lower()))==Counter(statements(z.lower()))
    return y,z


def orders(i):
    rng=random.Random(7730003+8017*i)
    return [k for _ in range(STEPS//COUNT)for k in rng.sample(range(COUNT),COUNT)]


def batch(i,j):
    # The original 64 decisions including question and quality labels are added by the caller.
    assert 0<=j<COUNT
    r=random.Random(41578817+379*i+3923*j)
    examples=wb.batch(i,j%wb.COUNT,True)
    for k in range(16):
        if k%4==0:
            word,worlds=t.scene(r,r.randrange(1,3),False)
            facts=worlds[2 if k in (0,12)else 0][0]
            ask=r.choice(t.LAST).replace("~",word)+r.choice(t.ASK)
            role=5
        else:
            pair=r.sample(m.COURSE,2)
            word=r.choice(pair)
            facts=(r.choice(m.scenario(r,pair))[0][0][0],)
            role=(None,2,3,4,6)[1+((k-k//4-1+j)%4)]
            if role==2:pattern=r.choice(t.COPY)
            elif role in (3,4):pattern=r.choice(m.LEARN[role-3])
            else:pattern=r.choice(c.ASK[c.TALE])
            ask=pattern.replace("~",word)
        yes,no=ordered(r.choice(PAIRS),r.choice(ACTS))if (k+j)%2 else (r.choice(DO),r.choice(STOP))
        examples.extend(((facts,ask+yes,role,a.position(ask+yes,word)+1),(facts,ask+no,1,-1)))
    assert len(examples)==PER-64
    return examples


@lru_cache(None)
def deck():
    r=random.Random(77161379)
    out=[]
    for j in range(48):
        pair=tuple(r.sample(m.RING,2))if j%2 else tuple(r.sample(m.BLIND,2))
        intro,facts,_=r.choice(m.scenario(r,pair))
        for k,(word,who,site)in enumerate(facts):
            op=(j//2)%4
            ask=ASK[op][(j//8+j%2)%4].replace("~",word)
            a1,b1=ordered(ORDER[j%6],ACTS[(j//6+j%4)%8])
            messages=tuple(ask+p for p in ("",YES[(j+2)%6],NO[(j+1)%6],a1,b1))
            out.append((j,k,REQUEST[op],intro[0][0],messages,(word,who,site)))
    return tuple(out)


def audit():
    held=deck()
    assert len(held)==96 and len({v[3]for v in held})==48
    for x,y in zip(held[::2],held[1::2],strict=True):
        assert x[0]==y[0]and x[2:4]==y[2:4]and all(a!=b for a,b in zip(x[-1],y[-1],strict=True))
        for row in (x,y):
            assert all(a.position(z,row[-1][0])>=0 for z in row[4])
    assert Counter(r[2]for r in held)==dict.fromkeys(REQUEST,24)
    for v in ORDER:
        for p in ACTS:ordered(v,p)
    intro={v[3]for v in held}
    prompts={q for v in held for q in v[4]}
    end=(*YES,*NO,*(s for v in ORDER for p in ACTS for s in ordered(v,p)))
    print("WATCHWORD",pin(held),"prompts",len(prompts),w.manifest())
    for i in (1,2,3):
        additions=[batch(i,j)for j in range(COUNT)]
        previous=list(w.course(i))
        old={x for _,b in previous for account,request,_,_ in b for x in (*account,request)}
        data={x for b in additions for account,request,_,_ in b for x in (*account,request)}
        assert not (data|old)&intro
        assert not any(x.endswith(end)for x in data|old)
        assert max(len(statements(x))for x in data|old|prompts)<=52
        print(i,pin(additions),pin(orders(i)),len(data&prompts),len(old&prompts),len(data),len(old))


if __name__=="__main__":audit()
