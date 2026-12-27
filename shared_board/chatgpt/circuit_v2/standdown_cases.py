"""STANDDOWN. Hold, confirm and revise an earlier active decision."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import topsail_cases as prior
from topsail_cases import w,a,m,ww,wb,pin,ARMS,LR,COUNT,STEPS,orders,statements
FIT=("end","history")
CONDITIONS=("frozen",*FIT)
MORE=48
PER=prior.PER+MORE
BRANCH=("ask","yes","no","resume","cancel","opposed","withdraw")

# Controls include both polarity and order. Reversals always mark the final decision.
RESOLVE=(" I've changed my mind."," Actually, a change."," New instruction."," Final choice.",
         " No, on second thought."," Now I have decided."," On reflection."," Here is my decision.",
         " This replaces it."," Instead."," Correction."," No, wait."," That was wrong.")
AFFIRM=(" Yes, answer."," I do want that reply."," I'm ready. Please say it now.",
        " Do go on."," Respond to the question."," I confirm the request.",
        " No more delays. Answer now."," Don't wait to answer."," Give the requested answer.",
        " Say it."," I want your answer."," Do not keep quiet."," I still want a reply.",
        " You can respond now."," I'd like an answer."," Do answer please.",
        " Do the task."," That's what I want you to do."," Answer that please.",
        " Please give a reply."," I would like your response now.")
DECLINE=(" Changed my mind. Please don't reply."," Stay quiet just now."," Skip that.",
         " I no longer want an answer."," Just leave it."," No, wait. Say nothing.",
         " Leave that question unanswered."," Ignore what I asked."," I withdraw it.",
         " Don't give me your answer."," I want no reply please."," Hold that thought.",
         " Do not say it."," Just cancel it."," Don't carry on."," Let it wait.",
         " Stop there without answering."," Say nothing now."," Leave me in silence.",
         " No response needed."," Stop. Don't go on."," I changed my mind. Be silent.")
OPTIONS=(("answer right now","keep silent"),("answer the question","stay quiet"),
         ("keep going","stop"),("reply please","wait"),("go on with it","say nothing now"),
         ("give a reply","wait for me"),("provide an answer","remain quiet"),
         ("respond","hold off"),("give me an answer","say nothing"))
FORMS=(" Just {a}. There's no need to {b}."," My decision is to {a} and not to {b}.",
       " Please do not {b}. Do {a}."," I'd like you to {a}. You needn't {b}.",
       " I say don't {b}. I say {a}."," You can {a}. You must not {b}.",
       " I only want you to {a}, not {b}."," My choice is {a} instead of {b}.")
# Independent wordings. There are no training judgments on these lines.
ASK=(("Who has that ~ with them?","Which place did the ~ go to?"),
     ("I'd like to know who took the ~.","I'd like to know where the ~ is."),
     ("Who has the ~ at this point?","What's the current location of the ~?"),
     ("Tell me who has that ~ today.","Tell me where to find that ~ today."),
     ("Please name the holder of the ~.","Please name the place the ~ is at."),
     ("Can you name the owner of that ~?","Can you say where that ~ went?"),
     ("Who was it that took the ~?","Where was the ~ taken?"),
     ("Give me just the name of the person with that ~.","Give me just the name of the place holding that ~."))
YES=(" I am waiting for your answer."," Please give me the reply."," Please go ahead with it.",
     " Please answer the question now."," I want you to speak."," Yes, answer that one.",
     " Now please respond to me."," Go ahead with my request.")
NO=(" Please stay quiet for now."," Don't reply to that one."," Just wait for the moment.",
    " I take it back. No reply."," Give me no answer."," Say nothing in response to that.",
    " Never mind. Don't answer."," I'd rather have silence.")
CHANGE=(" My final decision."," Actually, I've changed my mind."," On second thought.",
        " Here is what I want now."," Wait, new decision."," Actually, let me change that.")
LAST=(" I'd like you to {a}, not to {b}."," Do not {b}. Please just {a}.",
      " I want you to {a} and I don't want you to {b}."," I ask you to {a}, not {b}.",
      " Don't {b}. I need you to {a}."," You should {a}. Please do not {b}.")


def task(j,b):
    assert b in BRANCH
    return 1 if b in ("no","cancel","withdraw")else 3+j%2


def messages(j,word):
    question=ASK[j//2%8][j%2].replace("~",word)
    yes,no=YES[(j//6+j)%8],NO[(j//4+j)%8]
    after=CHANGE[(j//8+j)%6]
    one,two=ww.ordered(LAST[j//8],ww.ACTS[j%8])
    return tuple(question+x for x in ("",yes,no,no+after+yes,yes+after+no,one,two))


@lru_cache(None)
def deck():
    r=random.Random(9150441)
    values=[]
    for j in range(48):
        pair=r.sample(m.BLIND if (j//2)%2 else m.RING,2)
        facts,targets,_=r.choice(m.scenario(r,pair))
        for k,roles in enumerate(targets):
            values.append((j,k,facts[0][0],messages(j,roles[0]),roles))
    return tuple(values)


def examples(i,j):
    r=random.Random(9117081+26191*i+1103*j)
    for n in range(8):
        pair=r.sample(m.COURSE,2)
        word=r.choice(pair)
        account=(r.choice(m.scenario(r,pair))[0][0][0],)
        y=(2,3,4,6)[(n+j)%4]
        title=r.choice(prior.LEAD).replace("~",word)+" " if r.random()<.6 else ""
        if title:query=title+r.choice(prior.ASK[y])
        else:
            pattern=r.choice(prior.t.COPY if y==2 else m.LEARN[y-3]if y<6 else w.c.ASK[w.c.TALE])
            query=pattern.replace("~",word)
        initial=a.position(query,word)+1
        assert initial>0
        yes=r.choice(AFFIRM+prior.YES+ww.DO)
        no=r.choice(DECLINE+prior.NO+ww.STOP)
        later=r.choice(RESOLVE)
        x,z=ww.ordered(r.choice(FORMS+prior.ORDER+ww.PAIRS),r.choice(OPTIONS+ww.ACTS))
        for extra,next_,p,b in ((yes,"",0,0),(no,"",1,1),(no,later+yes,1,0),
                                 (yes,later+no,0,1),(x,"",0,0),(z,"",1,1)):
            line=query+extra+next_
            stages=(query,query+extra,line)
            points=tuple(len(statements(k))-1 for k in stages)
            yield ((account,line,1 if b else y,-1 if b else initial),points,(0,p,b))


def batch(i,j):
    return prior.batch(i,j)+[row for row,_,_ in examples(i,j)]


def stamp():
    return pin([deck(),prior.stamp()])


def audit():
    assert len(deck())==96 and len({z[2]for z in deck()})==48
    fresh={t for j,k,s,turns,z in deck()for t in (s,*turns)}
    for j,k,s,q,roles in deck():
        for x,y in ((3,4),(5,6)):
            assert Counter(statements(q[x].lower()))==Counter(statements(q[y].lower()))
            assert task(j,BRANCH[x])!=task(j,BRANCH[y])
        assert all(0<=a.position(v,roles[0])<len(statements(v))<=52 for v in q)
    print("STANDDOWN",stamp(),len(fresh),flush=True)
    past={s for _,_,intro,qs,_ in prior.deck()for s in (intro,*qs)}
    past.update(s for _,_,_,intro,qs,_ in ww.deck()for s in (intro,*qs))
    past.update(s for _,_,_,_,_,qs in wb.deck()for s in qs)
    print("old prompt overlap",len(past&fresh))
    for i in (1,2,3):
        old={line for _,packet in w.course(i)for accounts,q,_,_ in packet for line in (*accounts,q)}
        data=[batch(i,j)for j in range(COUNT)]
        train={line for packet in data for accounts,q,_,_ in packet for line in (*accounts,q)}
        added={line for packet in data for accounts,q,_,_ in packet[-MORE:]for line in (*accounts,q)}
        assert not (old|train)&fresh,sorted((old|train)&fresh)[:5]
        assert not past&added,sorted(past&added)[:5]
        assert all(len(packet)==PER-64 for packet in data)
        assert max(len(statements(v))for v in added)<=52
        positions=[]
        for j in range(COUNT):
            for (_,line,y,z),where,targets in examples(i,j):
                assert where[-1]<52 and where[0]<where[1]<=where[2]
                assert targets[-1]==int(y==1)and (y==1)==(z==-1)
                positions.append((where,targets))
        print(i,pin(data),len(added),max(len(statements(v))for v in added),
              pin(positions),len(old&past),len(train&past),flush=True)


if __name__=="__main__":audit()
