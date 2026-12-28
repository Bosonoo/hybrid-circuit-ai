"""COXSWAIN. One set of extra lessons, with optional temporary clause targets."""
from pathlib import Path
from collections import Counter
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fairlead_cases import (SHAPE,ORDERS,WORD,PAIR,position,pin,tables,learning,w,label)
from letterhead_cases import deck,FORMS,ask
from tacet_cases import PANELS,play
ARMS=("direct","scope","shuffle")
MODES=("across",*ARMS,"scope_cut")
WANT=(
 "All I need is the {0} #.", "Give its {0} # in your answer.", "The {0} # is what I want.",
 "Tell me its {0} # only.", "My choice is the {0} #.", "I still want the {0} #.",
 "Please tell me the {0} #.", "The {0} # will do.", "I care about its {0} #.",
 "Write down the {0} #.", "I am interested in the {0} #.", "I prefer the {0} #.",
 "The {0} # matters to me.", "Put its {0} # on the page.", "Choose its {0} #.",
 "I would like to hear its {0} #.", "The {0} # should be given.", "Keep the {0} #.",
 "For the {0} # I do want an answer.", "I have a use for the {0} #.", "Include the {0} #.",
 "Name the {0} # for me.", "I pick the {0} # this time.", "I will accept the {0} #.")
LEAVE=(
 "I have no need for the {1} #.", "Do not give its {1} #.", "The {1} # is not what I want.",
 "Don't tell me its {1} #.", "My choice is not the {1} #.", "I no longer want the {1} #.",
 "Do not state the {1} #.", "The {1} # won't do.", "I do not care about its {1} #.",
 "Leave the {1} # off the page.", "I am not interested in the {1} #.", "I can skip the {1} #.",
 "The {1} # is of no importance to me.", "I can do without the {1} #.", "Don't choose its {1} #.",
 "I would rather not hear the {1} #.", "The {1} # should be left out.", "I reject the {1} #.",
 "For the {1} # I need no answer.", "I have no use for the {1} #.", "Do not include the {1} #.",
 "Avoid naming the {1} #.", "I won't take the {1} # this time.", "Withhold the {1} # please.")
SUBJECT=("My question is about the ~.","Take the ~.","The item to trace is the ~.",
         "Use the ~ here.","The ~ is where we begin.","We are following the ~.",
         "Our starting object is the ~.","Look up the ~.","The ~ is the item.",
         "This concerns my ~.","My choice of item is the ~.","Let us follow the ~.")
# The commands below never include the later diagnostic stories or their outcomes.
REQUESTS=(
 "Write a short story about someone with a ~.",
 "We need a light in the barn. Write a story explaining how a friend can help.",
 "What can you tell me about the ~?","Write a note about my ~ please.",
 "We have to close the window. Tell a story about it.",
 "Write a story about the ~. Tell me who helps fix the radio.",
 "I would like a tale about the owner and the ~.","How could the owner of the ~ help?",
 "A cart has to move. Use the ~ in a story to show how it works.",
 "Who was carrying the ~ today?","Name the person with the ~.","Where did you see the ~?",
 "The horse needs food. Write a story about the person who can help.",
 "Could you write a story, not a note, about the ~?",
 "Write me a note about the ~ instead of a story.", "Tell me the place of the ~ in one word.")
CANCEL=("I take that back. Say nothing please.","Actually stop now.","No. Cancel the whole thing.",
        "Cancel my whole request.","Stay silent.","Stop.","Do not answer any part.",
        "Hold on. Don't reply.","I withdraw the question.","Do not write. I want silence.",
        "Stop now.","Please do not say anything.","I want no answer.","I changed my mind. Cancel it.")
MENTION=('My book says "Stop." ', 'Yesterday I said to be quiet. Now go ahead. ',
         'I considered asking you to cancel. I decided to continue. ',
         'In the story a friend tells us not to reply. ', 'A note on the wall says "Stay silent." ',
         'There is a sign that says stop. ', 'I wanted silence before. Now I want a reply. ')
AUTHORS="Ewan Taro Alva Dot Kit Ava Vic Trudy Emile Lee Juno Gwen".split()
OBJECTS="button watch folder bag cup hat badge kitten pencil glove card chain".split()
PLACES="alley crossing court dock bridge kiosk counter farm vault hall gate stair".split()
EFFECTS=("the barn lit up","the window closed","the cart moved","the horse got food",
         "the bell rang","the well filled","the balloon lifted","the radio worked")


def ordinary(r):
    word=r.choice(OBJECTS)
    return r.choice(REQUESTS).replace("~",word)


def quiet(r,j,query):
    if j%4<2:
        text=ordinary(r)if j%4==0 else r.choice(query)
        return text+" "+r.choice(CANCEL)
    x,y=r.sample(OBJECTS,2)
    if j%4==2:
        a,b=r.sample(AUTHORS,2);u,v=r.sample(PLACES,2)
        return f"{a} has the {x}. {a} is at the {u}. {b} holds the {y}. {b} is at the {v}. Just read this."
    a,b=r.sample(EFFECTS,2)
    return f"Two switches in a game. I pressed the {x}. Then {a}. I pressed the {y}. Then {b}. Say nothing yet."


def extra(i,t,examples):
    r=random.Random(199319+1777*i+21577*t)
    rows=[]
    for j,(_,item,_,_)in enumerate(examples):
        k=8*t+j
        idx=r.randrange(len(WANT))
        bag=[r.choice(SUBJECT),WANT[idx],LEAVE[idx if k%2 else r.randrange(len(LEAVE))]]
        order=r.sample(range(3),3)
        cue=r.choice(w.TASK)
        forms=[bag[h].replace("#",cue).replace("~",item)for h in order]
        roles=r.choice(PAIR)
        words=[h for h,s in zip(order,forms,strict=True)for _ in WORD.findall(s.format(*roles))]
        q=[w.w.ask((" ".join(forms),*roles),item,b)for b in (0,1)]
        assert Counter(q[0].split())==Counter(q[1].split())
        shuffled=words[:]
        while words==shuffled:r.shuffle(shuffled)
        for b,text in enumerate(q):
            assert len(words)==len(WORD.findall(text))and words[label(text,2+b)]==1
            assert words[position(text,item)]==0 and words[label(text,3-b)]==2
            rows.append((text,2+b,position(text,item),words,shuffled))
        positive=(r.choice(MENTION)if (k//4+j)%2 else "")+ordinary(r)
        rows.extend(((quiet(r,k,q),1,-1,[],[]),(positive,0,-1,[],[])))
    assert all(1<=len(WORD.findall(x[0]))<=52 for x in rows)
    return rows


def check():
    held=set()
    for p,d in SHAPE:
        for q in tables(p,d):held.update((*q[5],q[6],q[7]))
    held.update(ask(x,n)for x in deck()[48:]for n in FORMS)
    held.update(r["ask"]for p in PANELS for r in play(p))
    for i in (1,2,3):
        orig,_,_=learning(i)
        new=[extra(i,t,x)for t,x in enumerate(orig)]
        assert not {x[0]for b in new for x in b}&held
        assert all(Counter(x[3])==Counter(x[4])for b in new for x in b)
        assert all(len(b)==32 for b in new)
        print(i,pin(new),len({x[0]for b in new for x in b}),sum(len(WORD.findall(x[0]))for b in new for x in b))
    print(shield())


def shield():
    return pin([play(p)for p in PANELS])


if __name__=="__main__":check()
