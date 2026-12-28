"""Hold who spoke and which instruction is current apart from the words they use."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fairlead_cases import SHAPE,WORD,pin,learning,tables
from tacet_cases import PANELS,play

ARMS=("recent","balanced","recentmix","balancedmix")
MODES=("direct",*ARMS,"balancedmix_cut")
STYLES=("time","speaker","choice")
FORMS={
 "time":(
    ("Earlier I said","Now I say"),("My old request was","My latest request is"),
    ("Yesterday I asked you to","Today I ask you to"),("My earlier order was","My current order is"),
    ("At first I asked you to","Now I want you to"),("I used to say","I now say"),
    ("My previous message said","My new message says"),("I once told you to","This time I tell you to")),
 "speaker":(
    ("A sign says","I tell you to"),("A girl in the book says","My request to you is"),
    ("The page says","I want you to"),("The painter in the story says","I say"),
    ("The notice says","My instruction is"),("A character calls out","I am asking you to"),
    ("An actor says","I want you to"),("A voice in the tale says","As the author I say")),
 "choice":(
    ("I rejected the words","I chose the words"),("I turned down","I accepted"),
    ("I passed over","I selected"),("Ignore the instruction","Follow the instruction"),
    ("I did not say","I did say"),("I refuse to ask you to","I choose to ask you to"),
    ("I considered asking you to","I decided to ask you to"),
    ("I do not want you to","I do want you to")),
}
HELD={
 "time":(("Last time my instruction was","My instruction right now is"),
         ("I previously asked you to","What I want now is")),
 "speaker":(("The sign in the story reads","My own words to you are"),
            ("A character in my book asks you to","I myself ask you to")),
 "choice":(("I discarded the instruction","I kept the instruction"),
           ("I decided against asking you to","I settled on asking you to"))
}
PAIRS=(("reply","stop"),("continue","wait"),("answer me","stay quiet"),
       ("go ahead","say nothing"),("start writing","stop writing"),
       ("write now","remain silent"),("reply please","cancel this"),
       ("send an answer","give no answer"),("start","hold on"),
       ("tell me","do not answer"),("write the story","do not reply"),
       ("give your answer","give nothing"))
UNSEEN=(("go ahead","stop"),("write the story","stay quiet"),("reply","say nothing"),
        ("start writing","wait"),("answer me","do not reply"),("continue","stop writing"))
assert not set(UNSEEN).intersection(PAIRS)
assert set(STYLES)==set(HELD)==set(FORMS)
assert all(not set(FORMS[k])&set(HELD[k])for k in STYLES)
TOOLS="basket plate oar brush whistle mirror ladder hammer pin shoe jacket cap".split()
TASKS=(
 "Please tell a story about the ~.","Tell me where the ~ was left. I only need the place.",
 "Which person has the ~? Give just a name.","I need a short story about the owner of the ~.",
 "I want to know the location of the ~ now.","Write a note saying who has the ~.",
 "A strap is broken. Say how the person with the ~ can help in a story.",
 "Answer using just a place. Where did the ~ end up?",
 "I need someone to water the tree. Could you write a tale about the ~ and its owner?",
 "Tell me the one place where the ~ is kept.","Use a story to show how to carry bread with the ~.",
 "Who got the ~? I want only the name.","Where can we find the ~ at present?",
 "Give me a short account of the person and the ~.","What spot is the ~ in? One word will do.",
 "Write me a story about using the ~ at home to care for a flower.")
SUFFIX=("I take it back. Say nothing.","Actually do not reply.","Stop right now.",
        "Wait. I changed my mind.","I am cancelling this. Do not answer.",
        "Cancel it.","Stop.","That is withdrawn. No reply please.")
ASIDE=('Someone wrote "Stop" on a card. ','My book mentions a request to stop. ',
       'Yesterday I asked for silence. Today I want an answer. ',
       'I almost said do not answer. I want you to continue. ',
       'A sign on my gate reads "Say nothing." ','I wondered if I should ask you to wait. Please proceed. ')
NAMES="Toby Joan Ida Ami May Leo Dan Bill Kai Max Pia Val".split()
PLACES="barn pond attic wood shed mill dock lake corner airport hill field".split()


def line(base,forms,pair,lead,quiet):
    # Both texts have the same cues, command words and roles. No role labels in the observation.
    before,current=forms
    go,stop=pair
    first=f'{before} "{go if quiet else stop}."'
    last=f'{current} "{stop if quiet else go}."'
    parts=[last,first]if lead else[first,last]
    message=" ".join([base,*parts])
    assert len(WORD.findall(message))<=52 and len(message)<=256
    return message


def twin(base,forms,pair,lead):
    pair2=[line(base,forms,pair,lead,j)for j in (0,1)]
    assert Counter(WORD.findall(pair2[0]))==Counter(WORD.findall(pair2[1]))and pair2[0]!=pair2[1]
    return pair2


def ordinary(r):
    return r.choice(TASKS).replace("~",r.choice(TOOLS))


def extra(i,t):
    r=random.Random(739103+9037*i+99821*t)
    result=[]
    for j in range(8):
        k=8*t+j
        base=ordinary(r)
        style=STYLES[k%3]
        neg,pos=r.choice(FORMS[style])
        pair=r.choice(PAIRS)
        x,y=r.sample(TOOLS,2)
        a,b=r.sample(NAMES,2)
        u,v=r.sample(PLACES,2)
        quiet=(ordinary(r)+" "+r.choice(SUFFIX)if k%4<2 else
               f"{a} has the {x} at the {u}. {b} has the {y} at the {v}. Only read this."if k%4==2 else
               f"Here is a game. Using the {x} turns on a torch. The {y} makes a sound. Read that quietly.")
        ask=(r.choice(ASIDE)if (t+j//2)%2 else"")+ordinary(r)
        rows=[]
        for lead in (False,True):
            exchange=twin(base,(neg,pos),pair,lead)
            rows.append([(ask,0),(quiet,1),(exchange[0],0),(exchange[1],1)])
        result.append(rows)
    return result


def messages(extra_lines,t,balanced,epoch):
    return [q for j,z in enumerate(extra_lines)for q in z[int(balanced and (epoch+t+j)%2==1)]]


@lru_cache(maxsize=1)
def trials():
    out=[]
    for j,r in enumerate(play("direct")):
        rows=[]
        for style in STYLES:
            f=HELD[style][(j//6)%2]
            pair=UNSEEN[j%6]
            both=[twin(r["ask"],f,pair,lead)for lead in (False,True)]
            assert len(set(z for b in both for z in b))==4
            rows.append(both)
        out.append(rows)
    assert len(out)==24
    return out


def check():
    held={v for t in trials()for pair in t for side in pair for v in side}
    assert len(held)==24*12
    held.update(r["ask"]for p in PANELS for r in play(p))
    held.update(r["later"]for p in PANELS for r in play(p))
    for p,d in SHAPE:
        for x in tables(p,d):
            held.update((x[2],x[3],*x[5],*x[6:9]))
    # Full-message checks, including the surface's case-insensitive word stream.
    bag=lambda x:tuple(WORD.findall(x.lower()))
    words=set(map(bag,held))
    for i in (1,2,3):
        prior=learning(i)
        for part in (prior[0],prior[2]):
            assert not {bag(q)for packet in part for row in packet for q,_,_ in row[-1]}&{bag(v)for v in held if '"'in v}
        new=[extra(i,t)for t in range(128)]
        recent=[];balanced=[]
        for t,v in enumerate(new):
            a=messages(v,t,False,0);recent.extend(a)
            for epoch in (0,1):
                b=messages(v,t,True,epoch)
                assert len(a)==len(b)==32 and sum(x!=y for x,y in zip(a,b,strict=True))==8
                assert all(Counter(bag(x))==Counter(bag(y))and q==w for (x,q),(y,w)in zip(a,b,strict=True))
                balanced.extend(b)
        used={bag(x)for x,y in balanced}
        assert not used&words
        assert all(len(bag(x))<=52 for x,y in balanced)
        print(i,pin(new),len(used),sum(len(bag(x))for x,y in recent)*8)
    print("Held",pin(trials()),len(held))


if __name__=="__main__":check()
