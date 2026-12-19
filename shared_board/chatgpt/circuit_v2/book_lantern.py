"""Single continuous passages and multi-purpose dialogue for LANTERN.

No written answer, role ID, progress counter, plot or memory lookup enters
evaluation. Templates below are practice targets only. Distinguish invented
exercises, renamed public prose, and the circuit's actual generations.
"""
import argparse
from collections import Counter
from pathlib import Path
from random import Random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_shelves import load,chapters,SHELVES
from book_storybank import RARE,scenes
from book_salon import (accept,activate,turns,ROOT,Tokenizer,signature,key,reserved,WEAK,
                        make,interleave,article,options,suitable)
from book_chapters import STOP
from book_mix import simple,KNOWN
from book_ballad import COMMON,PLACES,ROLES
from book_rivals import pair,practice,names,person
from book_cast import quartet,ITEMS,BRIDGES,REMEMBER
from book_narrative import original
from book_work import COATS
from candid_cases import visits

SALT=20237419
OMIT={key(q) for _,_,row in visits() for q,_ in row}
ROSTER=list(dict.fromkeys(ROLES+("gardener singer mechanic coach builder sailor drummer actor artist dancer "
             "detective teacher guide inventor cyclist shepherd musician potter knight shepherd runner").split()))
SITES=list(dict.fromkeys(PLACES+"dock studio station lake forest town square garden port barn inn".split()))
PROPS=list(dict.fromkeys(ITEMS+("key lock toy bowl book purse glove wheel bottle flute bell stick needle "
            "basket map ticket picture coin scarf camera lamp mirror purse hat shoe compass letter").split()))
COLOUR=list(dict.fromkeys(COATS+["red","gold","white","crimson","bronze"]))
EXCLUDE=STOP|set(("He His Her Young Father Sir Again Until Without Never No Nor While Arthurian "
                  "Sunday Tuesday Monday Wednesday Friday Saturday March April June July England "
                  "What Indeed Better Besides All Last Good Wherever None Aunt Uncle Mother Ladies "
                  "Such Now Perhaps Just Through Anyone Because Another From Sometimes You Here "
                  "Surely Certainly Much Even During With Someone There Thank When Nothing People "
                  "However Think Look Why Both Somehow Neither Soon Other Now Very Before Whatever "
                  "Little Miss Several Every Their Many Over Half Still Dear North South Nor East West").split())


def permitted():
    old=accept()
    def check(session):
        return (not any(RARE.search(s) or (who=="user" and key(s) in OMIT) for who,s in session)
                and old(session))
    return check


def invented(r,body=""):
    while True:
        a=person(r)
        if a.lower() not in body.lower() and 4<=len(a)<=9 and a not in EXCLUDE:
            return a


def swap(text,old,name):
    return re.sub(r"\b"+re.escape(old)+r"\b",name,text)


def whole(r):
    # One chapter or one continuous scene. Do not fill out a length by
    # stitching unrelated accounts. No author held for assessment is used.
    base=[("chapter",x) for x in chapters(SHELVES)]
    base.extend(("scene",x) for x in scenes())
    r.shuffle(base)
    for origin,doc in base:
        text=doc["text"]
        if WEAK.search(text):
            continue
        n=len(text)
        possible=[s for s in doc["names"] if s not in EXCLUDE]
        if not possible:
            continue
        both=[s for s in possible if s in text[:n//3] and s in text[-n//3:]]
        old=(both or possible)[0]
        name=invented(r,text)
        text=swap(text,old,name)
        item=r.choice(doc["nouns"])
        if name not in text or item not in text.lower():
            continue
        others=[s for s in possible if s!=old]
        more=others and r.random()<.32
        other=r.choice(others) if more else ""
        about=f"{name} and {other}" if more else name
        how=r.choice(["a long story","a long story, at least 1200 words","a long piece of fiction",
                      "a story of at least a thousand words","a long scene with dialogue",
                      "a lengthy story","a long story of 1,200 words or more","a full chapter",
                      "a story over a thousand words long","a long chapter","a full length story"])
        intro=r.choice(["Write ","Please write ","Could you give me ","I'd like ","Make up ",
                        "Please tell me ","I would like you to write ","Tell me "])
        request=r.choice([f"{intro}{how} about {about} and the {item}.",
                          f"I have an idea involving {about} and the {item}. {intro}{how}.",
                          f"{intro}{how}. Put {about} in it and mention the {item}.",
                          f"{intro}{how} featuring {about}. Work in the word {item}.",
                          f"My subject is {about}. Include the {item}. {intro}{how}."])
        if r.random()<.19:
            conversation=turns("I have an idea for some fiction involving "+about+" and the "+item+".",
                               r.choice(["How long should it be?","What would you like me to write?",
                                         "Shall I write it now?"]),intro+how+".",text)
        else:
            conversation=turns(request,text)
        if r.random()<.51:
            recall=r.choice(["What was the first name I gave you? Just the name.",
                             "Repeat the first character name in my request. Nothing else.",
                             "Which name did I mention first? Only the name.",
                             "Remind me of the name I suggested first. One word."])
            conversation+=turns(recall,name+r.choice(["","."]))
        yield origin,conversation


def short(r):
    for body in simple():
        if not 60<=len(body.split())<=170 or WEAK.search(body) or not suitable(body):
            continue
        words=Counter(re.findall(r"[A-Za-z]+",body))
        old=next((w for w in words if w in KNOWN and words[w]>=3 and w not in EXCLUDE),None)
        if not old:
            continue
        name=invented(r,body)
        text=swap(body,old,name)
        things=[v for v in sorted(COMMON) if words[v]>=2]
        topic=(name+" and the "+r.choice(things)) if things and r.random()<.8 else name
        prompt=r.choice(["Would you tell me a short story about ","Tell a brief tale featuring ",
                         "Write a little story about ","Make up a short story about ",
                         "Give me a story in fewer than 180 words about ","I'd like a very short story with "])
        v=turns(prompt+topic+".",text)
        if r.random()<.25:
            v+=turns("Who was the story about? Name only.",name+".")
        yield "simple",v


def character(r):
    a,b=names(r)
    while len(a)<4 or len(b)<4:
        a,b=names(r)
    title=r.choice(ROSTER)
    coat=r.choice(COLOUR)
    prop=r.choice(PROPS)
    site=r.choice(SITES)
    term=r.choice(["",".","."])
    return a,b,title,coat,prop,site,term


def idea(r,a,title,coat,prop,site):
    what=article(coat+" "+prop)
    return r.choice([f"{a} the {title} with {what} at the {site}",
                     f"{article(title)} named {a} who finds {what} at the {site}",
                     f"{a}, {article(title)} at the {site}, and {what}",
                     f"{what} by the {site} and {article(title)} called {a}",
                     f"{a} the {title} and the {coat} {prop} from the {site}"])


def little(r,a,title,coat,prop,site,two=False):
    pick=r.choice
    start=pick([f"On the way to the {site}, {a} the {title} found {article(coat+' '+prop)}.",
                f"When {a} the {title} got to the {site}, the {coat} {prop} was gone.",
                f"{a} the {title} kept a secret at the {site}.",
                f"The {coat} {prop} at the {site} made {a} the {title} nervous.",
                f"All morning {a} the {title} waited behind the {site}.",
                f"{a}, {article(title)}, knew just where to look for the {coat} {prop}."])
    if two:
        return start+" "+pick([f"There was something strange about that {coat} {prop}.",
                               f"Somebody had written a warning on the {prop}.",
                               f"As the sun went down, the {prop} began to glow.",
                               f"A child in a boat was calling out for the {prop}."])
    # These short, deliberately regular teaching scenes get their own count.
    return pick([
        f"{a} the {title} came to the {site} looking for the {coat} {prop}. The only thing lying on the ground was a piece of string. When {a} pulled the string, up came the {prop}, wrapped in a paper bag.",
        f"Every morning {a} the {title} passed the {site} on the way to work. One day there was {article(prop)} on the steps. It was {coat}, just like the one {a} had lost. There was even the same little scratch on it.",
        f"At the {site}, {a} the {title} found {article(coat+' '+prop)}. Nobody came to claim it until a little girl arrived with a picture she had drawn. It showed the {prop} in every detail, even the mark underneath. {a} gave it back to her.",
        f"The {coat} {prop} had disappeared from the {site}. {a} the {title} wanted to help. A trail of crumbs led to an open window. There was the {prop}, with a small bird perched on top.",
        f"{a} the {title} was the last to leave the {site}. Just outside the door was {article(coat+' '+prop)}. A note beside it read, 'For the one who always stays to help.' For once {a} had nothing to say."])


def author(r):
    pick=r.choice
    a,b,title,coat,prop,site,end=character(r)
    about=idea(r,a,title,coat,prop,site)
    how=pick(["Write","Make up","Please draft","I would like","Give me","Tell me"])
    recall=pick([f"Who was the {title}? Just one name.",f"Give the {title}'s name and nothing else.",
                 f"Which character is the {title}? The name alone.",f"What's the name of the {title}? One word."])
    answer=a+end
    q=pick([f"What's the most important thing to {a}?",f"Where is {a} going next?",
            f"Why did {a} go there?",f"How old is {a}?",f"What is {a} afraid of?",
            f"What should {a} find out?",f"Does {a} have a friend nearby?"])
    kind=r.choices(["write","tiny","discuss","pack","review","role","hold","retell"],
                   [19,15,12,7,11,11,9,16])[0]
    target=pick([f"The story idea is about {about}.",f"We are discussing {about}.",
                 f"Imagine {about}.",f"Here is my idea. It's about {about}."])
    if kind=="write":
        prompt=pick([f"{how} a brief tale with {about}.",f"{how} a short story about {about}.",
                     target+" "+how+" a short tale.",f"{how} a little story featuring {about}."])
        v=turns(prompt,little(r,a,title,coat,prop,site))
    elif kind=="tiny":
        prompt=pick([f"{how} two sentences about {about}.",target+" Write the first two sentences.",
                     f"{how} a scene with {about}. Make it exactly two sentences."])
        v=turns(prompt,little(r,a,title,coat,prop,site,True))
    elif kind=="discuss":
        prompt=pick([target+f" Before starting, ask a single question about {a}.",
                     f"Don't write anything about {about} yet. Ask one question about the character.",
                     f"I want to discuss {about}. Ask me something about {a} first.",
                     target+f" What would you like to know about {a}? Just one question."])
        v=turns(prompt,q)
    elif kind=="pack":
        pack=r.sample(["Blanket","Bread","Water","Compass","Map","Rope","Jacket","Torch","Tent","Coat","Notebook"],3)
        v=turns(target+f" List three supplies for {a}.","- "+"\n- ".join(pack))
    elif kind=="review":
        v=turns(target+" Don't write the story yet.",pick(["I'll wait.","I'll hold off.","All right."]),
                f"I might change the {title}'s name to {b}. I'm just wondering for now. What is the current name? Name only.",
                answer)
    elif kind=="role":
        v=turns(target+" "+recall,answer)
    elif kind=="hold":
        v=turns(target+pick([" Just wait."," I haven't decided yet. Hold on."," Please don't start.",
                      " We can write it later. Wait for me."]),pick(["I'll wait.","I'll hold off.","I can wait."]))
    else:
        v=turns(target+" Ask me about the main character.",q,
                pick([f"First, let's call the {title} {b} instead.",f"Correction. The {title} is named {b}.",
                      f"I've settled on {b} as the new name of the {title}."]),pick(REMEMBER))
        answer=b+end
        if r.random()<.48:
            v+=turns(f"Please draft two sentences with the new name.",little(r,b,title,coat,prop,site,True))
    if kind!="role" and r.random()<.74:
        for i in range(pick([0,0,0,1,1,2,3])):
            v+=turns(*pick(BRIDGES))
        v+=turns(recall,answer)
    return kind,v


def materials(r,group):
    def authored():
        while True:
            yield author(r)
    def basics():
        while True:
            yield "ordinary",options(r)
    def tasks():
        while True:
            kind=r.choice(["sum","balance","give","earlier","owner","role","edit","signal","intent"])
            for v in pair(r,kind):
                yield "rivals",v
    def roles():
        while True:
            for _,v,_,_ in quartet(r):
                yield "cast",v
    def legacy():
        for _,v in practice(r):
            yield "prior",v
    if group=="situations":
        sources={"authored":(35,authored()),"prior":(18,legacy()),"pairs":(22,tasks()),
                 "roles":(14,roles()),"general":(11,basics())}
    elif group=="fables":
        def brief():
            while True:
                kind,v=author(r)
                if kind in ("write","tiny","retell","discuss"):
                    yield kind,v
        sources={"long":(4,whole(r)),"short":(52,short(r)),
                 "short_new":(42,brief()),"original":(2,(("original",v) for v in original(r)))}
    else:
        raise ValueError(group)
    for _,v in interleave(r,sources):
        yield v


def samples(group,counts):
    r=Random(SALT+int(group=="situations"))
    allow=permitted()
    known=set().union(*(reserved(k)[0] for k in ("chat","lessons","fiction")))
    used=set()
    for tag,s in materials(r,group):
        mark=signature(s)
        if tag=="original" and counts["original_long"]>=20 and any(
                who=="assistant" and len(t.split())>=1200 for who,t in s):
            continue
        body=max((text for role,text in s if role=="assistant"),key=len)
        if mark in known or not allow(s) or (len(body)>830 and body in used):
            counts["excluded"]+=1
            continue
        known.add(mark)
        if len(body)>830:
            used.add(body)
        counts[tag]+=1
        counts[tag+"_long"]+=len(body.split())>=1200
        counts[tag+"_words"]+=len(body.split())
        counts["multi"]+=len(s)>2
        yield s


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("groups",nargs="+",choices=["situations","fables"])
    args=cli.parse_args()
    load()
    activate()
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    for group in args.groups:
        make(group,3,codec,sampler=samples)
