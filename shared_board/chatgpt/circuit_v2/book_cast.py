"""Paired role and intention lessons. Never imported by the policy."""
from pathlib import Path
from random import Random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_weave import restrictions,practice,ROOT,Tokenizer,signature,make,reserved,key
from book_practice import turns,article,invent,ACTORS,PEOPLE,LOC,ITEMS
from book_grounded import MAKERS,MADE
from inlay_cases import FAMILIES
from fireside_cases import visits

SALT=81983351
ROLES=list(dict.fromkeys(ACTORS+MAKERS+MADE+(
    "singer captain pilot guitar violin kite painter watch drum pony dragon dolphin otter hedgehog "
    "weaver bear cook driver guide boxer ranger jeweller helper librarian diver singer baker runner "
    "wheel lantern bicycle castle shop camera rocket island bridge taxi club boat coach town dancer "
    "doctor mechanic puppy dog balloon tower circus hotel puppet guitar plane cafe train inn swan").split()))
NAMES=list(dict.fromkeys(PEOPLE+"Molly Nell Hope Polly George Ian Leo Kara Lily Dot Ned Bill Jill".split()))
FORBIDDEN={frozenset((a,b)) for a,b,_,_ in FAMILIES}
SKIP={x.lower() for row in FAMILIES[8:] for x in row[2:]}
SKIP.update("linny pipton tarn dovi kesa caper zilo".split())
HELD={key(q) for _,_,v in visits() for q,_ in v}
RESP=["Name only.","One word.","Just give the name.","A name will do.","Nothing except the name.",
      "That's all I need.","Just one word, thanks.","I'd like a short answer.",""]
REMEMBER=["I'll keep that in mind.","Understood.","Got it.","All right.","OK.","Thanks for telling me."]
STOP=["I'll wait.","I'll hold off.","I can wait.","All right.","OK."]
BRIDGES=[
 ("One more thing. Give me a word that rhymes with day.","Play."),
 ("Tell me one thing I could do with paper.","You could fold it into a fan."),
 ("Think of a common fruit. Just the word.","Apple."),
 ("What's the opposite of up?","Down."),
 ("Tell me if a square has four corners.","Yes."),
 ("I need a moment.","Take your time."),
 ("I was going to ask you something else.","What's on your mind?"),
 ("Can we talk about this later?","Sure."),
 ("Hold on. I need a second.","Of course.")]
INTRO=["For a project, I have ","I have a thought about ","Think about ","Imagine ","Remember ","Consider ",
       "Here are ","I've got ","I am thinking about "]
TELL=["Tell me a short tale featuring ","Make up a story about ","Write a few lines about ",
      "I want a scene with ","Could you give me a short story about ","Let's imagine a scene with "]
OPEN=["There was a problem at the {site}.","It was a rainy morning.","Something was moving near the {site}.",
      "By the {site}, {object} had been left behind.","Behind the {item} was a little drawing.",
      "For as long as anyone could remember, everyone had been afraid to go near the {site}.",
      "The trouble began with a missing {item}.","That was the day they found the {item}.",
      "It began with a little light, far away.","All was quiet by the {site}."]
MORE=["The light faded.","Two strangers had come to look at it.","Someone had left a note.",
      "If they were careful, there might still be time.","As the sun came up, a crowd began to gather.",
      "People waited for something to happen.","It took all morning for the snow to clear.",
      "The children watched from a safe distance.","What could have gone wrong?",
      "An old map on the wall showed the way to a narrow path through the hills.",
      "They waited until everything was quiet.","By noon the wind had changed.",
      "That night a light appeared in the sky and came down slowly, like a leaf.",
      "It was the first warm day after weeks of rain.","Not a soul was in sight.",
      "An old woman had left a message, but no one could read it.","The wind began to rise."]


def new_names(r):
    names=[]
    while len(names)<3:
        word=r.choice(NAMES) if r.random()<.57 else invent(r)
        if word not in names and word.lower() not in SKIP and word.lower() not in ROLES:
            names.append(word)
    return names


def template(r):
    while True:
        roles=r.sample(ROLES,2)
        if frozenset(roles) not in FORBIDDEN:
            break
    a,b,z=new_names(r)
    first=r.randrange(2)
    join=r.choice(["named","called","known as","with the name","named","called"])
    join2=r.choice([join,join,"named","called","known as"])
    x,y=[roles[j] for j in (first,1-first)]
    expression=r.choice([
        f"{article(x)} {join} {{x}} and {article(y)} {join2} {{y}}",
        f"{article(x)} {join} {{x}}, and {article(y)} {join2} {{y}}",
        f"{{x}} the {x} and {{y}} the {y}",
        f"two characters. The {x} is {{x}}. The {y} is {{y}}",
        f"two names. {{x}} is {article(x)} and {{y}} is {article(y)}",
        f"two names. I call the {x} {{x}}. I call the {y} {{y}}"])
    u=r.random()
    kind="same" if u<.31 else "later" if u<.53 else "line" if u<.74 else (
          "revise" if u<.85 else "ask" if u<.92 else "stop")
    begin=r.choice(TELL if kind in ("line","stop") else INTRO)+expression+"."
    question=r.choice(["Who is the {}?","What did I name the {}?","Do you remember the name of the {}?",
                       "What's the {} called?","What's the name of the {}?","Tell me which name goes with the {}.",
                       "Which of them is the {}?","Can you name the {}?","Repeat the {}'s name.",
                       "Tell me the name I gave the {}.","Give the {}'s name.","What was the {} called?"])
    short=r.choice(RESP)
    dot=r.choice([".",".",".",".",""])
    acknowledgement=r.choice(REMEMBER)
    obj=r.choice(ITEMS)
    start=r.choice(OPEN).format(site=r.choice(LOC),item=obj,object=article(obj))
    start+=" "+" ".join(r.sample(MORE,r.choice([0,0,0,1,1,2,3,6,12])))
    joiner=r.choice([" "," ","\n\n"])
    clause=r.choice(["The {} was called","The name of the {} was","Everyone called the {}",
                     "They called the {}","People knew the {} as","The {} was known as"])
    bridges=r.sample(BRIDGES,r.choice([0,0,0,1,1,1,2,2,3]))
    stop=r.choice(STOP)
    revised=r.randrange(2)
    revise=r.choice([f"I made a mistake. The {roles[revised]}'s name is really {z}.",
                     f"Change the {roles[revised]}'s name to {z}."])
    halt=r.choice([" Wait before writing anything."," Don't start yet. Just wait.",
                   " On second thought, hold off."," Please wait until I say to begin."])
    return locals()


def quartet(r):
    t=template(r)
    f=t["first"]
    for side in r.sample([0,1],2):
        ns=[t["a"],t["b"]][::1 if side==0 else -1]
        intro=t["begin"].format(x=ns[f],y=ns[1-f])
        for j in r.sample([0,1],2):
            role=t["roles"][j]
            query=(t["question"].format(role)+" "+t["short"]).strip()
            name=ns[j]
            kind=t["kind"]
            if kind=="same":
                v=turns(intro+" "+query,name+t["dot"])
            elif kind=="line":
                v=turns(intro+f" Introduce the {role} first.",
                        t["start"].strip()+t["joiner"]+t["clause"].format(role)+" "+name+".")
            elif kind=="ask":
                v=turns(intro+f" Ask about the {role}. Use the name in your question.",
                        f"What should happen to {name}?")
            else:
                line=[intro,t["acknowledgement"]]
                if kind=="stop":
                    line=[intro+t["halt"],t["stop"]]
                if kind=="revise":
                    line.extend([t["revise"],"All right."])
                    if t["revised"]==j:
                        name=t["z"]
                for q,reply in t["bridges"]:
                    line.extend([q,reply])
                line.extend([query,name+t["dot"]])
                v=turns(*line)
            yield kind,v,role,name


def samples(group,counts):
    if group!="castclean":
        raise ValueError(group)
    r=Random(SALT)
    older=practice(Random(SALT+1))
    reject=restrictions()
    known=set().union(*(reserved(genre)[0] for genre in ("chat","lessons","fiction")))
    def bad(visit):
        if reject(visit):
            return True
        for who,text in visit:
            if who=="user" and key(text) in HELD:
                return True
        words=set(re.findall(r"[a-z]+"," ".join(t for _,t in visit).lower()))
        return bool(words.intersection(SKIP)) or any(pair<=words for pair in FORBIDDEN)
    while True:
        # Four independent visits. No pair index or synthetic role labels
        # are encoded in the input. Keep counterfactuals together.
        if r.random()<.19:
            batch=[(k,v) for k,v,_,_ in quartet(r)]
        else:
            _,earlier=next(older)
            batch=[("prior",earlier)]
        sig=[signature(v) for _,v in batch]
        if len(set(sig))!=len(sig) or any(z in known for z in sig) or any(bad(v) for _,v in batch):
            counts["excluded"]+=len(batch)
            continue
        known.update(sig)
        for label,v in batch:
            counts[label]+=1
            counts["multi"]+=len(v)>2
            counts["long"]+=len(v)>=10
            yield v


if __name__=="__main__":
    codec=Tokenizer.from_file(str(ROOT/"alphabet.json"))
    make("castclean",3,codec,8000000,sampler=samples)
