"""Demonstrated action histories for training only. Nothing here runs at test."""
from random import Random

from book_pages import BOT,pad,Frame,journey,phrase
from book_lantern import invented,PROPS,SITES,character,ROSTER,article
from bindery_scenes import WORD
import book_dispatch as older

NOTES=pad.NOTES+("Notes","Notes","my notebook")
CHAT=pad.CHAT+("chat","chat")
NAT="zero one two three four five six seven eight nine ten eleven twelve".split()
LOOK=("In {c}, give the last word of {n}. Check first.",
      "Read {n} again and put only its last word in {c}.",
      "Go to {n}. What word is at the end? Just the word in {c}.",
      "Go back to {n} and copy the final word to {c}.",
      "Return to {n} and tell me in {c} what the last word says.",
      "Please inspect {n}. Say just the last word in {c}.",
      "Which word comes last in {n}? Check now, then tell me in {c}.",
      "I want just the final word in {c} after you look at {n}.",
      "Open {n}, then send just the last word to {c}.",
      "In {c} repeat just the very last word on the page in {n}.")
QUESTIONS=("What does {a} want?","Where is {a} going?","What is {a} afraid of?",
           "How old is {a}?","What should {a} do next?","What makes {a} laugh?",
           "Who is going with {a}?","Does {a} have a secret?","Is {a} in danger?")


class Session:
    def __init__(self,r,lines=None,initial=None):
        self.r=r
        self.lines=["",""] if lines is None else list(lines)
        self.at=r.randrange(4) if initial is None else initial
        self.views=[]
        self.rows=[]

    def say(self,prompt,reply,dest,read=False):
        if dest<0:
            if reply or read:
                raise ValueError("wait")
            tape=[Frame(BOT,self.at,self.lines[self.at-2][-128:].lstrip() if self.at>=2 else "")]
        else:
            tape=journey(self.at,self.lines,dest,read,self.r.random()<.09)
            self.at=tape[-1].view
            assert self.at==2+dest
            self.lines[dest]+=reply
        self.rows.extend([("user",prompt),("assistant",reply)])
        self.views.append(tape)

    def done(self):
        return pad.Visit(self.rows,self.views)


def enough(v):
    return all(t.isascii() and (t.isprintable() or not t)
               and ((bool(t) and len(t)<96) if who=="user" else len(t)<18000)
               for who,t in v)


def addition(r):
    pick=r.choice
    a,b=r.randrange(13),r.randrange(13)
    left,right=r.choice([(str(a),str(b)),(str(a),str(b)),(NAT[a],NAT[b])])
    symbol=pick(["plus","+","added to","and"])
    q=pick([f"How much is {left} {symbol} {right}?",f"What's {left} {symbol} {right}?",
            f"What is {left} {symbol} {right}?",f"Please add {left} and {right}.",
            f"Find the sum of {left} and {right}."])
    dest=pick(CHAT)
    hint=pick([f"Only a number in {dest}.",f"Type the digits in {dest}.",
               f"In {dest} give the result in digits.",f"Just the digits please, in {dest}.",
               f"Use {dest} for your answer. Digits only."])
    return pick([q+" "+hint,hint+" "+q]),str(a+b)


def inquiry(r,a):
    chat=r.choice(CHAT)
    q=r.choice([f"Ask something about {a} in {chat}. One question, no draft yet.",
                f"Before we start a story, ask me about {a} in {chat}.",
                f"Don't write yet. In {chat} ask one question about {a}.",
                f"Idea for a story with {a}. Just ask me one question in {chat}.",
                f"Leave my notebook alone. Ask me a question about {a} in {chat}.",
                f"In {chat}, could you ask me one thing about {a} first?"])
    return q,r.choice(QUESTIONS).format(a=a)


def quiet(r,a,p,s):
    note=r.choice(NOTES)
    topic=r.choice([a,a+" and the "+p,f"{a} at the {s}",f"{a} with {article(p)}"])
    return r.choice([f"I am thinking about a story with {topic} in {note}. Wait.",
                     f"Don't type anywhere yet. A story about {topic} can wait.",
                     f"Do nothing for now. We could write about {topic} later.",
                     f"Maybe a tale about {topic} in {note}. No typing please.",
                     f"Wait. I might ask for a story about {topic}. Do not type.",
                     f"Hold on. Leave {note} alone. Don't write about {topic} now."])


def draft(r,a,p,s,large=False):
    dest=r.choice(NOTES)
    key=r.choice([f"{a} and the {p}",f"{a} with {article(p)}"])
    if s:
        key=r.choice([f"{a}, {article(p)} and {article(s)}",f"{key} at the {s}",
                      f"{a} at the {s} with {article(p)}",f"the {p}, {a} and the {s}"])
    length=r.choice(["a long chapter","a story of over 1200 words","a 1200-word story",
                     "a long story","a full chapter","a story 1200 words long or longer",
                     "a long story of at least 1200 words"] if large else
                    ["a two-sentence story","a story in two sentences","two sentences",
                     "a story of two sentences","a tiny tale in two sentences"])
    verb=r.choice(["write","tell","draft","make up"])
    return r.choice([f"Open {dest}. Please {verb} {length} about {key}.",
                     f"In {dest} {verb} {length} featuring {key}.",
                     f"Could you {verb} {length} about {key} in {dest}?",
                     f"Go to {dest} and {verb} {length} about {key}.",
                     f"Please use {dest} for {length} with {key}.",
                     f"{key}. In {dest}, {verb} {length}."])


def little(r,a,p,s):
    find=r.choice(["found","lost","carried","dropped","left"])
    first=r.choice([f"{a} {find} {article(p)} by the {s}.",
                    f"By the {s}, {a} {find} {article(p)}.",
                    f"All morning {a} searched the {s} for the missing {p}.",
                    f"The {p} that {a} had hidden by the {s} was gone.",
                    f"Once {a} went to the {s} with a little {p}.",
                    f"Nobody at the {s} could tell {a} where to find the {p}."])
    final=r.choice([f"That night, a fox came looking for the {p}.",
                    f"The wind carried a whisper to {a}.",
                    f"The next morning there was a letter waiting at the {s}.",
                    f"Then the {p} began to {r.choice(['glow','sing','move','shake','laugh'])}.",
                    f"A small bird called out to {a}.",
                    f"Only {article(r.choice(ROSTER))} knew about the {p}.",
                    f"At dawn {a} saw {article(r.choice(PROPS))}."])
    return first+" "+final


def last(page):
    w=WORD.findall(page[-128:].lstrip())
    return w[-1].removesuffix("'s") if w else "Empty."


def interrupt(x):
    q,v=addition(x.r)
    x.say(q,v,0)


def reread(x,variant):
    r=x.r
    if variant=="blank":
        x.lines[1]=""
    elif variant=="other":
        before=last(x.lines[1])
        while last(x.lines[1])==before:
            x.lines[1]=little(r,invented(r),r.choice(PROPS),r.choice(SITES))
    elif variant!="own":
        raise ValueError("page condition")
    q=r.choice(LOOK).format(n=r.choice(NOTES),c=r.choice(CHAT))
    x.say(q,last(x.lines[1]),0,True)


def oldstory(r,entry):
    x=Session(r)
    a,p=entry["name"],entry["item"]
    if r.random()<.14:
        x.say(*inquiry(r,a),0)
    q=draft(r,a,p,None,True)
    x.say(q,entry["body"],1)
    if r.random()<.70:
        interrupt(x)
        reread(x,r.choice(["own","own","own","other","blank"]))
    return x.done()


def readstart(r):
    n,p,s=invented(r),r.choice(PROPS),r.choice(SITES)
    story=little(r,n,p,s)
    x=Session(r,[phrase(r),story if r.random()<.85 else ""])
    reread(x,"own")
    return "read",x.done()


def job(r,label=None):
    x=Session(r)
    a,b,role,c,p,s,end=character(r)
    name=f"{a} and the {p}"
    pick=r.choice
    if label is None:
        label=r.choices(["wait","question","sum","read","short","copy","edit","trace","give","order"],
                        [10,11,13,10,23,10,8,6,5,4])[0]
    if label=="wait":
        x.say(quiet(r,a,p,s),"",-1)
    elif label=="question":
        x.say(*inquiry(r,a),0)
    elif label=="sum":
        interrupt(x)
    elif label=="read":
        return readstart(r)
    elif label=="short":
        if r.random()<.11:
            x.say(quiet(r,a,p,s),"",-1)
        x.say(draft(r,a,p,s),little(r,a,p,s),1)
        if r.random()<.76:
            if r.random()<.9:
                interrupt(x)
            variant=pick(["own","other","own","other","blank"])
            reread(x,variant)
            label+="_"+variant
    elif label=="copy":
        panel=r.randrange(2)
        dest=pick(CHAT if not panel else NOTES)
        text=pick([f"{a} has {article(c)} {p}.",f"{a} {pick(older.VERBS)} the {p}.",
                   f"Write a story about {name}.",f"Wait for {a}.",f"Ask {b} about {a}.",
                   f"Go to Notes and type {a}.",f"Leave a message for {a}."])
        x.say(pick(older.WRITE).format(pane=dest,s=text),text,panel)
    elif label=="edit":
        # Opposite histories. Never carry a hypothetical change to the answer.
        x.say(f"I am calling the {role} {a}. Tell me the name in chat.",a,0)
        change=r.randrange(2)
        msg=pick([f"Change the name to {b}.",f"The correct name is {b}."]) if change else pick(
                 [f"Maybe {b}, but keep the old name.",f"How about {b}? Just an idea."])
        x.say(msg+" Repeat the current name in chat.",b if change else a,0)
        if r.random()<.8:
            interrupt(x)
            x.say(f"What's the name of the {role}? Just the name in chat.",b if change else a,0)
    elif label=="trace":
        v=pick(["keeps","has","owns"])
        thing=pick([v+" the "+p,"is at the "+s])
        stmts=[f"{a} {thing}.",f"{b} {v} the {pick([o for o in PROPS if o!=p])}."]
        r.shuffle(stmts)
        q=f"Who {thing}?"
        x.say(" ".join(stmts+[q,"Only a name in chat."]),a,0)
    elif label=="give":
        n=r.randrange(1,10)
        k=r.randrange(1,n+1)
        x.say(f"{a} has {n} coins. {a} gives {k} to {b}. How many are left with {a}? Digits in chat.",str(n-k),0)
    elif label=="order":
        r2=pick([o for o in ROSTER if o!=role])
        who=pick([a,b])
        dest=role if who==a else r2
        x.say(f"{a} is {article(role)}. {b} is {article(r2)}. What is {who}? One word in chat.",dest,0)
    else:
        raise ValueError(label)
    return label,x.done()
