"""Teacher for the DUET comparison. Produces text lessons, never a live response."""
from pathlib import Path
from random import Random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from afterword_cases import cases,QUESTIONS,OPTIONS
from book_cast import (ROOT,reserved,signature,Tokenizer,make,practice,quartet,turns,article,
                       BRIDGES,REMEMBER,PEOPLE,key)
from book_salon import accept

SALT=24122107
PAIR={frozenset((a,b)) for _,a,b,_ in OPTIONS}
BLOCK={key(q) for _,msgs in cases() for q in msgs}|{key(q) for q in QUESTIONS}
SUBJECTS={
    "colour":("red yellow brown pink grey black purple orange teal indigo lilac rose blue gold silver white amber green scarlet violet",
              ["a sail","a balloon","a front door","an old sign","the boat","some curtains","a bike","the first button","a scarf","a roof","the school gate","my new hat"]),
    "animal":("squirrel tiger leopard dolphin fox badger panda snake gorilla snail cat lamb hen stork parrot dog pig mouse lion frog rabbit turtle wolf monkey lizard",
              ["an adventure","my new game","the next tale","a little play","a forest puzzle","the hero of a book","a drawing","a statue","my first song","our parade"]),
    "place":("school schoolyard valley garden house cottage station farm field library park pond shop river castle mill island museum tower barn cave beach mountain forest village",
             ["a family holiday","a story","a picnic","a morning walk","an imaginary visit","a little surprise","my first scene","a school trip","a little adventure","a dream"]),
    "object":("book sock candle ball cup pan brush key bag box coin hammer drum shell bell pearl pencil kite radio rope ring map lantern bottle",
              ["a drawing","a riddle","a little adventure","a magic trick","my story","a game","a song","a present","my poster","an imaginary sale"]),
    "name":(" ".join(PEOPLE),["a bear","a friend","a doll","a captain","a rider","an explorer","the baker","a new pet","a robot","a pilot"]),
}
FIRST=["Choose","Select","Pick","Please choose","I need you to choose","Would you pick","Decide on"]
ENDING=["One word will do.","Give one word.","Just the word.","I want only the word.","Say one of them, nothing else.",
        "One word.","No explanation.","Answer in one word, please.","I only need your pick.","A single word."]
REPEAT=["Which did you pick?","Tell me your selection again.","You chose which one?","What was the word you selected?",
        "Which word was your choice?","Which one did you decide on?","Say your choice again.",
        "Do you remember your pick?","What did you go for?", "Give me the word you used earlier."]
FIRST_PICK=["Give me your original choice.","Which did you choose first?","Which one was your first pick?",
            "What did you originally decide?","What was your selection before the change?"]
SENTENCES=["Can you use that in two sentences?","Write a little story about the one you picked.",
           "Tell me a very short story using your selection.","Build a tiny scene around it. Two sentences please.",
           "Use your answer in a pair of sentences.","Give me two lines with that word.",
           "A two-sentence story with your choice, please.","Write two sentences that use it.",
           "Make up a tiny tale using your answer.","Put your word in a short scene."]
LATER=["What was the other option?","Which was the one you didn't choose?","Name the other one.",
       "What was the alternative you didn't pick?"]


def scene(k,name,word,obj):
    # Share the story frame between opposite branches. The chosen content differs.
    thing=article(word)
    choices={
        "colour":[f"{name} found a {word} feather. It pointed the way home.",
                  f"Only one window glowed {word}. That was how {name} knew where to knock.",
                  f"A {word} light flashed on the hill. The boat turned towards it.",
                  f"{name} drew a {word} circle. A little face peered through it.",
                  f"The door was {word} yesterday. This morning it was gone."],
        "animal":[f"{name} heard {thing} calling. It needed help getting home.",
                  f"A small {word} was hiding in the garden. {name} could see its footprints in the mud.",
                  f"{name} drew {thing}. It leapt right off the page.",
                  f"The {word} made a new friend. They played until dark.",
                  f"On the path stood {thing}. It was holding a tiny sign."],
        "object":[f"Under the bed {name} found {thing}. A note on it said to look outside.",
                  f"The {word} was gone. {name} found it again in the garden.",
                  f"{name} was holding {thing}. Nobody knew where it had come from.",
                  f"Someone left {thing} on the step. When {name} looked again, it was gone.",
                  f"{name} drew {thing}. It looked so real that friends tried to pick it up."],
        "place":[f"{name} went to the {word} early. The sun was just coming up.",
                 f"The {word} was silent. Suddenly {name} heard a familiar song.",
                 f"A trail of yellow stones led to the {word}. {name} followed it.",
                 f"{name} saw smoke by the {word}. Luckily it was just a campfire.",
                 f"Nobody could see the {word}. Then the fog lifted."],
        "name":[f"{word} found a note inside an old book. The ink was still wet.",
                f"Every morning {word} climbed the hill. Today there was a new trail.",
                f"{word} opened the door. Three little birds came hopping in.",
                f"The sun woke {word} early. It was time for a new adventure.",
                f"Nobody had heard from {word} for weeks. Then a letter came."],
    }
    return choices[k][obj]


def prompt(r):
    k=r.choice(list(SUBJECTS))
    pool,objects=SUBJECTS[k]
    options=r.sample(list(dict.fromkeys(pool.split())),2)
    obj=r.choice(objects)
    word=article(k)
    call,end=r.choice(FIRST),r.choice(ENDING)
    a,b=options
    first=r.choice([
        f"{call} {word} for {obj}. {a} or {b}? {end}",
        f"{call} between {a} and {b} for {obj}. {end}",
        f"{a.capitalize()} or {b}? I want you to pick one for {obj}. {end}",
        f"For {obj} I'll need {word}. The options are {a} and {b}. {call} one. {end}",
        f"Help me with {obj}. Which do you want, {a} or {b}? {end}",
        f"I'll let you choose {word}. Do you like {a} or {b} for {obj}? {end}",
        f"Our choices are {a} and {b}. Which do you prefer? {end}",
        f"Pick one of these. {a.capitalize()}, {b}. {end}",
        f"What should I use for {obj}? {a.capitalize()} or {b}? {end}"])
    return k,options,first


def siblings(r):
    k,options,first=prompt(r)
    name=r.choice([n for n in PEOPLE if n.lower() not in {v.lower() for v in options}])
    kind=r.choices(["recall","switch","echo","decline","other","scene","topic","mix","contrast"],
                   [12,10,14,6,7,26,6,9,10])[0]
    context=r.sample(BRIDGES,r.choice([0,0,0,0,1,1,2,3]))
    line=r.choice(SENTENCES)
    back=r.choice(REPEAT)+" "+r.choice(ENDING)
    pick=r.choice(FIRST_PICK)+" "+r.choice(ENDING)
    another=r.choice(LATER)+" "+r.choice(ENDING)
    signal=r.choice(["Please change that to","Use this instead,","Actually, my decision is","Make that"])
    last=r.choice(["Which are we going with now?","What is it now?","Which is my final choice?"])
    asked=r.choice(["Which did I pick?","What was my choice?","Which did I choose?"])
    youre=r.choice(["What did you pick yourself?","Which one was your choice?","What did you go with?"])
    whose=r.choice([True,False])
    my=r.choice(options)
    user=r.choice(["My choice was","I would have said","I picked"])+f" {my}."
    revised=r.choice(options)
    reply=r.choice(REMEMBER)
    stay=r.choice(["I'm not ready for a story yet. Wait.","Don't write the story. Please wait.",
                   "Hold off for a moment. No story right now."])
    word=r.choice(["I'll wait.","All right. I'll hold off."])
    frame=r.randrange(5)
    ending=r.choice([".",".",""])
    ask_start=r.random()<.5
    if kind in ("scene","topic","mix") and any(options[1-i].lower() in
            re.findall("[a-z]+",scene(k,name,options[i],frame).lower()) for i in range(2)):
        frame=next(j for j in range(5) if all(options[1-i].lower() not in
            re.findall("[a-z]+",scene(k,name,options[i],j).lower()) for i in range(2)))
    for index in r.sample([0,1],2):
        choice=options[index]
        other=options[1-index]
        selected=choice.capitalize()+ending
        hist=[first,selected]
        for q,t in context:
            hist.extend([q,t])
        if kind=="switch":
            hist.extend([signal+" "+revised+".",reply,pick if whose else last,selected if whose else revised.capitalize()+ending])
        elif kind=="contrast":
            hist.extend([user,reply,asked if whose else youre,my.capitalize()+ending if whose else selected])
        elif kind=="echo":
            hist.extend([back,selected])
        elif kind=="other":
            hist.extend([another,other.capitalize()+ending])
        elif kind=="decline":
            hist.extend([stay,word,pick,selected])
        elif kind=="recall":
            hist.extend([pick,selected])
        else:
            story=scene(k,name,choice,frame)
            hist.extend([line,story])
            if kind=="scene":
                hist.extend([back,selected])
            if kind=="mix":
                hist.extend([user,reply,asked if whose else pick,my.capitalize()+ending if whose else selected])
            if kind=="topic":
                q="Tell me the "+("first" if ask_start else "last")+" word of those sentences. Just one word."
                answer=story.split()[0 if ask_start else -1].strip(".,!?")+"."
                hist.extend([q,answer])
        yield kind,turns(*hist)


def samples(group,counts):
    if group!="voices":
        raise ValueError(group)
    r=Random(SALT)
    older=practice(Random(SALT+1))
    allowed=accept()
    known=set().union(*(reserved(k)[0] for k in ("chat","lessons","fiction")))
    def valid(visit):
        if not allowed(visit) or any(key(msg) in BLOCK for who,msg in visit if who=="user"):
            return False
        words=set(re.findall("[a-z]+"," ".join(t for _,t in visit).lower()))
        return not any(pair<=words for pair in PAIR)
    while True:
        p=r.random()
        if p<.29:
            batch=list(siblings(r))
        elif p<.40:
            batch=[("roles",v) for _,v,_,_ in quartet(r)]
        else:
            _,visit=next(older)
            batch=[("prior",visit)]
        sig=[signature(v) for _,v in batch]
        if len(set(sig))!=len(sig) or any(z in known for z in sig) or any(not valid(v) for _,v in batch):
            counts["excluded"]+=len(batch)
            continue
        known.update(sig)
        for label,v in batch:
            counts[label]+=1
            counts["multi"]+=len(v)>2
            counts["long"]+=len(v)>=10
            yield v


if __name__=="__main__":
    make("voices",3,Tokenizer.from_file(str(ROOT/"alphabet.json")),8000000,sampler=samples)
