"""VERSO. One lesson in selecting roles. Only the practice spelling enters the loss."""
from pathlib import Path
import sys
import random
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from scriptorium_cases import signature,EXTRA
from foreleaf_cases import prompts as actual
from recto_cases import ROLES,SPLIT,lock as previous
from inset_cases import COUNT,BATCH,STEPS

SEED=304155
MODES=("real","swapped")
NAMES=("Amy Lucy George Ted Tim Rose Ben Alice June Will Pat Quinn Dolly Gus Elijah Tom "
       "Beth Scott Ann Sam Asha Judy Ted Sarah Joey Julie Tom Ash Luke Owen Theo Mark Lily "
       "Alf Rita Felix Nina May Max Jack Ian Nick Mary Ruth Emma Eric Tess Dan Dora Dave Finn "
       "Mila Gus Ned Anna Robin Nora Jake James Alan Kira Kate Bob Sid Bea Ivy Gina Dom Bo").split()
JOBS=("baker tailor cook teacher artist painter sailor farmer florist singer doctor smith writer "
      "guard driver dancer judge potter diver pilot mechanic lawyer captain nurse actor fiddler "
      "fireman builder merchant porter gardener weaver butcher soldier miner keeper jester").split()
ITEMS=("bell stone pearl flower brush apple key button boat notebook book candle hat ball clock ring "
       "kite cup vase badge shell toy letter shoe mask bag drum flute glass feather scarf jug violin "
       "pencil token bicycle wheel umbrella pebble rope map").split()
# Name, job and item are permuted in position. No role can be recovered
# reliably from the printed ordinal alone.
LAYOUT=(
 "{n} was a {j} with a {o}.",
 "{n}, a {j}, found a {o}.",
 "{n} worked as a {j}. The {o} was a gift.",
 "{n} the {j} found a {o} on the way home.",
 "{n} was a little {j} who owned a {o}.",
 "{n} was the {j}. One day {n} found a {o}.",
 "{n} had a {o} and worked as a {j}.",
 "{n} found a {o}. {n} was a {j}.",
 "{n} picked up a {o} on the way to work as a {j}.",
 "{n} carried a {o} every day. The friendly {j} was happy.",
 "{n} held the {o} and dreamed of being a {j}.",
 "{n} owned a {o}. The {j} wanted to bring it home.",
 "The {j} was called {n}. One day {n} found a {o}.",
 "The {j} with the {o} was named {n}.",
 "One day a {j} named {n} found a {o}.",
 "There was a {j} called {n} who owned a {o}.",
 "A {o} was on the ground. A {j} named {n} saw it.",
 "The {o} belonged to {n}, a {j}.",
 "One day {n} lost a {o}. It was the favourite thing of the {j}.",
 "A {o} was in the hands of {n}, the {j}.",
 "{n} was a {j}. {n} had a {o}.",
 "{n} was the name of a {j} who carried a {o}.",
 "{n} saw a {o}. This was a surprise to the {j}.",
 "{n} liked the {o}. The {j} was going home.")
OPEN=("After breakfast, ","At the market, ","Today ","Yesterday, ","Long ago, ","Once upon a time, ")
ASK={
 "name":("Which name did you pick?","What name did the writer give the hero? Just the name.",
          "Tell me who began the story. Name only.","What was the character called? One name.",
          "What is the name in the story?","Please give me the character's name by itself.",
          "What was your chosen name? Only that word.","Name your main character."),
 "job":("Which job did you give the hero?","What is the job in my request?",
        "Tell me what job the character has. Just the job.","What was the occupation? One word.",
        "In one word, what job did I ask for?","What was the job of that character?",
        "What was the person's job title?","The job by itself, please."),
 "object":("Which item did you give the hero?","What is the item in my request?",
        "Tell me what object the character has. Just the object.","What was the item? One word.",
        "In one word, what object did I ask for?","What was the item of that character?",
        "What object was in the request?","The item by itself, please."),
 "line":("Write one more sentence starting with the name.","Continue with the name first.",
        "Carry on with your tale. Start with your chosen name.","Give me a new sentence beginning with the character's name.",
        "Please continue the story about this person.","Add a line. Put your chosen name at the beginning.",
        "Start a sentence with the name of your hero.","Begin your next line with the name.")}
# Exchange two invented nouns. Neither has a practice identity as a job or object.
SCENES=(
 "{n} was a {j} who held the {o}.",
 "The {o} was with {n}, a {j}.",
 "{n}, the {j}, carried the {o}.",
 "{n} held a {o} and worked as the {j}.",
 "A {j} called {n} saw the {o}.",
 "One morning {n} picked up the {o}. The {j} smiled.")
NEW={
 "job":("Tell me the character's job. One word, please.","What job is given in this story?",
        "What occupation did the character have?","Just give me the job title."),
 "object":("Tell me the character's item. One word, please.","What item is given in this story?",
        "What object did the character have?","Just give me the item."),
 "name":("Which name belongs to this person?","Who is in this tale? Name only.",
        "May I have the name from that line?","Just give me the character's name."),
 "line":("Give me another line. Start with that name.","Use the character's name to start another sentence.",
        "Continue and use the main name first.","One more sentence please, starting with the character's name.")}


def item(r,n,j,o,frame,head):
    ending=r.choice((""," It was getting dark."," A friend called out."," Everything was quiet."))
    s=head+frame.format(n=n,j=j,o=o)+ending
    s=re.sub(r"\b(a|A) (?=[aeiou])",r"\1n ",s)
    assert len(s)<=288 and len(re.findall("[A-Za-z]+",s))<=32
    return dict(page=s,name=n,job=j,object=o,line=n)


def practice():
    r=random.Random(SEED)
    cases=[]
    for ix in range(COUNT//8):
        chosen=[r.sample(names,2) for names in (setlist(NAMES),JOBS,ITEMS)]
        frame=LAYOUT[ix%len(LAYOUT)]
        head=r.choice(OPEN) if r.randrange(4)==0 else ""
        stories=[item(r,n,j,o,frame,head) for n,j,o in zip(*chosen,strict=True)]
        for pos,what in enumerate(ROLES):
            blank=(ix+pos*9)%16==0
            prompt=r.choice(ASK[what])
            for story in stories:
                cases.append(dict(query=prompt,kind=what,page=story["page"],blank=blank,
                      target="" if blank else story[what],release=what=="line" and not blank))
    assert len(cases)==COUNT
    return cases


def setlist(names):
    return list(dict.fromkeys(names))


def challenge():
    r=random.Random(SEED+1)
    def newword(capital=False):
        z="".join(r.choice("aeiou" if i%2 else "bdflmntprsv") for i in range(5))
        return z.title() if capital else z
    used=set(w.lower() for w in [*NAMES,*JOBS,*ITEMS,*sum(EXTRA,())])
    def novel(capital=False):
        while True:
            value=newword(capital)
            if value.lower() not in used:
                used.add(value.lower())
                return value
    out=[]
    for j in range(24):
        frame=SCENES[j%6]
        who=novel(True)
        a,b=novel(),novel()
        for side in range(2):
            x,y=(b,a) if side else (a,b)
            out.append(dict(j=j,side=side,page=frame.format(n=who,j=x,o=y),name=who,line=who,job=x,object=y,
                       questions={k:NEW[k][(j//6+j%6)%4] for k in ROLES}))
    return out


def lock():
    train,suite=practice(),challenge()
    assert COUNT==4096 and STEPS==768 and BATCH==64
    seen=set(s["query"] for s in train)
    test=set(v for p in SPLIT for v in actual(p).values())
    assert not seen.intersection(test|set(sum(NEW.values(),())))
    assert set(ASK)==set(NEW)==set(ROLES)
    assert not set(JOBS+ITEMS).intersection(sum(EXTRA,()))
    assert all(s["page"]!=train[j^1]["page"] and s["query"]==train[j^1]["query"] and
               (s["blank"] or s["target"]!=train[j^1]["target"]) for j,s in enumerate(train))
    return signature([previous(),SEED,MODES,COUNT,BATCH,STEPS,train,suite,[16,8,8,4,4,1]])


def diagnostic(rows):
    assert len(rows)==192
    groups={(x["j"],x["side"],x["what"]):x for x in rows}
    assert len(groups)==192
    def count(keys,field):
        return sum(all(groups[j,d,k][field] for d in range(2) for k in keys) for j in range(24))
    return dict(decks=count(("job","object"),"spelling"),winners=count(("job","object"),"strongest"),
            trust=count(("job","object"),"reader_on"),names=count(("name",),"spelling"),
            complete=count(ROLES,"spelling"),fired=sum(x["reader_on"] for x in rows),
            exact=sum(x["spelling"] for x in rows))


def decision(lab,scores,matched):
    by={(x["kind"],x["path"],x["what"]):x for x in scores}
    get=lambda m,p,w:by[m,p,w]["correct"]
    gap={w:get("real","own",w)-max(get(k,"own",w) for k in ("old","swapped"))
                        for w in ("job","object")}
    regress=max(get("old","own",q)-get("real","own",q) for q in ("name","line"))
    decent=min(get("real","chosen",w)-get("old","direct",w) for w in ("job","object"))
    elected=get("real","chosen","all")-get("old","chosen","all")
    loss=by["real","chosen","all"]["lost"]
    large=lab["real"]["decks"]
    diff=large-lab["swapped"]["decks"]
    gate=large>=16 and diff>=8 and min(gap.values())>=8 and regress<=4 and elected>=4
    return dict(min_net=decent,chosen=elected,job_gain=gap["job"],item_gain=gap["object"],
          paid_loss=regress,strict_lost=loss,paired=large,extra=diff,equal=matched,
          passed=int(gate and decent>=0 and loss<=1 and matched==192))
