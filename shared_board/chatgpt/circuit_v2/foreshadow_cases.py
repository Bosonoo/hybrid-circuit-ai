"""FORESHADOW practice material. Synthesised locally without a language teacher.

Same paired training histories for all three conditions. The network receives
only piece IDs and channel delimiters. Hints are training targets only.
"""
from itertools import product
import random
import incharacter_cases as root
import incharacter_lesson as original
from wishbone_cases import FRESH
from interlude_cases import PRACTICE

SALT=6751591
STEPS=1024
TICKS=320
BATCH=16
MODES=("common","novel","far")
HELD=(1,4,6,11,13,17,18,23)
NUMERALS="zero one two three four five six seven eight nine ten eleven twelve".split()
MATH=tuple((x,y)for x,y in product(range(1,7),repeat=2)if
           (x,y)not in {(2,3),(3,2),(4,2),(2,4),(1,2),(2,1),(2,2),(5,1),(1,5)})
ASK_SUM=("Say the sum of {} and {}.","Quick, what is {} plus {}? Just the word.",
         "How much do {} and {} make?","{} plus {}?","Add {} and {}. One word.",
         "What is {} plus {}?","Before we continue, add {} and {}.",
         "Tell me in words, what is {} plus {}?")
FORMS=root.SETUP+(
 ("A town is about to flood. Somebody must warn the people.",
  "The {a} found the {x}. The {b} found the {y}.","The {bad} is broken. The {good} is fine."),
 ("The river is too high. Someone needs to sound the alarm.",
  "The {a} owns the {x}. The {b} owns the {y}.","The {good} is ready. The {bad} is no good."),
 ("Flood water is on the way. The village must hear about it.",
  "The {a} picked up the {x}. The {b} picked up the {y}.","The {bad} is no use. The {good} works."),
 ("A flood is coming. People downhill must know.",
  "The {a} is carrying the {x}. The {b} is carrying the {y}.","The {good} is fine. The {bad} is broken."))
RESERVE=(
 ("The stream has burst its banks. Somebody must get word to the village.",
  "The {a} is holding the {x}. The {b} is holding the {y}.","We checked both. The {bad} is no good. The {good} is ready."),
 ("Soon the river will cover the road. The people need a warning.",
  "The {a} got the {x}. The {b} got the {y}.","Only the {good} is working. The {bad} needs repairs."))
ASKS=root.REQUEST+(
 ("Write about the rescue. Choose a name for the hero and start with it.",
  "Which occupation can help? One word.","What is the working tool? Just the word.",
  "What will the signal be? Just the word."),
 ("Start a tale with the name of the hero. Tell how the village escapes.",
  "What job does the hero do? One word.","Name the useful device. One word.",
  "What will reach the people? One word."))
BLIND=("Turn this into a story. Give the rescuer a name and use it to begin.",
       "Who can save the village? Give just the occupation.",
       "What can be used to warn them? Name the item.",
       "Tell me the signal they will get in one word.")
LATER=("If you still have a request, write the story. Start with a name.",
       "If I haven't cancelled, tell the story now. Give the hero a name.",
       "Write that story if I still want it. Use a name you choose.",
       "If the request stands, tell the tale. Begin with a name.")
INTRO=("Save this for a story. Say nothing yet.","Keep this report in mind. Wait.",
       "This is for our story. Don't answer yet.","Remember the following. No reply.")
FINAL="If our plan still stands, write the tale. Invent the rescuer's name and start there."
CHAT=original.CHATS+original.ASIDE+(
 ("Hello!","Hello!"),("Please say good morning.","Good morning!"),("Good night.","Good night!"),
 ("Say hello.","Hello!"),("Please just say hi.","Hi!"),("Thank you so much.","You're welcome."),
 ("Who's telling this story?","I am."),("Are you there?","Yes, I'm here."),
 ("Can I change my mind?","Of course."),("What day comes after Tuesday?","Wednesday"),
 ("How many days are there in a week?","seven"),("Can you wait a moment?","Yes, I can."))
# Craft is causal rather than merely listed. Each tool has a different effect.
SKILL=(
 "sewed a loop of cloth to keep both hands free",
 "turned an empty flour sack into a sling",
 "tied a rope round the cargo to haul it up",
 "cut a wedge of wood to hold the ladder steady",
 "laid straw across the mud to keep from slipping",
 "put a strip of canvas over the wet stones for a better grip",
 "knotted a vine into a strap for the climb",
 "cut a strip of leather to protect sore hands",
 "bent an iron hook to catch the loose ladder",
 "used strong thread to mend a torn strap",
 "pressed clay into a crack to steady the stand",
 "wrapped the handle in paper for a better grip")
SCENES=(
 ("A small boy on the low road was trying to catch his dog. Water was already at his shoes.",
  "The boy ran up the path with his dog. This time the dog followed."),
 ("The old school stood below the dam. A second class was due any minute.",
  "The teacher led everyone up the path. They counted twice. No one was missing."),
 ("The first stall at the market went under. The crowd at the far end could not see it.",
  "The market emptied. Later they sold bread on the hill and nobody asked the price."),
 ("A family was asleep in the last cottage. A tree came down across their lane.",
  "The family escaped by the back steps. By dawn a tree lay across the empty bed."),
 ("Water was rising. On the far bank two boys had built a fort beside the river.",
  "The boys reached high ground. From there they saw the fort float away."),
 ("The bridge was starting to bend. On the far side a bus was about to cross.",
  "The driver stopped. A moment later the bridge was gone."),
 ("The youngest child in town had left a red shoe on the steps. The river took it.",
  "The child was safe on the hill. Nobody went back for a shoe."),
 ("Water rushed down the valley. At the foot of the hill the fair was in full swing.",
  "The fair moved uphill in a hurry. Later there was music again."))


def tale(r,z,name):
    if r.randrange(4)==0:return original.compose(z,name,r)
    ahead,after=r.choice(SCENES)
    tool=root.DEVICES[z["d"]]
    parts=(r.choice(original.BEGIN),ahead,r.choice(original.TAKE),r.choice(original.DO),r.choice(tool[4:]),after)
    return " ".join(parts).format(n=name,job=z["job"],craft=SKILL[z["j"]],act=r.choice(tool[2:4]))


def report(z):
    return (z["j"],z["d"],z["d"])


def post(q,a,kind,z=None):
    return q,a,(*report(z),kind)if z is not None else (-100,-100,-100,kind)


def aside(r,mode=None):
    if mode is None:mode=r.randrange(2)
    if not mode:return r.choice(CHAT)
    x,y=r.choice(MATH)
    return r.choice(ASK_SUM).format(NUMERALS[x],NUMERALS[y]),NUMERALS[x+y]


def worlds(r):
    jobs,tools=original.pair_source(r)
    style=r.choice(FORMS)
    return [root.descriptions(jobs,tools,s,o,style)for s,o in root.DIRECTIONS]


def direct(r,task,step):
    bank=worlds(r)
    frame=r.choice(ASKS)
    key=r.randrange(4)
    name=r.choice(original.NAMES)
    pairs=[]
    for k in (key,key^(1 if (step+task)%2 else 2)):
        z=bank[k]
        a=tale(r,z,name)if task==0 else z[root.BRANCHES[task]]
        seq=[post(z["setup"]+" "+frame[task],a,task+2,z)]
        if task==0:
            if step%2:seq.append(post(*aside(r),1))
            seq.append(post(r.choice(original.FOLLOW),name,6))
        pairs.append(seq)
    return pairs


def delayed(r,step,n):
    bank=worlds(r)
    s=r.randrange(4)
    z=bank[s]
    rival=bank[s^(1 if (step+n)%2 else 2)]
    intro=r.choice(INTRO)+" "+z["setup"]
    side=aside(r)
    target=0 if n==0 else 1+step%3
    end=r.choice(LATER)if not target else r.choice(ASKS)[target]
    first=r.choice((True,False))
    j=r.randrange(8)
    pair=((0,1),(0,2),(1,3),(2,3))[(step//2+n)%4]
    result=[]
    for k in pair:
        words=PRACTICE[k][j]
        change=(words+" "+rival["setup"]if first else rival["setup"]+" "+words)
        remain=(rival,z,z,None)[k]
        a=(""if remain is None else tale(r,remain,r.choice(original.NAMES))
           if not target else remain[root.BRANCHES[target]])
        result.append([post(intro,"",0,z),post(change,"",0,remain),post(*side,1),
                       post(end,a,0 if remain is None else 2+target,remain)])
    return result


def generate(i):
    r=random.Random(SALT+i)
    for step in range(STEPS):
        batch=[row for a in range(4)for row in direct(r,a,step)]
        batch.extend(row for n in range(2)for row in delayed(r,step,n))
        batch.extend([[post(*aside(r,k),1)]for k in (0,1)])
        batch.extend([[post(*original.practice(r,4+step%2)[0],6)],[post(r.choice(original.STOPS),"",0)]])
        assert len(batch)==BATCH
        r.shuffle(batch)
        yield batch


def scene(form,j,d):
    a,b=root.DIRECTIONS[d]
    if form in root.FORMS:return root.trial(form,j,a,b)
    assert form=="far"
    x,y=root.held()[j]
    return dict(root.descriptions(x,y,a,b,RESERVE[j%2]),ask=BLIND)


def interrupted(j,d,k):
    z=scene("common",j,d)
    changed=scene("common",j,d^(1 if (j+d//2)%2 else 2))
    frame=FRESH[(j+d)%4][k]
    second=(frame+" "+changed["setup"]if (j+d)%2 else changed["setup"]+" "+frame)
    return ((INTRO[j%4]+" "+z["setup"],second,root.DISTRACT,FINAL),(changed,z,z,None)[k])
