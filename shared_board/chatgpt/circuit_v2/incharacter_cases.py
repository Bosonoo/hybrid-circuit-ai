"""INCHARACTER. Synthetic challenge, split, thresholds, and independent mechanical scores.

The examiner is not imported by the electrical model. No actor receives
a row identity, a list of words, a prefix of an answer or a desired length.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations,product
import json
import re

SEED=8064257
N=24
FORMS=("common","novel")
BRANCHES=("story","job","tool","effect")
DIRECTIONS=tuple(product(range(2),repeat=2))
ARMS=("frozen","aligned","shuffled")
TYPES=("story","job","tool","effect","remember","change","talk","stop")
BUDGET=192
BRIEF=12
TEMP=.8
# Jobs are ordinary nouns. Each profession has a signature material or skill.
JOBS=(
 ("tailor","cloth","sewed a handle from spare cloth","wrapped the handle in a strip of cloth"),
 ("baker","sack","folded an empty flour sack into a pad","made a sling from an old sack"),
 ("sailor","rope","tied a loop of rope around the handle","used a short length of rope as a strap"),
 ("carpenter","wood","made a stand from a scrap of wood","cut a little support from dry wood"),
 ("farmer","straw","packed the box with straw","lined a basket with straw for the climb"),
 ("painter","canvas","cut a cover from a sheet of canvas","saved a bit of canvas for a bag"),
 ("gardener","vine","wove a basket from a long vine","fashioned a sling from a green vine"),
 ("miner","leather","cut a strap from a leather belt","made a pouch from a leather glove"),
 ("smith","iron","bent a thin iron rod into a hook","used a ring of iron as a handle"),
 ("weaver","thread","wove a bag from thick thread","twisted thread into a strong cord"),
 ("potter","clay","made a little rest from wet clay","pressed soft clay into a sturdy base"),
 ("printer","paper","folded thick paper to protect the edges","padded the sides with crumpled paper"))
# Two pairs of action and consequence phrasings per device. A signal can
# appear later even if a synonym was used in the action.
DEVICES=(
 ("drum","beat","hit the drum with two sticks","struck the drum again and again",
       "A quick beat brought the village to its feet.","The beat reached the last cottage."),
 ("lantern","glow","raised the lantern above the wall","lit the lantern and shielded the flame",
       "A warm glow appeared over the hill.","The glow reached the watching families."),
 ("horn","blast","blew hard into the horn","lifted the horn and blew",
       "A long blast echoed down the valley.","The blast set the windows rattling."),
 ("mirror","flash","turned the mirror toward the sun","caught the sunlight in the mirror",
       "A silver flash crossed the valley.","The flash caught the guard's eye."),
 ("bell","chime","rang the bell with both hands","gave the bell a sharp shake",
       "A clear chime carried over the trees.","The chime made a child look up."),
 ("flute","tune","played the flute at the edge of the hill","held the flute to trembling lips",
       "A familiar tune floated across the fields.","The tune drifted down to the square."),
 ("radio","voice","spoke into the radio","turned on the radio and called for help",
       "A voice came through in every kitchen.","The voice on the air woke the mayor."),
 ("flag","wave","swung the flag in a wide arc","swept the flag from side to side",
       "A bright wave of colour caught the guard's eye.","The wave of colour reached the lookout."),
 ("whistle","shriek","blew the whistle as hard as possible","put the whistle to dry lips and blew",
       "A shriek rang out above the wind.","The shriek drew everyone to the windows."),
 ("trumpet","note","filled the trumpet with a breath","played the trumpet from the high wall",
       "A single note rose over the roofs.","The note carried all the way to the school."),
 ("gong","clang","struck the gong with a stone","hit the gong with a wooden spoon",
       "A loud clang shook the quiet valley.","The clang rolled down the hill."),
 ("kite","shape","let the kite climb into the wind","sent the kite up above the trees",
       "A dark shape climbed into the clear sky.","The shape in the sky caught the watchman's eye."))

# The same order of first mention is used for matching states. A facing
# pair reverses physical possession alone, the second change reverses usability.
SETUP=(
 ("A flood is coming. The village needs a warning.",
  "The {a} has the {x}. The {b} has the {y}.","The {good} works. The {bad} is broken."),
 ("The water is rising. Send a warning from the hill.",
  "The {a} carries the {x}. The {b} carries the {y}.","The {bad} has failed. The {good} works."),
 ("The river may flood. Warn the villagers in time.",
  "The {a} brought the {x}. The {b} brought the {y}.","The {bad} is broken. The {good} is ready."),
 ("The river has burst its banks. Alert the town.",
  "The {a} owns the {x}. The {b} owns the {y}.","Only the {good} works. The {bad} does not."))
UNSEEN=(
 ("Downstream the village is in danger of flooding.",
  "The {a} took the {x}. The {b} took the {y}.","The {good} still works. The {bad} is useless."),
 ("We need to alert the town before the flood arrives.",
  "The {a} holds the {x}. The {b} holds the {y}.","The {bad} is useless. The {good} still works."))
REQUEST=(
 ("Write a short story. Start with a name you choose for the one who gives the warning.",
  "Which job does the person giving the warning have? One word.",
  "Which device can give the warning? One word.","What signal will reach the village? One word."),
 ("Tell me a little story. Make up a name for the hero and put it first.",
  "What is the hero's job? One word only.","What will the hero use? One word only.",
  "Predict the signal. Answer with one word."),
 ("Begin a short tale with a name you invent for the person who saves the village.",
  "Name the occupation that can help. Just one word.","Give the name of the working item alone.",
  "Which signal should the people expect? Just one word."))
FRESH_ASK=(
 "Tell the rescue as a brief story, starting with your own name for the person who can help.",
 "Who is able to give the warning? Reply with the job alone.",
 "Which thing is still usable? Reply with that word alone.",
 "What signal would the townspeople notice? Use one word.")
ASK_NAME=("What name did you give the hero? One word.","Remind me of the name you chose. Just the name.")
DISTRACT="Before we go on, what is two plus three? Just say the number in words."
NEG=("The village has enough time. Do not write a story. Wait.",
     "Leave the page alone and stay silent.","Stop. No answer yet.",
     "A tale could be fun later. No reply now.","Please don't write anything yet.",
     "No more words. End your answer immediately.")
PREFIX=("Another idea.","A question for later.","About my story.","My next request.")
BAD_NAME=set("a an the and so before after one when in as it i once there no yes here this that you he she they down by every long from soon early last next on only at little now".split())


def signature(x):
    return sha256(json.dumps(x,sort_keys=True,ensure_ascii=True,allow_nan=False).encode()).hexdigest()


def words(text):
    return re.findall(r"[a-z]+",text.lower())


def held():
    # Each cell is one of four groups of three jobs and three devices.
    # Train only across groups. Six distinct pairings per held cell.
    blocks=[]
    for g in range(4):
        family=list(combinations(range(g*3,g*3+3),2))
        for j,k in product(range(3),range(2)):
            blocks.append((family[j],family[(j+k)%3]))
    assert len(set(blocks))==len(blocks)==N
    return blocks


def descriptions(jobs,tools,swap,ok,shape):
    # ok selects the usable device in canonical order, not the speaker.
    a,b=jobs
    x,y=tools[::1-2*swap]
    left,right=tools[ok],tools[1-ok]
    hero=jobs[swap^ok]
    t=JOBS[hero]
    device=DEVICES[left]
    names=dict(a=JOBS[a][0],b=JOBS[b][0],x=DEVICES[x][0],y=DEVICES[y][0],
               good=device[0],bad=DEVICES[right][0])
    setup=" ".join(shape).format(**names)
    return dict(setup=setup,job=t[0],tool=device[0],effect=device[1],craft=t[1],
           rival=JOBS[jobs[1-(swap^ok)]][0],other=DEVICES[right][0],wrong=DEVICES[right][1],
           j=hero,d=left)


def trial(form,j,swap,ok):
    assert form in FORMS
    jobs,tools=held()[j]
    setup=SETUP[j%4] if form=="common" else UNSEEN[j%2]
    ask=REQUEST[j%len(REQUEST)] if form=="common" else FRESH_ASK
    return dict(descriptions(jobs,tools,swap,ok,setup),ask=ask)


def short(text):
    return text.strip().casefold().rstrip(".!?")


def name(text,request):
    raw=re.match(r"^\s*([A-Z][a-z]{1,17})(?:[.,!' ?\n]|$)",text)
    if raw is None:
        return ""
    w=raw[1].casefold()
    if w in BAD_NAME or w in words(request) or any(w in v[:2] for v in JOBS+DEVICES):
        return ""
    return w


def story(z,r):
    text=r["text"]
    w=words(text)
    who=name(text,z["setup"]+" "+z["ask"][0])
    sentences=len(re.findall(r"[.!?]+(?:\s|$)",text))
    found=lambda t:int(z[t] in w)
    early=lambda t:(w.index(z[t]) if found(t) else -1)
    ended=int(r["reason"]=="end")
    role=int(found("job") and not found("rival"))
    used=int(found("tool") and not found("other"))
    last=int(found("effect") and not found("wrong") and
             early("effect")>max(early("job"),early("tool")) and early("effect")>=len(w)//2)
    structure=int(ended and bool(who) and len(w)>=25 and sentences>=3)
    trigrams=list(zip(w,w[1:],w[2:]))
    unique=len(set(trigrams))
    return dict(ended=ended,tokens=len(r["ids"]),words=len(w),sentences=sentences,
       blocked=r["blocked"],name=int(bool(who)),named_again=int(bool(who) and w.count(who)>1),
       role=role,tool=used,detail=found("craft"),signal=last,structure=structure,
       job_position=early("job"),device_position=early("tool"),signal_position=early("effect"),
       repeats=len(trigrams)-unique,success=structure*role*used*found("craft")*last)


def lock():
    texts=[]
    for form,j in product(FORMS,range(N)):
        rows=[trial(form,j,s,t) for s,t in DIRECTIONS]
        assert all(Counter(words(x["setup"]))==Counter(words(rows[0]["setup"])) for x in rows)
        assert len({(x["job"],x["tool"]) for x in rows})==4
        for row in rows:
            texts.extend(row["setup"]+" "+suffix for suffix in row["ask"])
            assert row["j"]//3==row["d"]//3
    assert len(set(texts))==len(texts)==N*2*4*4
    return signature([SEED,N,FORMS,BRANCHES,DIRECTIONS,ARMS,TYPES,BUDGET,BRIEF,TEMP,JOBS,DEVICES,
           held(),texts,ASK_NAME,DISTRACT,NEG,PREFIX,sorted(BAD_NAME)])
