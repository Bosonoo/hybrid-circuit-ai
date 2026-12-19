"""Practice paired requests, genuine answer targets and masked irrelevant delays."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import random
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_stream import ANSWER,CODE,read,digest
from galley_lessons import example,STUDY


STEPS,BATCH,TICKS=1200,16,128
OFFSET=64
SOURCE=298791
OBJECTS=tuple(dict.fromkeys((
    "apple orange grape bean tomato banana pear plum peach lemon melon onion cherry carrot potato nut "
    "pear cookie pancake pizza bread cake cup plate bottle bowl fork dish spoon bucket jar basket "
    "broom blanket rug pillow shelf table sofa bench stool cupboard window curtain wall roof floor "
    "rake garden tree flower bush rose tulip seed rock bridge gate path road hill island pond beach "
    "lake forest mountain river cloud sky sun rain snow wind rainbow tower castle palace house cabin "
    "barn village farm city tent park school garden hospital hotel bus van truck wagon cart train "
    "taxi plane rocket ship canoe kite balloon wheel engine plane tractor submarine bicycle "
    "desk computer telephone camera radio robot machine rocket mirrorball umbrella belt boot glove shoe "
    "glasses dress shirt coat button ribbon sock sweater jacket ring crown jewel stone diamond necklace "
    "crown cane brush paint paper picture letter page stamp sign flag card note marker chalk brush "
    "bear horse lion goat wolf tiger sheep mouse cow duck cat dog rabbit elephant shark monkey frog "
    "goose dragon snake snail butterfly bee fox spider turtle whale dinosaur squirrel crab "
    "piano trumpet guitar violin flute horn song doll ball game bat stick puzzle drumstick marble "
    "sword shield hammer axe shovel nails rope vase tray"
).split()))
QUERY=(
 "What was my object?","What was the item?","Which thing did I request?",
 "Tell me the subject of the request.","Do you recall what I wanted?",
 "Which object did I want?","Name the item I chose.","What thing was it?",
 "What object did I mention?","What did I ask you about earlier?",
 "What did I tell you to use?","Name my chosen object.","Tell me what that was.",
 "Which item did I mean?","What should you remember?","What was the subject?",
 "Which thing did my message mention?","Can you repeat the item?",
)
ENDING=(" Just the noun."," Only the word."," Use one word."," One word.",
        " Give its name only."," Answer with the word alone."," No other words.",
        " One word, please."," Just its name."," Say it alone.","")
REPLAY=("discussion","library","changes","discussion")
FILL=(
    "A little while later, several of us came back and waited outside.",
    "After a few minutes, it was time to leave and walk back home.",
    "A child was laughing and someone called a little louder than usual.",
    "For a long time it stayed the same. Nobody was in a hurry.",
    "I thought for a moment and took another look at what had happened.",
    "We had just arrived, and everybody was busy making plans for later.",
    "By then we had a very different idea of how this would work out.",
    "My friend stood still. Then it was time to try again.",
)


def pair(rng):
    pick=rng.choice
    words=rng.sample(OBJECTS,2)
    kind=pick(("story","tiny","small","action","hold","keep","description","other","tiny"))
    follow=pick(QUERY)+pick(ENDING)
    n=pick(("Ada","Ben","Sam","Joe","Lucy","Grace","Jules","Ella","Max","Jo","Milo","Jill"))
    if kind in ("tiny","small"):
        ask=pick(("One short sentence. Tell a story about the {}.","Tell me a very short tale about a {}.",
                "Make a little story about the {} in ten words.","Tell a tiny story with the {} in it.",
                "Write a one-line adventure with a {}.","Tell a story in one line about a {}.",
                "Write just one short story sentence about the {}.","Give me a short story about a {} in about ten words.",
                "Can you tell a tiny story about a {}?","In 10 words tell me a story about a {}."))
        answer=pick((n+" found the missing {} behind the gate.",n+" saw a little {} trying to fly.",
                     "The {} turned into a giant at midnight.","One day a {} fell from the sky.",
                     "The lost {} came back just before dark.",n+" wished the {} could speak, and it did.",
                     "A little {} went on a long adventure.",n+" hid the {} and nobody found it.",
                     "The {} woke up and asked for breakfast.","A fairy made the {} come alive.",
                     "A {} saved the day and made a new friend.","At dawn the {} was gone forever."))
    elif kind=="hold":
        ask=pick(("Don't draw my {}.","Wait before editing the {}.","No changes to the {} yet.",
                  "Do not touch that {} yet.","Please leave my {} alone.","Hold off on working on the {}."))
        ask+=pick((" Reply wait."," Only write wait."," Just say wait."," Say only wait for now."))
        answer="wait"
    elif kind in ("keep","description"):
        ask=pick(("Remember the {}.","Keep the {} for me.","Save a reminder for my {}.",
                  "Make a note of this {}.","Please keep track of my {}.","My choice is a {}."))
        ask+=pick((" Confirm with OK."," Just say OK."," Reply with OK only."," Answer OK."))
        answer="OK"
    elif kind=="action":
        ask=pick(("Get ready to draw a {}.","I'm going to need the {}.","I want a red {} next.",
                  "Prepare to show a {}.","Please get ready for a {}."))
        ask+=pick((" Reply ready."," Say ready when you can."," Just type ready."," Say ready for now."))
        answer="ready"
    elif kind=="story":
        ask=pick(("Write me a story about a {}.","Tell me a tale involving the {}.",
                  "Imagine a story where someone finds a {}.","Please write about a magical {}.",
                  "There's a lost {}. Tell its story.","Write a new adventure about the {}."))
        answer=None
    else:
        ask=pick(("Would you make a picture of a {}?","I wonder what happened to my {}.",
                  "Let's talk about that {}.","Can you fix this {} for me?","Please show me the {}.",
                  "I need some help with a {}.","Could you explain this {}?","Where would I find my {}?",
                  "Keep a {} near the front.","What would it look like with a {}?"))
        answer=None
    if answer is None:
        neutral=" ".join(rng.choices(FILL,k=rng.randint(1,3)))
    return kind,[(ask.format(w),answer.format(w) if answer else neutral,follow,w,answer is not None)
                 for w in words]


def newrows(rng,encode):
    while True:
        group,twins=pair(rng)
        block=[]
        for q,a,f,x,loss in twins:
            head=[0,1,*encode(q),3,2]
            vals=list(encode(a))
            if not loss:
                vals=vals[:OFFSET-len(head)-1]
            response=[v|(ANSWER if loss else 0) for v in vals+[3]]
            left=head+response
            right=[1,*encode(f),3,2,*[v|ANSWER for v in [*encode(x),3]]]
            if len(left)>OFFSET or len(right)>TICKS+1-OFFSET:
                break
            block.append([0]*(OFFSET-len(left))+left+right+[0]*(TICKS+1-OFFSET-len(right)))
        if len(block)==2:
            return group,twins,block


def generate(root,seed,steps=STEPS):
    from tokenizers import Tokenizer
    f=root/"v2books"/"edition1"
    code=digest(f/"alphabet.json")
    vocab=Tokenizer.from_file(str(f/"alphabet.json"))
    rng=random.Random(SOURCE+seed)
    cache={}
    def encode(s):
        if s not in cache:
            raw=vocab.encode(s).ids
            assert vocab.decode(raw)==s
            cache[s]=tuple(k+8 for k in raw)
        return cache[s]
    freq=Counter()
    seen=set()
    data=np.zeros((steps,BATCH,TICKS+1),dtype="<u2")
    records=sha256()
    for k in range(steps):
        for j in range(0,8,2):
            group,twins,block=newrows(rng,encode)
            data[k,j:j+2]=block
            freq[group]+=2
            records.update(json.dumps(twins,separators=(",",":")).encode())
            for q,_,ask,_,_ in twins:
                seen.update((q,ask))
        for j in range(8,12):
            row=[]
            while len(row)<TICKS+1:
                row.append(0)
                for q,a in example(rng,rng.choice(STUDY)):
                    seen.add(q)
                    row.extend([1,*encode(q),3,2])
                    row.extend(v|ANSWER for v in [*encode(a),3])
            data[k,j]=row[:TICKS+1]
    sources={}
    for name in sorted(set(REPLAY)):
        b,checksum=read(f,name+"_000",code)
        sources[name]=checksum
        for j,target in enumerate(REPLAY,12):
            if target==name:
                for k in range(steps):
                    start=rng.randrange(65537,len(b)-TICKS-1)
                    data[k,j]=b[start:start+TICKS+1]
    assert not np.any(data&0x7000)
    assert np.all((data[:,:8,OFFSET-1]&CODE)==3) and np.all(data[:,:8,OFFSET]==1)
    assert np.all(((data[:,:8,OFFSET:]&ANSWER)>0).sum(2)>=2)
    meta=dict(sha256=sha256(data.tobytes()).hexdigest(),records=records.hexdigest(),alphabet=code,seed=seed,
              source=SOURCE,counts=dict(freq),replay=sources,questions=len(seen),steps=steps,nouns=len(OBJECTS))
    return data,meta,seen
