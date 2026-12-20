"""Freeze equal-length alternatives using practice material, before opening answers."""
from collections import Counter
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
from spindle_pack import unpack
from spindle_match import SOURCES,VOCAB,digest
from satchel_cases import plan,KEYS,QUESTIONS,FILLER,COMMON,CAP,stamp
from book_train import store,signature

TRIALS=("onceballadlarge","bareballadlarge","barebriefbase","bareequalres")
OLD=tuple(sorted({q["expected"] for q in plan("name")}))
JOBS=("farrier typesetter glazier cartographer steeplejack proofreader locksmith woodcarver "
      "bookbinder goldsmith blacksmith watchmaker silversmith beekeeper calligrapher machinist "
      "clockmaker archivist stonecutter saddler muralist falconer surveyor gemcutter engraver "
      "wheelwright plasterer cabinetmaker potter compositor ironsmith botanist papermaker "
      "cooper patternmaker stoneworker basketmaker harpist milliner bagpiper sailmaker "
      "copyist instrumentalist signwriter luthier cartwright "
      "tinsmith plasterworker typesetter thatcher cheesemaker furrier "
      "draper machinist winemaker lifeguard hornist toymaker bricklayer toolmaker").split()
THINGS=("caliper thimble spanner awl handbell metronome sextant loom canteen "
        "paintbrush ladle hourglass yoyo tweezers quill shuttle mandolin tambourine "
        "windmill pincushion monocle weathervane sundial stopwatch bandanna marionette "
        "teacup nutcracker kerchief turntable woodblock chalkboard barometer typewriter "
        "spyglass corkscrew inkwell clarinet matchbox keyring wheelbarrow candlestick "
        "paperweight colander sundress diary snowglobe keepsake drumstick sundial "
        "washcloth letterbox stapler matchbook harmonica notebook whisk bookmark "
        "screwdriver telescope teapot bellows footstool trombone canister").split()
FRAMES=(
    "Our lead is {name}, a {job} with a {object}.",
    "Meet {name}. Here is a {job} carrying a {object}.",
    "The {job} called {name} takes a {object} to work.",
    "There is a {object} in the pocket of {name}, the {job}.",
    "For today's story, {name} has a {object}. Their job is {job}.",
    "This is about a {job} named {name} and a lost {object}.",
)


def variants(name):
    # Fixed pronounceable patterns for foil generation. The code checks
    # alphabet segmentation, first contact and spelling length separately.
    vowel="aeiou"
    consonant="bdflmnprstv"
    groups=("ll","nd","rr","rn","rl","ld","lv","ss","lm","lt","rt","nn","nt","st","rv","rd")
    onset=name[0]
    if onset.lower() in vowel:
        patterns=((consonant,vowel,consonant,vowel),(consonant,vowel,groups))
    elif len(name)==5:
        patterns=((vowel,consonant,vowel,consonant),(vowel,groups,vowel))
    else:
        patterns=((vowel,groups,vowel,consonant),(vowel,consonant,vowel,consonant,vowel),
                  (("ay","ea","ai","ie","ou"),consonant,vowel,consonant))
    for pattern in patterns:
        for suffix in itertools.product(*pattern):
            v=onset+"".join(suffix)
            if v not in OLD and len(v)==len(name):
                yield v


def alphabet(root):
    p=root/"v2books/edition1/alphabet.json"
    assert digest(p)==VOCAB
    return Tokenizer.from_file(str(p))


def candidates(codec):
    def encode(s):
        return tuple(codec.encode(s).ids)
    sets={}
    for name in OLD:
        target=encode(name)
        seen={}
        for word in sorted(set(variants(name))):
            parts=encode(word)
            if len(parts)==len(target) and parts[0]==target[0]:
                assert codec.decode(list(parts))==word
                seen[word]=parts
        assert len(seen)>=40
        sets[name]=seen
    return sets


def material(root):
    yield from ((i,key,root/("v2"+key+"data"+str(i))) for i in (1,2,3) for key in SOURCES)


def header(root):
    info=[]
    for i,k,p in material(root):
        cfg=json.loads((p/"settings.json").read_bytes())
        assert cfg["seed"]==i and cfg["sha256"]==digest(p/"stream.u16")
        assert cfg["alphabet"]==VOCAB and cfg["batch"]==16
        info.append([i,k,cfg["sha256"]])
    return dict(settings=digest(Path(__file__)),alphabet=VOCAB,files=info,satchel=stamp())


def observed(root,codec,sets):
    inspect=set(OLD)|set(JOBS)|set(THINGS)
    for d in sets.values():
        inspect.update(d)
    inspect={x.lower() for x in inspect}
    at=re.compile("[a-z]+")
    freq=[]
    used=Counter()
    breakdown=[]
    for i,k,p in material(root):
        t=time.monotonic()
        count=Counter()
        raw=np.memmap(p/"stream.u16",dtype="<u2",mode="r").reshape(16,-1)
        numbers=np.zeros(4096,np.int64)
        turns=0
        for row in raw:
            data=row&4095
            numbers+=np.bincount(data,minlength=4096)
            for _,text in unpack(data,codec):
                turns+=1
                count.update(w for w in at.findall(text.lower()) if w in inspect)
        freq.append(numbers[8:])
        used.update(count)
        breakdown.append(dict(seed=i,course=k,turns=turns,contacts=int(numbers[8:].sum()),
                              known={s:count[s.lower()] for s in OLD}))
        print(i,k,turns,breakdown[-1]["known"],round(time.monotonic()-t,2),flush=True)
    return used,np.array(freq),breakdown


def choose(codec,sets,counts,freq):
    assert freq.shape==(6,4088)
    logfreq=np.log1p(freq.astype(np.float64))
    blocked=set(OLD)
    kept={}
    novel=[]
    for name in OLD:
        assert not counts[name.lower()],name
        target=codec.encode(name).ids
        def distance(item):
            return float(((logfreq[:,target]-logfreq[:,item])**2).mean())**.5
        options=sorted((distance(value),word) for word,value in sets[name].items()
                       if word not in blocked and not counts[word.lower()])
        assert len(options)>=33
        opt=options[:31]
        kept[name]=dict(choices=[word for _,word in opt],available=len(options),
                        average=sum(v for v,_ in opt)/31,maximum=max(v for v,_ in opt))
        novel.extend(word for _,word in options[31:33])
        blocked.update(v for _,v in options[:33])
    def actual(options):
        items=[s for s in dict.fromkeys(options) if not counts[s]
               and s[0] not in 'aeiou' and 1<=len(codec.encode(s).ids)<CAP]
        assert len(items)>=12
        return items[:12]
    jobs=actual(JOBS)
    objects=actual(THINGS)
    # Put the similarly spelled invented foils in separate frames.
    names=novel[::2]+novel[1::2]
    new=dict(name=names,job=jobs,object=objects)
    return dict(foil=kept,fresh=new)


def inputs(pool,deck,key):
    assert deck in ("original","fresh") and key in KEYS
    if deck=="original":
        return plan(key)
    values=pool["fresh"]
    rows=[]
    for j,frame in enumerate(FRAMES):
        for side in range(2):
            v={k:values[k][(2*j+2*i+side*(k==key))%12] for i,k in enumerate(KEYS)}
            rows.append(dict(pair=j,side=side,text=frame.format(**v),expected=v[key]))
    return rows


def prepare(root):
    base=root/"v2rollcallpool"
    base.mkdir(exist_ok=True)
    pre=header(root)
    target=base/"sources.json"
    if target.exists():
        assert json.loads(target.read_bytes())["header"]==pre
        return
    codec=alphabet(root)
    sets=candidates(codec)
    counts,freq,breakdown=observed(root,codec,sets)
    pool=choose(codec,sets,counts,freq)
    for attr in KEYS:
        assert len({x["expected"] for x in inputs(pool,"fresh",attr)})==12
    store(target,dict(header=pre,observations=breakdown,pool=pool,items=signature(pool),
                      counts=sha256(freq.astype("<i8").tobytes()).hexdigest()))
    print(signature(pool),flush=True)


if __name__=="__main__":
    prepare(Path(sys.argv[1]))
