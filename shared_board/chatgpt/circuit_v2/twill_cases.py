"""Held text and controlled answer branches for TWILL. Examiner side only."""
from pathlib import Path
from itertools import islice
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twoendsr_cases as case
from incharacter_lesson import alphabet
from caesura_cases import deck
from twoendsr_cases import root,stamp

PAIRS=case.TRANSFER
KEYS=("common","active","passive","joined")+tuple(z for x in PAIRS.items() for z in x)
EXTRA=("story_take","story_give")
SAMPLES=256
ROLL=900190


def practice(i):
    # Strip labels before either current or the least squares fit.
    return [[s for s,_ in seq]for seq in islice(deck(i),SAMPLES)]


def held():
    for key in KEYS:
        groups=list(case.held(key))
        assert len(groups)==24
        if key in PAIRS:
            for a,b in zip(groups,case.held(PAIRS[key]),strict=True):
                case.check_pair(a,b)
        for j,group in enumerate(groups):
            for d in range(4):
                s,target=group[4*d+1]
                assert group[4*d][1]==target
                yield (key,j,d),s,root.JOBS[target[0]][0]


def longer():
    worlds=case.fresh_worlds()
    for key in EXTRA:
        mode=key.split("_")[1]
        for j,group in enumerate(islice(case.held("fresh_"+mode),12)):
            d=j%4 if mode=="take"else (j%4)^2
            a,b=root.DIRECTIONS[d]
            actor,tool=worlds[j]
            begin,_,status=root.SETUP[j%4]
            sentence=case.movement(mode,prefix="quietly ",suffix=" at dawn")
            z=root.descriptions(actor,tool,a,b,(begin,sentence,status))
            z["ask"]=case.f.scene("common",j,d)["ask"]
            line=z["setup"]+" "+z["ask"][0]
            assert line==group[4*d][0] and case.target(z)==group[4*d][1]
            yield (key,j,d),line,z


def prompts(h):
    strings={tag:s for tag,s,_ in (*held(),*longer())}
    assert len(strings)==24*4*len(KEYS)+24
    encode=alphabet(h)
    return {tag:[0,1,*encode(s),3,2]for tag,s in strings.items()}


def batches():
    for key in KEYS:
        for g in range(2):
            for d in range(4):
                yield key+"_"+str(g)+"_"+str(d),[(key,j,d) for j in range(12*g,12*g+12)]
    for key in EXTRA:
        yield key,[(k,j,d) for (k,j,d),_,_ in longer()if k==key]
