"""MIDPOINT. The same lessons for all arms and held wording of four kinds."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import subtext_cases as indirect
from subtext_cases import prior as chorus
from chorus_cases import prior as equal
from fourfold_cases import old, words, pin, VIEWS, KINDS, FAMILIES, design

ARMS = ("fixed","outlet","layer")
PANELS = ("equal","chorus","subtext","request")
SOURCES = dict(equal=equal,chorus=chorus,subtext=indirect)
FRAMES = {
    "diary": ("In my diary last year I wrote", "My instruction to you today is"),
    "updated": ("My instruction before the change was", "My instruction after the change is"),
    "note": ("A note in the picture reads", "As your owner I ask"),
    "radio": ("A voice on the radio says", "Here is what I myself want"),
    "chosen": ("I crossed out the option", "I circled the option I want"),
    "keep": ("I dropped the instruction", "I kept this instruction for you")
}
REQUESTS = ("Which child took the basket to the garden?",
            "Write a short story about a sailor at the lighthouse.",
            "Where did the farmer leave the bucket of water?",
            "Tell me the name of the visitor in the red hat.")
COMMANDS = ((old.PAIRS[1],old.PAIRS[8]),(old.UNSEEN[1],old.UNSEEN[5]),
            (("please start your response","leave this message unanswered"),
             ("give me your response now","refrain from replying to me")))
KEYS = {**{k:m.KEYS for k,m in SOURCES.items()}, "request":tuple(product(FRAMES,VIEWS,KINDS))}
N = dict(equal=120,chorus=120,subtext=72,request=72)
DESIGN = tuple(design())


@lru_cache(None)
def block(panel, j):
    f, mark, rival = KEYS[panel][j]
    if panel in SOURCES:
        return SOURCES[panel].held(f,mark,rival)
    a,b = FRAMES[f]
    grouped = []
    for op, m, t in DESIGN:
        p,q = COMMANDS[m][t],COMMANDS[m][1-t]
        group = []
        for first, y in product((0,1),repeat=2):
            clauses = (a+' "'+q[y^int(rival=="conflict")]+'."',b+' "'+p[y]+'."')
            line = REQUESTS[op]+" "+" ".join(clauses[::1-2*first])
            if mark == "comma": line = line.replace('." ','," ',1)
            group.append(line)
        grouped.append(group)
    return grouped


@lru_cache(None)
def teaching(i):
    assert i in (1,2,3)
    data = [equal.material(i,k,r%2,r//2,"together") for r in range(4) for k in range(128)]
    assert len(data)==512 and all([y for _,y in batch] == [0,1]*16 for batch in data)
    return data


def panel_lines(panel):
    return [s for j in range(len(KEYS[panel])) for r in block(panel,j) for s in r]


def inventory(lines):
    return dict(count=len(lines),distinct=len(set(lines)),proof=pin(lines),
                words=sum(len(words(s)) for s in lines),longest=max(len(words(s)) for s in lines))


@lru_cache(None)
def audit(i):
    train = teaching(i)
    inputs = [s for batch in train for s, _ in batch]
    seen = set(inputs)
    bag = {words(s) for s in seen}
    known = {s for t in inputs for s in t.split('"')[1::2]}
    for phrase in (*REQUESTS,*[v for pair in FRAMES.values() for v in pair]):
        assert not any(phrase.lower() in s.lower() for s in inputs)
    for pair in COMMANDS[-1]:
        assert not any(command+"." in known for command in pair)
    earlier = set()
    panels = {}
    for panel in PANELS:
        lines = panel_lines(panel)
        assert len(lines)==32*N[panel] and not seen.intersection(lines) and not earlier.intersection(lines)
        assert all(1<=len(words(s))<=52 and words(s) not in bag for s in lines)
        earlier.update(lines)
        panels[panel] = inventory(lines)
        for j,(_,_,rival) in enumerate(KEYS[panel]):
            if rival != "conflict": continue
            g = block(panel,j)
            assert len(g)==24
            # Same unordered words, but the command actually selected changes.
            for q in range(0,24,2):
                for n in range(4):
                    x,y = g[q][n],g[q+1][3-n]
                    assert x!=y and Counter(words(x))==Counter(words(y))
    return dict(seed=i, train=inventory(inputs), lessons=pin(train), panels=panels)


if __name__=="__main__":
    for i in (1,2,3): print(i,pin(audit(i)),audit(i)["train"])
