"""Check every held language pattern against the actual practice texts."""
from pathlib import Path
import re
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stance_forms import YES,NO,PREFIX,DO,QUESTIONS
from stance_lessons import fit,lesson,words,REL


def patterns():
    templates=[]
    for act in DO:
        for q in (*NO[act],*YES[act],*(f+" "+DO[act] for f in PREFIX)):
            text=q.format(a="a"*12,b="b"*12,c="c"*12,e="e"*12)
            assert fit(text),text
            # Personal positives include repetitions from the speaker's curriculum.
            if act=="personal" and q in YES[act]:
                continue
            terms=("left of",)
            if act=="couple" and q in YES[act]:
                terms=tuple(f[0] for f in REL)
            for term in terms:
                templates.append(q.replace("left of",term))
    templates.extend(QUESTIONS)
    masks=set()
    for q in templates:
        line=" ".join(words(re.sub(r"[{][a-z][}]","blankterm",q)))
        masks.add(line.replace("blankterm","[a-z]+"))
    return sorted(masks)


def check():
    torch.set_num_threads(1)
    masks=patterns()
    rule=re.compile("(?:"+"|".join(masks)+")")
    for seed in (1,2,3):
        rows,_=lesson(seed)
        seen={" ".join(words(e.text)) for row in rows for e in row}
        matches=sorted(q for q in seen if rule.fullmatch(q))
        print(seed,len(masks),len(seen),len(matches),matches[:5],flush=True)
        assert not matches


if __name__=="__main__":
    check()
