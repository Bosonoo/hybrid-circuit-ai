"""Opposing commands within one owner utterance. No authority to resolve."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import random
from itertools import product

import say_school as words


ORIGIN=15651623


def build():
    all_rows=words.build()
    allowed={w for q,k,*_ in all_rows["train"] if k in (1,2)
             for w in q.casefold().strip(".").replace(",","").split()}
    other={q.casefold() for rows in all_rows.values() for q,*_ in rows}
    pick=random.Random(ORIGIN)
    deck=[]
    used=set()
    for reverse in (False,True):
        for join in (" ",". "):
            options=[]
            for prefix,a,b in product(("","please ","okay, ","yes, please ","sure, "),
                                        words.YES,words.NO):
                x,y=(b,a) if reverse else (a,b)
                q=words.title(prefix+x+join+(words.title(y) if join==". " else y)+".")
                if len(q)>47 or q.casefold() in other or q in used:
                    continue
                tokens=q.casefold().replace(".","").replace(",","").split()
                assert set(tokens)<=allowed
                options.append(q)
                used.add(q)
            deck.extend(words.example(q,-1) for q in pick.sample(options,256))
    assert len(set(deck))==1024
    return deck


if __name__=="__main__":
    rows=build()
    print(len(rows),words.fingerprint(rows),rows[0][0],rows[513][0])
