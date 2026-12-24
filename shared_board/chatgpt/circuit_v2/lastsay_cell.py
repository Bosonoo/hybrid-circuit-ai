"""LASTSAY. Same decision circuit, different size of a lexical contact."""
from pathlib import Path
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import penrest_cell as core

KINDS=("piece","lower","word","bag","gru")
ALL=("paired",*KINDS)


def terms(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)*|[0-9]|[^a-z0-9\s]",text.lower())


def vocab(course):
    return sorted({v for s,y in course for v in terms(s)})


class Contacts:
    def __init__(self,mode,words,alphabet):
        assert mode in ALL
        assert words==sorted(set(words))and len(words)+9<=core.WIDTH
        self.lex={s:9+j for j,s in enumerate(words)}
        self.mode=mode
        self.old=alphabet

    def code(self,text):
        if self.mode in ("word","bag","gru"):
            return [self.lex.get(x,8)for x in terms(text)]
        if self.mode=="lower":text=text.lower()
        return [x+8 for x in self.old.encode(text).ids]


def make(i,arm):
    return core.make(i,"rc"if arm in ("paired","piece","lower","word")else arm)
