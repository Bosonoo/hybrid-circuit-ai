"""Constructed course, stale, recased and genuinely new strings."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import novelline_scores as n


def test():
    args=("Jo set the clock.", "Jo","baker","clock")
    for j,f in enumerate(n.RULES):
        text=f.format(n="Jo",j="baker",o="clock")
        got=n.novel(text.upper().strip("!.")+"?",*args)
        assert got["exact"] and got["known"] and got["pattern"]==got["form_id"]==j+1
        assert got["grams"]==got["shared"] and not got["unfamiliar"]
    assert n.novel(args[0],*args)["copy"]
    assert n.novel("Jo used the clock to signal an approaching ferry.",*args)["unfamiliar"]
    assert n.novel("Jo set the clock.",*args)["added"]==0
    assert not n.novel("",*args)["unfamiliar"]
    assert n.lex("It's almost ten.")==("it's","almost","ten")
    print("NOVELLINE frames, recasing, copy, empty and fresh checks OK")


if __name__=="__main__":
    test()
