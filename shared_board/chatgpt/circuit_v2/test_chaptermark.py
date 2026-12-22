"""Adversarial synthetic collisions and word-position checks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chaptermark_cases as t


def tests():
    def try_pair(a,b,skip=(),spec=t.SIZES[1]):
        prefix="note "*30
        return t.candidates([prefix+a,prefix+b],set(skip),spec)
    z=try_pair("My green turtle.","My green valley.")
    assert len(z)==1 and z[0]["positions"]==[32,32] and z[0]["cue"]=="my green"
    assert z[0]["targets"]==["turtle","valley"]
    assert not try_pair("My green turtle. My green","My green valley.")
    assert not try_pair("My green turtle.","My green turtle.")
    assert not try_pair("My green turtle.","My green, valley.")
    assert not try_pair("My green turtle.","My green Valley.")
    assert not try_pair("My green turtle.","My green valley.",["turtle"])
    assert not try_pair("My green turtle.","My green valley's")
    assert not try_pair("My green turtle.","My green eel.")
    assert try_pair("My green turtle.","My green eel.",spec=t.SIZES[3])
    assert not t.candidates(["My green turtle.","My green valley."],set(),t.SIZES[1])
    from chaptermark_run import LOCK
    assert t.seal()==LOCK
    print("CHAPTERMARK checks passed",LOCK)


if __name__=="__main__":
    tests()
