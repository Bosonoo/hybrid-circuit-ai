from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import validityr_scores as m
import test_validity

if __name__=="__main__":
    test_validity.test()
    assert m.SEAL==m.lesson.seal() and len(m.lesson.contents())==1151
    assert len(m.lesson.prev.EVENTS)==7
    old=m.lesson.prev.decks()[0]
    new=m.lesson.decks()[0]
    assert old[384:]==new[384:] and list(zip(*old))[1]==list(zip(*new))[1]
    if "--public" in sys.argv:
        m.check()
    print("VALIDITYR fixtures passed")
