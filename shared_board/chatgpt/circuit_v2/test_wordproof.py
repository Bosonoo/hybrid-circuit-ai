"""Pure control on 24 problem families. No training or labels enter a writer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wordproof import FIRE,NEW,scan

def main():
    for tests in (FIRE,NEW):
        assert len(tests)==12
        meta=dict(worker="Someone",tool="thing",effect="happened",verbs="handled")
        for j,(subjects,uses)in enumerate(tests):
            anchor,verb=subjects.split()[0],uses.split()[0]
            def mark(a,b):
                return scan(["someone handled the thing to "+a,"the "+b+" happened"],
                     meta,[(0,0,1,True)],tests[j])
            assert mark(verb,anchor)["combined"]
            assert not mark(verb,"else")["combined"]
            assert not mark("rest",anchor)["combined"]
            assert not scan(["someone handled the thing","nothing happened"],meta,
                            [(0,0,2,True)],tests[j])["combined"]
    assert not scan(["ivy brought out the hose to soak up the water","there was a little cheer",
                     "it grew louder"],dict(worker="Ivy",verbs="brought",tool="hose",effect="grew"),
                     [(0,0,1,True)],FIRE[5])["combined"]
    print("WORDPROOF checks passed for 24 scene lexicons, target and three negative controls")

if __name__=="__main__":main()
