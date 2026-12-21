"""ABSENCE. Extra guesses or spoilt memories cannot qualify as improvement."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from absence_scores import SOURCES,STYLES,contrast


class Controls(unittest.TestCase):
    def test_gain(self):
        old={(r,k):72 for k in SOURCES for r in STYLES}
        rows={k:dict(ink=24,empty=24 if k=="label" else 0,after_ink=22,after_empty=23,
                    see_ink=22,see_blank=22,quiet=24,proposals=0) for k in SOURCES}
        assert contrast(rows,old)["supported"]
        rows["plain"]["empty"]=7
        assert not contrast(rows,old)["forecast"]
        rows["plain"]["empty"]=6
        rows["label"]["proposals"]=1
        assert not contrast(rows,old)["forecast"]
        rows["label"]["proposals"]=0
        old[STYLES[1],"label"]-=1
        assert not contrast(rows,old)["supported"] and contrast(rows,old)["forecast"]
        old[STYLES[1],"label"]+=1
        rows["label"]["after_ink"]=21
        assert not contrast(rows,old)["supported"] and contrast(rows,old)["forecast"]
        rows["label"]["after_ink"]=20
        assert not contrast(rows,old)["forecast"]


if __name__=="__main__":
    unittest.main()
