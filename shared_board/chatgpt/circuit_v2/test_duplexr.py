from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duplexr_run as d
from test_duplex import check


if __name__=="__main__":
    check()
    c=d.c
    assert c.check()==d.LOCK
    table=c.build("blind")
    assert len(table)==128 and len({t["owner"] for t in table})==128
    for x,y in zip(table[::2],table[1::2],strict=True):
        assert x["owner"]==y["page"] and x["page"]==y["owner"]
        assert x["asks"]==y["asks"] and x["targets"]==y["targets"][3:]+y["targets"][:3]
    assert len({c.stamp([x["targets"] for x in c.build(arm)]) for arm in c.FITS})==1
    print("DUPLEXR",d.LOCK,"exposure, common practice, paired swaps and held targets OK")
