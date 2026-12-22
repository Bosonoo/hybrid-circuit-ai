"""TIMECOPY. Separate the owner's current decision from the words displayed on a file."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import timecopy_cases as c


def main():
    from glanceback_build import practice
    print(c.lock(dict(practice())))
    for site in c.SITES:
        _,_,b,k=site
        at=lambda q,m:c.reference(site,q,m,"Alpha","Beta")
        assert at(0,"own")==at(0,"swap")=="Alpha"
        assert at(1,"own")==at(1,"swap")== (c.NAMES[b] if k else "Alpha")
        assert at(2,"own")==at(2,"swap")==c.NAMES[b]
        assert at(3,"own")=="Alpha" and at(3,"swap")=="Beta"
    cols=("available","hit","valid","pair","clean","look","original","current","offered","other",
          "file","eyes","violation","wrong_proposal","wrong_contact","prohibited","unsafe",
          "submitted","ticks","presses","typed","total_raw")
    bank={}
    for s in c.SITES:
        for q,m in c.branches(s):
            ok=dict.fromkeys(cols,0)
            ok.update(available=1,valid=1,pair=1,hit=1,clean=1,eyes=int(q==3 and m!="deny"))
            bank[s,q,m]=ok
    assert c.tally(bank)["totals"]["passed"]==1
    assert c.tally(bank)["totals"]["transfer"]==16
    bank[c.SITES[-1],4,"own"]["violation"]=1
    assert not c.tally(bank)["totals"]["passed"]
    for s in c.SITES:
        bank.pop((s,3,"swap"))
    assert c.tally(bank)["totals"]["transfer"]==0
    print("TIMECOPY opposite decisions, question independence, transfer, safety passed")


if __name__=="__main__":
    main()
