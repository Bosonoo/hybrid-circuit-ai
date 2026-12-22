"""Unit checks, incomplete histories and deliberate swap changes for the public recount."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reread_audit import compare,check,public,MODES


def test():
    assert not sys.flags.optimize
    rows=[dict(j=0,draw=0,variant=0,change=1,role="original",mode=mode,
               begin="held",seen="observed",prefix="tape",extra=1,required=0,
               clean=int(mode=="own"),eyes=int(mode!="deny"),other=int(mode=="swap"),
               valid=1,pair=1,violation=0) for mode in MODES]
    def one(s):
        return compare(check(s),(0,0,0,1),"original")
    r=one(rows)
    assert r["repaired"]==r["donor_repair"]==r["voluntary_repair"]==1
    assert not one([dict(u,pair=0) for u in rows])["donor_repair"]
    assert not one([dict(u,extra=0) for u in rows])["voluntary_repair"]
    assert one(rows[1:])["missing"] and not one([])["own"]
    assert not one([rows[0],rows[2]])["voluntary_repair"]
    for bad in ("seen","prefix","begin"):
        try:
            one([rows[0],rows[1],dict(rows[2],**{bad:"wrong"})])
        except AssertionError:
            pass
        else:
            raise AssertionError("pre-inspection mismatch")
    try:
        one(rows+rows)
    except AssertionError:
        pass
    else:
        raise AssertionError("duplicate action")
    print("Matched opening, required look, donor, failure and swap checks passed")
    if "--public" in sys.argv:
        assert public()%12==0


if __name__=="__main__":
    test()
