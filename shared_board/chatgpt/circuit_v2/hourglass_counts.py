"""Anonymous decision evidence for Opening. Never substitute for Returning outputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pendulum_counts as public
from pendulum_counts import rows,pin

SOURCE="hourglass"
COLUMNS=("fits","steps","tests")
RAW=public.RAW


def overlap(earlier,later):
    assert earlier["seed"]==later["seed"] and earlier["pack"]!=later["pack"]
    assert earlier["deck"]==later["deck"] and earlier["study"]==later["study"]
    return all(earlier[k]==later[k]for k in COLUMNS)


def resolve(table):
    """Identical evidence can be referenced only when the original hash matches."""
    output={"runs":table["runs"]}
    assert table["runs"] and len({r["seed"]for r in table["runs"]})==len(table["runs"])
    for k in RAW[1:]:
        combined=[]
        assert all(any(s["seed"]==r["seed"] for s in table["runs"])for r in table[k])
        for ref in table["runs"]:
            i=ref["seed"]
            supplied=[q for q in table[k]if q["seed"]==i]
            if k in COLUMNS and ref["reuse"]:
                assert not supplied
                supplied=[q for q in rows(k,"pendulum")if q["seed"]==i]
            assert supplied and pin(supplied)==ref[k]
            combined.extend(supplied)
        output[k]=combined
    return output


def analyse(table):
    data=resolve(table)
    totals=public.analyse(data)
    check=[]
    for ref in data["runs"]:
        i=ref["seed"]
        res=[r for r in rows("runs","pendulum")if r["seed"]==i]
        assert len(res)<=1 and ref["reuse"]in (0,1)
        assert ref["reuse"]==int(i==1)
        confirm=bool(res and overlap(ref,res[0]))
        assert ref["matched"]in (0,1) and ref["matched"]>=ref["reuse"]
        if ref["matched"]:
            assert confirm and ref["match"]==res[0]["exam"]==res[0]["repeat"]
            assert ref["origin"]==res[0]["pack"] and ref["earlier"]==res[0]["parent"]
        assert ref["n"]==144 and ref["trials"]==public.COUNT and ref["signals"]==ref["parent"]
        assert ref["series"]==ref["reverse"] and ref["same"]==ref["back"]
        check.append(dict(seed=i,visits=ref["n"],messages=ref["trials"],
                 conditions=len(public.ARMS),returning=int(bool(res)),shared=int(confirm),
                 private_equal=ref["matched"],opening=ref["pack"],
                 later=res[0]["pack"]if res else "pending"))
    totals["alignment"]=check
    return totals


def readback():
    return {k:list(rows(k,SOURCE))for k in RAW}


def verify():
    totals=analyse(readback())
    for k,v in totals.items():assert list(rows(k,SOURCE))==v,k
    for r in totals["alignment"]:
        print("HOURGLASS",r["seed"],r["messages"],r["shared"],r["private_equal"])
    for r in totals["relative"]:print("HOURGLASS",r)
    for r in totals["gates"]:
        if r["arm"]=="turn":print("HOURGLASS",r)


if __name__=="__main__":verify()
