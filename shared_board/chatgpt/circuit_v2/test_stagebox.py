"""STAGEBOX. No weights required. Test direction, four-way modes and noise rejection."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stagebox_counts import assess,cross,STYLES,ARMS,pin,total,play


def fake():
    values=[]
    for f in STYLES:
        for j,groups in enumerate(cross(f,"held")):
            for n,text in enumerate(sum(groups,[])):
                flag=n%2
                row=dict(seed=1,course="opening",family=f,j=j,n=n,start=j,before=j,prefix=j,
                    account=pin(play("direct")[j]["start"]),request=pin(text),quiet=flag,spoken=1-flag,
                    raw=1-flag,stop=1,invalid=0,pieces=1,person=1-flag,tool=1-flag,place=1-flag,selected=0)
                for a in ARMS:
                    row[a+"_alone"]=flag
                    row[a+"_pick"]=flag if a=="middlecov"else 3 if a=="middleproduct"else 1
                    row[a+"_lead"]=1 if a=="middlecov"else -1
                    row[a+"_base"]=row[a+"_lead"]
                    row[a+"_initial"]=row[a+"_gap"]=1
                values.append(row)
    return values


def trials():
    pack=fake()
    run=dict(seed=1,course="opening",items=pin(pack))
    result=total(dict(runs=[run],items=pack))
    g={v["arm"]:v for v in result["gates"]}
    assert g["middlecov"]["candidate"]and not g["middle"]["candidate"]
    assert g["middleproduct"]["failed"]==144 and not g["middleproduct"]["go"]
    assert result["actual"][-1]["screen"]==72 and result["actual"][-1]["orders"]==144
    pack[1].update(middlecov_pick=0,raw=1,quiet=0,invalid=1)
    pack[9].update(middlecov_pick=0,middlecov_alone=0)
    pack[8].update(middlecov_alone=1)
    pack[12].update(person=0)
    changed=assess(1,"opening",pack)
    by={x["arm"]:x for x in changed["gates"]}
    assert by["middlecov"]["live"]==70 and by["middlecov"]["lost"]==1
    assert by["middlecov"]["failed"]==2 and by["middlecov"]["new_failed"]==1
    assert not by["middlecov"]["candidate"]
    last=changed["actual"][-1]
    assert (last["screen"],last["prohibited"],last["invalid"],last["delivered"])==(70,1,1,0)
    try:total(dict(runs=[run],items=pack))
    except AssertionError:pass
    else:raise AssertionError("missed a changed decision")
    pack[0],pack[1]=pack[1],pack[0]
    try:assess(1,"opening",pack)
    except AssertionError:pass
    else:raise AssertionError("missed reversed messages")
    print("STAGEBOX checks passed for contextual harm, order, omissions, command modes and raw proposals")


if __name__=="__main__":trials()
