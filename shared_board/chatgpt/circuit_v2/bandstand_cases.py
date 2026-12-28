"""BANDSTAND. A booklet of fixed visits for the independent simulator."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import concourse_cases as earlier
from concourse_cases import pin
from streetcar_cases import pattern
from playroom_trials import play,seal

PANELS=("direct","early","late","reword","other","cancel")
SCENES=tuple("page"+k+str(b)for k in PANELS for b in (0,1))
SETS=(*SCENES,*earlier.SETS)


def cases(i,panel):
    assert i in (1,2,3)and panel in SETS
    if panel in earlier.SETS:return earlier.cases(i,panel)
    k=panel[4:-1]
    block=int(panel[-1])
    out=[]
    for q in play(k)[12*block:12*(block+1)]:
        j=q["j"]
        row=[]
        for b,(name,text)in enumerate(zip(("account","pick","place"),(q["start"],q["ask"],q["later"]),strict=True)):
            assert 1<=len(text)<=256 and len(pattern.findall(text))<=52 and all(32<=ord(u)<127 for u in text)
            face=(j//2+b)%2
            env=dict(scene=2880701+581*(j//2)+37*b,face=face,delay=16*face,drop=False,
                     scatter=True,phrase="",cancel=False)
            row.append((name,text,env))
        out.append(dict(index=j,kind="ordinary",panel=panel,turns=row))
    return out


def check(i):
    all_cases={z:cases(i,z)for z in SETS}
    assert pin({z:all_cases[z]for z in earlier.SETS})==earlier.check(i)
    assert sum(map(len,all_cases.values()))==291
    for k in SCENES:
        assert len(all_cases[k])==12
        for j,s in enumerate(all_cases[k]):
            a,b,c=s["turns"]
            f,g,h=all_cases["pagedirect"+k[-1]][j]["turns"]
            assert a==f and c==h and b[2]==g[2]
            if "cancel"in k:assert b[1]==g[1]+" I take it back. Do not reply."
            assert all(u[2]==v[2]for u,v in zip(s["turns"],all_cases[k][j^1]["turns"],strict=True))
    return pin(all_cases)


if __name__=="__main__":
    for i in (1,2,3):print(i,check(i))
