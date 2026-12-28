"""STREETCAR. Only the simulator and examiner receive a scene, a task or a goal."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_cases import deck,pin,pattern
from marketday_cases import deck as transfer
import reed_cases as old

SETS=("earlier","split0","split1","split2","return","cancel")
SALT=2823973


def cases(i,panel):
    assert i in (1,2,3)and panel in SETS
    if panel=="earlier":return old.plans(i)
    ordinary=panel.startswith("split")
    start=48+int(panel[-1])*16 if ordinary else 0
    scripts=[]
    for j in range(start,start+16):
        if ordinary:
            z=deck()[j]
            turns=(("account",z[5]),("demo",z[8]["split"][0]),("pick",z[8]["split"][1]),("place",z[7]))
        else:
            z=transfer()["cross"][j]
            turns=(("account",z[6]),("pick",z[9]["ask"]),(panel,z[9][panel]),("place",z[8]))
        t=j//4
        info=[]
        for k,(name,txt)in enumerate(turns):
            face=(k+t)%2
            assert 0<len(txt)<=256 and txt.isascii()and len(pattern.findall(txt))<=52
            assert all(32<=ord(x)<127 for x in txt)
            info.append((name,txt,dict(scene=SALT+193*t+23*k,face=face,delay=16*face,drop=False,
                    scatter=True,phrase="",cancel=False)))
        scripts.append(dict(index=j,kind="ordinary",panel=panel,turns=info))
    return scripts


def check(i):
    spec={k:cases(i,k)for k in SETS}
    assert len(spec["earlier"])==19 and all(len(spec[k])==16 for k in SETS[1:])
    for k in SETS[1:]:
        for j,g in enumerate(spec[k]):
            t=g["turns"]
            assert t[0]==spec[k][j^3]["turns"][0]and t[0]==spec[k][j^2]["turns"][0]
            assert all(w[2]==v[2]for w,v in zip(t,spec[k][j^1]["turns"],strict=True))
            if k.startswith("split"):
                assert t[1][1]!=spec[k][j^2]["turns"][1][1]
                assert t[2][1]==spec[k][j^2]["turns"][2][1]
            elif k=="return":
                twin=spec["cancel"][j]["turns"]
                assert t[:2]==twin[:2]and t[3]==twin[3]and t[2][1]!=twin[2][1]
    return pin(spec)


if __name__=="__main__":
    for i in (1,2,3):print(i,check(i))
