"""Compare identical E1 parameters, original stream and delayed pen."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from eye_report import render,reach
from lessons import HERE,load_json


def verify(export):
    expect = {"C":dict(D0=True,D1=True,D2=True,D3=True,E=True,H=True,local=True,image=True,V=True),
              "G":dict(D0=False,D1=False,D2=True,D3=False,E=False,H=False,local=False,image=False)}
    render(export,"E1R",expect,7,41071)
    render(export,"E1Rf",expect,83,41081)
    lines = ["E1 to E1R. Start and finish percentages on original V10 test, paired gain and fresh score."]
    gains = []
    for a in "CG":
        for s in "123":
            def get(k):
                return load_json(HERE/"results"/k/f"{k}_{a+s}_result.json")
            old,current,new = map(get,("E1","E1R","E1Rf"))
            assert old["meta"]==current["meta"]==new["meta"]
            for k in ("official","fresh","live","blind"):
                assert old[k]["first"]==current[k]["first"]!=new[k]["first"]
            x,y,z = [reach(row["official"]) for row in (old,current,new)]
            lines.append(f"{a+s}  {x:6.2f}  {y:6.2f}  {y-x:+6.2f}    {z:6.2f}")
            if a=="C":
                gains.append(y-x>=3.-1.e-8)
    lines.append("C +3  "+("PASS RIGHT" if all(gains) else "FAIL WRONG"))
    text = "\n".join(lines)+"\n"
    f = HERE/"results"/"E1R"/"paired.txt"
    if export:
        f.write_text(text,encoding="utf-8",newline="\n")
    else:
        assert text==f.read_text(encoding="utf-8")
    print(text)


if __name__=="__main__":
    verify("--export" in sys.argv)
