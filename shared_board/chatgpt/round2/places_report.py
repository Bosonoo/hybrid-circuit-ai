"""P1 reproducible pass lines. All decisions from the saved files."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE, WORK, load_json, save_json


def rate(panel,key="last"):
    return 100*panel[key]/panel["n"]


def decisions(x,y,base):
    held = x["held"]
    minimum = lambda k: min(100*a/n for a,n in held[k])
    basic = (minimum("direction")>=90 and minimum("group")>=85 and
             rate(x["familiar"])>=90)
    speech = y["speech"]
    earlier = all(speech["chat"][k]>=base["mixed"][k]-3. for k in ("M2","T1"))
    return dict(B=basic,S=rate(x["sparse"])>=85,N=rate(x["wording"])>=80,
                L=rate(x["long"])>=85,X=rate(x["deep"])>=85,
                pair=rate(held,"both")>=80 and rate(held)-rate(held,"erase")>=40,
                R=earlier and speech["chat"]["T1"]>=50 and min(speech[k]["all8"] for k in ("familiar","blind"))>=64,
                loop=rate(held)-rate(x["loop"])>=25,matrix=rate(held)-rate(x["matrix"])<25)


def render(prefix="P1",export=False,expected=None):
    folder = HERE/"results"/prefix
    rows = {}
    lines = [prefix+" | Three animals and three changing places. Last answer counts /384.",
             "Name  familiar  held sparse wording   24   96   both erase  cut loop  no matrix   held exact"]
    if expected is None:
        expected = {a:dict(B=a=="G",pair=a=="G",S=False,N=False,L=False,X=False,R=False,
                           loop=True,matrix=True) for a in "CG"}
    for s in "123":
        for a in "CG":
            name = a+s
            def read(stage):
                f = f"{prefix}_{name}_{stage}_result.json"
                if export:
                    save_json(folder/f,load_json(WORK/f))
                x = load_json(folder/f)
                assert x["name"]==name and x["stage"]==stage
                return x
            x,y = read("game"),read("language")
            base = load_json(folder.parent/"L1R"/f"L1R_{name}_result.json")
            assert x["meta"]==y["meta"] and x["meta"]["base"]==base["practice_checksum"]
            if prefix=="P1":
                assert x["meta"]["updates"]==4000 and x["meta"]["params"]==base["parameters"]
                assert x["meta"]["state"]==base["state"]
            for k in ("familiar","held","sparse","wording","long","deep","loop","matrix"):
                assert x[k]["n"]==384
            rows[name] = (x,y["speech"],decisions(x,y,base))
            h = x["held"]
            lines.append(name+"     "+" ".join(f"{x[k]['last']:5d}" for k in ("familiar","held","sparse","wording","long","deep"))
                         +f"  {h['both']:4d} {h['erase']:4d}     {x['loop']['last']:5d}    {x['matrix']['last']:5d}       {h['exact']:5d}")
        c,g = [rows[a+s][0] for a in "CG"]
        assert c["panel_checksum"]==g["panel_checksum"]
        assert c["meta"]["practice"]==g["meta"]["practice"]
        assert abs(c["meta"]["params"]/g["meta"]["params"]-1.)<.01
    lines.append("\nHeld start by question and last change. Exact wording and all answers across 96 changes.")
    lines.append("Name  by animal  by spot   animal change  spot change  deep exact  deep all answers  flawless")
    for name,(x,_,_) in rows.items():
        h = x["held"]
        d = x["deep"]
        cells = "   ".join(f"{a:3d}/{b:3d}" for k in ("direction","group") for a,b in h[k])
        lines.append(f"{name}     {cells}    {d['exact']:4d}/384    {d['all_hits']:5d}/{d['answers']}  {d['flawless']:5d}")
    lines.append("\nEarlier skills. M2 and T1 in %, all eight correct counts /128.")
    for name,(_,y,_) in rows.items():
        m = y["chat"]
        lines.append(f"{name}  {m['M2']:6.2f}  {m['T1']:6.2f}   {y['familiar']['all8']:3d}   {y['blind']['all8']:3d}")
    for arm in "CG":
        for k,pred in expected[arm].items():
            v = [rows[arm+s][2][k] for s in "123"]
            info = ("RIGHT" if pred==all(v) else "WRONG") if pred is not None else ""
            if k in ("loop","matrix") and not all(rows[arm+s][2]["B"] for s in "123"):
                info = "no credit, B missed"
            lines.append(f"{arm} {k:9s} {''.join('P' if q else 'F' for q in v)} "
                         f"{'PASS' if all(v) else 'FAIL'} {info}")
    text = "\n".join(z.rstrip() for z in lines)+"\n"
    if export:
        (folder/"digest.txt").write_text(text,encoding="utf-8",newline="\n")
    else:
        assert text==(folder/"digest.txt").read_text(encoding="utf-8")
    print(text)


if __name__=="__main__":
    render(export="--export" in sys.argv)
