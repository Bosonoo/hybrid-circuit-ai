"""P1R and P1Rf. All verdicts recomputed solely from recorded outputs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json
from places_report import decisions,rate

FORECAST = dict(B=True,S=True,N=False,L=True,X=False,pair=True,R=True,
                loop=False,matrix=True,silent=True,steady=True)


def render(export=False):
    folder = HERE/"results"/"P1R"
    lines = ["P1R | Original P1 exam, then fresh games. Counts of right final answers out of 384.",
             "Every decision uses each seed's unrounded scores. No scoring labels fed back."]
    both = {name:[] for a in "CG" for name in (a+"1",a+"2",a+"3")}
    records = {}
    def read(f):
        if export:
            save_json(folder/f,load_json(WORK/f))
        return load_json(folder/f)
    for prefix in ("P1R","P1Rf"):
        lines.extend(["",prefix+"   familiar held sparse words 24  96  pair erase   cuts: loop matrix silent steady   96 flawless"])
        for s in "123":
            for a in "CG":
                name = a+s
                base = load_json(folder.parent/"L1R"/f"L1R_{name}_result.json")
                old = load_json(folder.parent/"P1"/f"P1_{name}_game_result.json")
                x = read(f"{prefix}_{name}_game_result.json")
                y = read(f"P1R_{name}_language_result.json")
                m = x["meta"]
                assert m==y["meta"] and m["updates"]==6000 and m["name"]==name
                assert m["base"]==base["practice_checksum"] and m["state"]==576+base["state"]
                assert (x["panel_checksum"]==old["panel_checksum"])==(prefix=="P1R")
                assert x["name"]==y["name"]==name
                keys = ["familiar","held","sparse","wording","long","deep"]
                cuts = ["loop","matrix","silent","steady"]
                assert all(x[k]["n"]==384 for k in keys+cuts)
                d = decisions(x,y,base)
                d["matrix"] = not d["matrix"]  # Here the registered mark is >=25.
                for k in ("silent","steady"):
                    d[k] = rate(x["held"])-rate(x[k])>=40.
                both[name].append(d)
                records[name] = x,y
                held = x["held"]
                lines.append(f"{name}       "+" ".join(f"{x[k]['last']:4d}" for k in keys)
                             +f" {held['both']:4d} {held['erase']:4d}      "
                             +" ".join(f"{x[k]['last']:5d}" for k in cuts)+f"      {x['deep']['flawless']:4d}")
            c,g = [records[a+s][0] for a in "CG"]
            assert c["panel_checksum"]==g["panel_checksum"] and c["meta"]["practice"]==g["meta"]["practice"]
            assert abs(c["meta"]["params"]/g["meta"]["params"]-1)<.01
        lines.append("Held by animal, spot, animal move, spot move. Exact last replies, accuracy over 96 questions.")
        for name,(x,y) in records.items():
            held,deep = x["held"],x["deep"]
            parts = "  ".join(f"{a:3d}/{n:3d}" for k in ("direction","group") for a,n in held[k])
            lines.append(f"{name}  {parts}   {held['exact']}/384    {deep['all_hits']}/{deep['answers']}")
    lines.append("\nRun  weights   M2 %    T1 %   all eight familiar/held per 128")
    for name,(x,y) in records.items():
        speech = y["speech"]
        chat = speech["chat"]
        lines.append(f"{name} {x['meta']['params']}  {chat['M2']:6.2f}  {chat['T1']:6.2f}    "
                     f"{speech['familiar']['all8']:3d} / {speech['blind']['all8']:3d}")
    lines.append("\nArms, marks, seeds on original and fresh panels, predictions")
    for a in "CG":
        for k,pred in FORECAST.items():
            verdict = ["".join("P" if both[a+s][i][k] else "F" for s in "123") for i in (0,1)]
            ok = all(v=="PPP" for v in verdict)
            detail = "RIGHT" if pred==ok else "WRONG"
            if k in ("matrix","silent","steady","loop") and not all(
                  r["B"] and r["pair"] for s in "123" for r in both[a+s]):
                detail += ", no attribution"
            lines.append(f"{a} {k:7s} {verdict[0]}  {verdict[1]}  {'PASS' if ok else 'FAIL'} {detail}")
    text = "\n".join(lines)+"\n"
    file = folder/"digest.txt"
    if export:
        file.write_text(text,encoding="utf-8",newline="\n")
    else:
        assert text==file.read_text(encoding="utf-8")
    print(text)


if __name__=="__main__":
    render("--export" in sys.argv)
