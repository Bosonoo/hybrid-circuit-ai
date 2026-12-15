"""CPa. Check the paired choice and mixed pulse observations, without loading a model."""
from pathlib import Path
import argparse
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import HERE,WORK,load_json,save_json

NAMES = [a+s for s in "123" for a in "CFGP"]
MIX = ["A","B","C","AB"]+[w+c for w in "lph" for c in ("AC","BC","ABC")]
STAGES = [f"{i}-{j}" for i in range(1,4) for j in (0,1)]
SOURCES = ["route"+str(i) for i in range(3)]+["goal"]
POWER = ["strength"+str(i) for i in range(3)]
KEYS = ["ordinary","clamp"]+STAGES


def sum_set(table,columns,n):
    total = 0
    for col in columns:
        got,all_ = table[col]
        assert isinstance(got,int) and 0<=got<=all_==n
        total += got
    return total


def audit(name,record):
    ref = HERE/"results"
    assert record["name"]==name
    for tag in ("CPB","CPJ"):
        meta = load_json(ref/tag/f"{tag}_{name}_result.json")["meta"]
        assert meta["name"]==name and meta["model_hash"]==record["model_hash"]
    assert set(record["tests"])=={"f","r"} and set(record["votes"])==set("SDRTU")
    answer,route,power,mix = 0,0,0,0
    for panel in record["tests"].values():
        assert set(panel)==set(KEYS+SOURCES+POWER)
        answer += sum_set(panel,KEYS,1536)
        power += sum_set(panel,POWER,1536)
        route += sum_set(panel,SOURCES,1536)
    for panel in record["votes"].values():
        assert set(panel)==set(MIX)
        mix += sum_set(panel,MIX,576)
    r = record["free"]
    assert 0<=r["norm_error"]<1e-6 and 0<=r["matched"]<=r["count"]==525
    assert math.isfinite(r["score_error"]) and 0<=r["score_error"]
    assert len(record["ui"])==3 and all(len(row)==25 and min(row)>26 for row in record["ui"])
    numbers = answer,route,power,mix,r["matched"]
    passed = numbers==(24576,12288,9216,37440,525)
    return [*numbers,r["norm_error"],r["score_error"],sum(map(len,record["ui"])),passed]


def report(export):
    folder = HERE/"results"/"CPa"
    if export:
        folder.mkdir(exist_ok=True)
    lines = ["CPa | Reproducing recorded choices on CPU. No new ability claim.",
             "CPB answers /24576, input assignments and goals /12288, winners /9216.",
             "CPJ votes /37440. Free checks /525, max norm and score differences.",
             "UI counts hidden layouts, three sizes. Every displayed item checked.",
             "Run   CPB  inputs winners   CPJ  free   norm_error    max_error    UI  exact"]
    rows = {}
    files = {}
    for name in NAMES:
        stem = f"CPa_{name}_result.json"
        record = load_json((WORK if export else folder)/stem)
        files[stem] = record
        m,s,w,z,f,n,e,u,p = audit(name,record)
        rows[name] = p
        lines.append(f"{name}  {m:6} {s:6} {w:6} {z:6}  {f:4}  {n:11.4g}  {e:11.4g}  {u:4}  "+("PASS" if p else "FAIL"))
    for arm in "CFGP":
        lines.append(arm+" viewer "+("PASS" if all(rows[arm+s] for s in "123") else "FAIL"))
    text = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        for stem,record in files.items():
            save_json(folder/stem,record,compact=True)
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
