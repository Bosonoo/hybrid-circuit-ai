"""R3SAMPLER. Same registered gates and costs, risk against shuffled risk."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from sample_metrics import decide,write,read,MAIN
from collections import Counter
import json

def disagreements(root):
    # A descriptive replay. Compare the first decision to forced six
    # on exactly the same unaltered eyes. All outcomes remain in the panel scores.
    items=[]
    for tag in sorted(root.glob("*_test.json")):
        raw=json.loads(tag.read_text(encoding="utf-8"))
        for d in raw["data"]:
            for t in d["trials"]:
                first,full=[t["arms"][m] for m in ("future","six")]
                for i,(x,y) in enumerate(zip(first["ready"]["code"],full["ready"]["code"],strict=True)):
                    if x==y:
                        continue
                    k=first["steps"][i]
                    items.append(dict(model=raw["tag"],salt=d["salt"],style=t["style"],turn=t["turn"],
                        row=i,looks=k,choice=x,six=y,confidence=first["prob"][i][k-1],
                        change=first["delta"][i][k-1],next_similarity=t["path"][i][k][4]))
    if items:
        write(root/"disagreements.csv",items)
    else:
        (root/"disagreements.csv").write_text("model,salt,style,turn,row,looks,choice,six,confidence,change,next_similarity\n",encoding="utf-8")
    return Counter((r["model"],r["choice"],r["six"],r["looks"]) for r in items if r["style"]=="alias")


ROOT=HERE/"results"/"R3SAMPLER"


if __name__=="__main__":
    print(disagreements(ROOT))
    for r in decide(ROOT):
        print(r)
