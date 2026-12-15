"""O1R. Require original and fresh exams, plus retention against Q1R."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from spatial_report import (report,inspect,draw,grade,PANELS,SHAPES,ORDER,
                            WORK,HERE,load_json,save_json,old_marks)
from position_panels import SALT

EXPECT = {a:dict(S=True,D=True,H=True,W=False,L=True,A=True,Q=True,R=False) for a in "CG"}


def both(lines,results,folder,export):
    fresh = {}
    history = {}
    lines += ["","Retention above is against Q1R. New exam follows, same denominators.",
              "Run panel starts made median coverage / stray whole pairs early move ink extra pending ack"]
    for name in ORDER:
        original,grades,b,a,loss,_,_ = results[name]
        def previous(k,tag="O1"):
            source = "O1" if k=="sessions" and tag=="Q1R" else tag.rstrip("f")
            return load_json(HERE/"results"/source/f"{tag}_{name}_{k}_result.json")
        for part in ("result","examples"):
            path = folder/f"O1Rf_{name}_layout_{part}.json"
            if export:
                save_json(path,load_json(WORK/path.name),compact=part=="examples")
        z,ex = [load_json(folder/f"O1Rf_{name}_layout_{f}.json") for f in ("result","examples")]
        inspect(z,ex)
        assert z["meta"]==original["meta"] and z["salt"]==SALT
        assert all(z[k]["inputs"]!=original[k]["inputs"] for k in PANELS)
        if name[0]=="G":
            assert all(z[k]["inputs"]==fresh["C"+name[1]][k]["inputs"] for k in PANELS)
        fresh[name] = z
        for k in PANELS[:6]:
            v = z[k]
            x = draw(v)
            lines.append(f"{name} {k:4} {x['starts']:4} {x['made']:4} {x['coverage']:.3f} {x['stray']:.3f}"
                         f" {x['whole']:4} {str(x['pairs']):>5} {v['early_move']:4} {v['early_ink']:4}"
                         f" {x['extra']:3} {x['pending']:3} {v['normal']['ack']:4}")
        earlier = old_marks(previous,"O1")[0]
        history[name] = [previous("sequence",tag)["complete"] for tag in ("Q1R","O1","O1R")]
        lines.append(name+" change since O1 (retention order) "+" ".join(f"{x-y:+.2f}" for x,y in zip(a,earlier)))
        new = grade(z,loss)
        flags = lambda marks:"".join("P" if marks[k] else "F" for k in EXPECT[name[0]])
        lines.append(f"{name} marks SDHWLAQR original {flags(grades)} fresh {flags(new)}")
        for key in new:
            grades[key] = grades[key] and new[key]
    lines += ["","New single results /64. "+" ".join(SHAPES),
              "Then changed name, donor, original, erased. Then quiet and ink for talk and note."]
    for name,z in fresh.items():
        single = draw(z["S"])["by_shape"]
        counts = [single[s]["whole"] for s in SHAPES]
        counts += [draw(z["S"],"substitute")["whole"],draw(z["H"],"exchange","donor")["whole"],
                   draw(z["H"],"exchange")["whole"],draw(z["H"],"clear")["whole"]]
        counts.extend(z[k]["normal"][v] for k in ("talk","note") for v in ("quiet","ink"))
        lines.append(name+" "+" ".join(f"{v:4}" for v in counts))
    lines += ["","I1 complete. Each seed /128. Q1R then O1 then O1R."]
    for name,row in history.items():
        lines.append(name+" "+" ".join(str(x) for x in row))
    for arm in "CG":
        old,mid,now = [sum(col) for col in zip(*(history[arm+j] for j in "123"))]
        lines.append(f"{arm} totals {old} {mid} {now}. Restore three quarters of Q1R count "+
                     ("RIGHT" if 4*now>=3*old else "WRONG"))
    lines += ["","Overall marks require both originals and new samples on all seeds."]


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    a = ap.parse_args()
    report(a.export,"O1R","O1",EXPECT,12000,"Q1R",both)
