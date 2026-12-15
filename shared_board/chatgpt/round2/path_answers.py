"""Show every unedited answer on the held DPA pictures, at both delays.

No model is loaded and no new trial is selected. Each per-picture table must
give exactly the corresponding first-error counts and all the word scores.
"""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from picture_compare_report import (Codec,ORDER,material,validate_answers,draw,words,w)
from first_error import examine,verify,summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE/"results"
OUT = HERE/"checks"/"drawings"
DIRECTIONS = dict(zip("6842","RULD"))


def path(s):
    end = s.endswith("\n")
    values = s[:-1] if end else s
    if set(values)<=set(DIRECTIONS):
        letters = [(DIRECTIONS[c],len(list(part))) for c,part in groupby(values)]
        assert "".join(w.STEPS["RULD".index(v)]*n for v,n in letters)==values
        return "".join(v+str(n) for v,n in letters)+("." if end else "?")
    return literal(s)


def literal(s):
    return json.dumps(s,ensure_ascii=True)


def mark(fault):
    if not fault:
        return "ok"
    return f"{fault[0]+1}.{fault[2]}"


def existing(later):
    data = {}
    f = "shapes2.txt" if later else "shapes.txt"
    for row in (ROOT/"DPT"/f).read_text(encoding="utf-8").splitlines()[8:]:
        n,tag,s,q,h,numbers = row.split(maxsplit=5)
        if s[0]=="H":
            data[tag,n,s,int(h),q] = numbers
    words_by = {}
    for row in (ROOT/"DPA"/f).read_text(encoding="utf-8").splitlines()[3:]:
        n,tag,s,h,key,*numbers = row.split()
        if key=="actual" and s[0]=="H":
            words_by[tag,n,s,int(h)] = int(numbers[0])
    return data,words_by


def output(dest,lines,export):
    data = "\n".join(lines)+"\n"
    if export:
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_text(data,encoding="utf-8",newline="\n")
    assert dest.read_text(encoding="utf-8")==data


def report(export):
    c = Codec()
    cohorts = material(c)
    scores,described = existing(False)
    if (ROOT/"DPT"/"second.txt").is_file():
        late,extra = existing(True)
        scores.update(late)
        described.update(extra)
    nrows = 0
    for tag in sorted({r[0] for r in scores}):
        output_by = {}
        for run in ORDER[tag]:
            p = ROOT/"DPA"/f"DPA_{tag}_{run}_result.json"
            records = json.loads(p.read_text(encoding="utf-8"))["panels"]
            for label in ("H0","H12"):
                panel = cohorts[label]
                assert records[label]["inputs"]==panel["inputs"]
                output_by[run,label] = validate_answers(
                    records[label]["answers"]["actual"],c,3*len(panel["rows"]))
        for k in range(8):
            target = cohorts["H0"]["rows"][16*k][0][0]
            assert target[1]==k and target in w.HELD
            lines = [f"{tag} | Target {w.words(target)}.   Wanted {path(draw(target))}",
                     "Directions R right, U up, L left, D down. Number of steps follows each.",
                     "Final period means a stop. Final ? means no stop. Other replies quoted literally.",
                     "OK means the exact spoken description, punctuation and stop. ok means exact drawing.",
                     "Fault is the position of the first error (from 1) and the action due there.",
                     "0 and 12 count messages after the correction. Each question reads its own copy.",
                     "C circuit, G GRU. For PW, F fixed circuit and P GRU with temporary connections.",
                     "The suffix denotes training seed. All 16 contexts on this held combination."]
            totals = {(n,label):[Counter(),Counter(),0] for n in ORDER[tag] for label in ("H0","H12")}
            for index in range(k*16,k*16+16):
                a,x,prompt = cohorts["H0"]["rows"][index][0]
                b,y,after = cohorts["H12"]["rows"][index][0]
                assert a==target==b and y[:2]==x and prompt==after and len(y)==14
                lines += ["",f"Context {index%16+1:02d}.  "+x[0]+"  "+x[1],
                          "Only for delay 12.  "+"  ".join(y[2:]),
                          "Questions.  "+"  ".join(prompt),
                          "Delay Run   Recall  First error       Named  First error      Words"]
                for label in ("H0","H12"):
                    for n in ORDER[tag]:
                        said,recall,named = output_by[n,label][3*index:3*index+3]
                        counts = totals[n,label]
                        right = said==words(target)
                        counts[2] += right
                        fault = []
                        for j,reply in enumerate((recall,named)):
                            fault.append(examine(counts[j],target,reply,right))
                        if all(fault):
                            for stats in counts[:2]:
                                stats["both"] += 1
                                stats["same"] += fault[0]==fault[1]
                        spoken = "OK" if right else literal(said)
                        lines.append(f"{int(label[1:]):>5} {n} {path(recall):>11}  {mark(fault[0]):<12} "
                                     f"{path(named):>11}  {mark(fault[1]):<13}    {spoken}")
                        nrows += 1
            for (n,label),(rec,direct,spoken) in totals.items():
                assert spoken==described.pop((tag,n,label,k))
                for kind,v in zip("RD",(rec,direct)):
                    verify(v)
                    assert summarize(v)==scores.pop((tag,n,label,k,kind))
            output(OUT/tag/f"{k}.txt",lines,export)
    assert not scores and not described
    print("Matched all word and first-error counts across",nrows,"held question triplets.")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",action="store_true")
    assert __debug__
    report(p.parse_args().export)
