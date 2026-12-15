"""PWF. Audit counts and split ordinary held answers by fact order and delay."""
from pathlib import Path
import argparse
import re
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_frequency import History,parse,SET,HERE,WORK,load_json,save_json,Codec,BATCH,UPDATES
from world_report import Text,BENCH,validate_answers

ARMS = {"PW1":"CFGP","DW1":"CG","PW1R":"CFGP"}
FORECAST = dict(PW1=set("SLD"),PW1R=set("SLD"),DW1=set("SLE"))


def where(book):
    labels = []
    hist = History()
    previous = None
    for i,(line,p) in enumerate(zip(book.y,book.at.T.tolist(),strict=True)):
        if previous is None or p!=[previous[0],previous[1]+1]:
            hist = History()
        previous = p
        obj = hist.classify(i,parse(line[:-1]))
        if obj:
            group,who,last,pets,gap = obj
            assert gap>0 and book.masks["fact"][i]
            recent = f"Your {who}'s name is {last}.\n"
            labels.append((i,group,pets,gap,recent))
    return labels


def evaluate(labels,book,answers):
    result = {}
    for tag in SET:
        want = [z for z in labels if (z[2] if tag=="pets" else z[1]==tag)]
        for window in (False,True):
            tests = [z for z in want if not window or 2<=z[3]<=5]
            ok = sum(answers[i]==book.y[i] for i,*_ in tests)
            wrong = sum(answers[i]==rec and answers[i]!=book.y[i] for i,_,_,_,rec in tests)
            result[tag+("25" if window else "")] = (ok,len(tests),wrong)
    assert sum(result[k][1] for k in SET[:3])==len(labels)
    return result


def decide(row):
    def pass_at(label,value):
        a,b,_ = row[label]
        return b>=20 and 100*a>=value*b
    def diff(suffix):
        aa,ab,_ = row["earlier"+suffix]
        if ab<20:
            return False
        for k in ("solo","last"):
            ba,bb,_ = row[k+suffix]
            if bb<20 or 100*(ba*ab-aa*bb)<25*bb*ab:
                return False
        return True
    return dict(S=pass_at("solo",80),L=pass_at("last",70),E=pass_at("earlier",70),D=diff(""),K=diff("25"))


def exposure(folder,export):
    lines = ["PWF | Practice questions about known names. Include every duplicate.",
             "Seed  solo  last  earlier  earlierPet  known  allTurns  earlier/known  earlier/all"]
    meta,marks = {},[]
    for i in "123":
        path = folder/f"PWF_input_{i}_result.json"
        m = load_json(WORK/path.name if export else path)
        assert m["seed"]==int(i) and m["draws"]==BATCH*UPDATES and m["updates"]==UPDATES
        assert re.fullmatch("[a-f0-9]{32}",m["histogram_hash"])
        prior = load_json(HERE/"results"/"DW1"/f"DW1_input_{i}_result.json")
        assert all(m[k]==prior[k] for k in ("pool","practice","practice_count","updates"))
        assert 0<m["distinct_pairs"]<=prior["pairs"]
        z = m["counts"]
        a,b,d,e,t = (z[k] for k in (*SET,"turns"))
        assert min(a,b,d,e)>=0 and e<=d and 0<a+b+d<t
        total = a+b+d
        passed = d*100<total*8 and d*100<t
        lines.append(f"{i} {a} {b} {d} {e} {total} {t} {100*d/total:.4f}% {100*d/t:.4f}% X"+
                     ("+" if passed else "-"))
        marks.append(passed)
        meta[i] = m
        if export:
            save_json(path,m)
    lines.append("X exposure "+("pass predicted" if all(marks) else "miss prediction wrong"))
    return meta,lines

def report(export=False,later=False):
    folder = HERE/"results"/"PWF"
    meta,lines = exposure(folder,export and not later)
    c = Codec()
    tests = {}
    for k in BENCH:
        b = Text(c,k)
        tests[k] = b,where(b)
    lines.extend(["","Evaluation counts from complete outputs with termination. All original readers.",
                  "Run seed group timing. Right, total, wrong answer using most recent name.",
                  "Timing 25 is index difference 2 through 5. Pet subset measured separately."])
    for model in (("PW1R",) if later else ("PW1","DW1")):
        for a in ARMS[model]:
            marks = []
            guess = FORECAST[model] if model=="DW1" or a=="C" else set()
            for i in "123":
                n = a+i
                z = load_json(HERE/"results"/model/f"{model}_{n}_result.json")
                m = z["model"]
                assert all(m[j]==meta[i][j] for j in ("pool","practice","practice_count","updates"))
                assert m["name"]==n and m["tag"]==model
                for k,(book,rows) in tests.items():
                    rec = z["scores"][k]
                    assert rec["stream"]==book.summary()
                    full = rec["modes"]["full"]
                    out = validate_answers(full["answers"],c,len(book.y))
                    assert book.first_right(out)==full["counts"]
                    q = evaluate(rows,book,out)
                    for j,tally in q.items():
                        lines.append(" ".join((model,n,k,j,*map(str,tally))))
                    chk = decide(q)
                    marks.append(chk)
                    lines.append(model+" "+n+" "+k+" "+" ".join(x+("+" if v else "-") for x,v in chk.items()))
            assert len(marks)==12
            passed = [k for k in marks[0] if all(z[k] for z in marks)]
            bad = [k for k in marks[0] if (k in guess)!=(k in passed)]
            lines.append(model+" "+a+" pass "+(" ".join(passed) or "none")+"  wrong "+(" ".join(bad) or "none"))
    content = "\n".join(lines)+"\n"
    file = folder/("second.txt" if later else "digest.txt")
    if export:
        file.write_text(content,encoding="utf-8",newline="\n")
    assert file.read_text(encoding="utf-8")==content
    print(content,end="")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--later",action="store_true")
    p.add_argument("--export",action="store_true")
    a = p.parse_args()
    report(a.export,a.later)
    if not a.export and not a.later and (HERE/"results"/"PWF"/"second.txt").exists():
        report(False,True)
