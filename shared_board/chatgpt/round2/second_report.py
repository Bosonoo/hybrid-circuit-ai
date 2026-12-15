"""B1x. Earlier confirmation sets with the same final model. Recount from public evidence."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import WORK,load_json,save_json
from candidate_model import NAMES
from candidate_path import ROOT,public,verify
from picture_report import MAIN,ARMS,part,strokes,whole
from project_report import grade as conditional
from alias_report import grade as linked
from spatial_report import grade as layout,draw,PANELS,inspect

TARGET = ROOT/"B1x"
REFERENCES = (("pictures","M1R","M1Rf","M1Rf"),("sessions","W1R","W1Rf","W1Rf"),
              ("alias","H1R","H1Rv","H1R"),("layout","O1","O1Rf","O1R"))


def mark(p):
    for k in ARMS+["old"]:
        row = p[k]
        assert row["n"]==192 and row["strokes"]["n"]==2304
        assert sum(v["n"] for v in row["by_scene"].values())==192
    assert p["ordinary"]["n"]==384 and p["statements"]["n"]==192
    return dict(I=all(strokes(p[k]) for k in MAIN),P=all(whole(p[k]) for k in MAIN),
                N=(part(p["new"],"whole")-part(p["old"],"whole")>=.60 and
                   part(p["changed"],"whole")>=.80 and part(p["changed"]["unaffected"])>=.90),
                Q=(min(part(p["ordinary"],k) for k in ("up","still"))>=.98 and
                   part(p["statements"],"up")>=.95))


def identifiers(stage,z):
    if stage in ("pictures","sessions"):
        return (z["panels"],)
    return tuple(z[k]["inputs"] for k in ("DWSNU" if stage=="alias" else PANELS))


def assess(name,label,rows,speech,log):
    p,w,h,o = [rows[k] for k,a,b,c in REFERENCES]
    subset = lambda scores:{k:v for k,v in scores.items() if k!="R"}
    marks = dict(M=mark(p),W=subset(conditional(w,speech,p,[0.]*7)),
                 H=subset(linked(h,[0.]*7)),O=subset(layout(o,[0.]*9)))
    line = lambda *values:log.append(" ".join(map(str,values)))
    line(name,label)
    for key,by_mark in marks.items():
        line(key,*[f"{k}="+("P" if v else "F") for k,v in by_mark.items()])
    line("M whole /192 known, new triple, wording, changed, original after change.",
         *[p[k]["whole"] for k in ARMS+["old"]])
    line("M worst median object coverage on wording",min(x["coverage"] for x in p["new"]["by_kind"].values()))
    for k in ("D","C_yes","C_no","N_yes","N_no","L_yes","L_no","A_yes","A_no","original_yes","original_no"):
        x = w[k]
        assert x["both"]<=min(x["sentence"],x["whole"])<=x["n"]
        line("W",k,x["n"],*[x[r] for r in ("sentence","whole","both","no_ink")])
    line("W complete pairs /192 C N L",*[w[s+"_pairs"] for s in "CNL"])
    for k in "DWSNU":
        z = h[k]["full"]
        assert z["n"]==384
        line("H",k,*[z[r] for r in ("sentence","held","within_one","both","pairs")],
             h[k]["premature_motion"],h[k]["premature_ink"])
    line("H six links joint /384 after 1 3 6 9 12 reads, donor, original goal, erase.",
         *[h["S"][k]["both"] for k in ("t1","t3","t6","t9","full","donor")],
         h["S"]["donor"]["original"]["both"],h["S"]["erase"]["both"])
    for k in PANELS[:6]:
        r = draw(o[k])
        line("O",k,r["n"],r["starts"],r["whole"],r["pairs"],
             f"{r['coverage']:.4f}",f"{r['stray']:.4f}",o[k]["early_ink"])
    line("O single changed goal, page donor matched, original, cleared",
         draw(o["S"],"substitute")["whole"],draw(o["H"],"exchange","donor")["whole"],
         draw(o["H"],"exchange")["whole"],draw(o["H"],"clear")["whole"])
    return marks


def report(export=False):
    manifests = {name:public("B1",name,"package","B1p") for name in NAMES}
    tag, = {v["source"] for v in manifests.values()}
    _,parents = verify(tag)
    if export:
        TARGET.mkdir(exist_ok=True)
    log = ["B1x | Confirmation sets and original tests on the same endpoint. No new B1 gate.",
           "First and second are the two sets, not two stages of learning. R labels for retention omitted.",
           "W columns are n, correct speech, whole, both, no early ink.",
           "H columns /384 are speech, held, within one, both, pairs /192, early movement and contact.",
           "O columns are histories, strokes begun, whole, pairs /160 if paired, coverage, stray and early contact."]
    def read(name,part,suffix="result"):
        path = TARGET/f"B1x_{name}_{part}_{suffix}.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=suffix=="examples")
        return load_json(path)
    tests = {}
    for name,manifest in manifests.items():
        meta = parents[name]
        assert manifest["model_hash"]==meta["model_hash"]
        assert manifest["checked"]["exact"] and manifest["checked"]["perturbed"]
        primary = {}
        fresh = {}
        for part,first_key,second_key,directory in REFERENCES:
            a = primary[part] = public(tag,name,part)
            b = fresh[part] = read(name,part)
            assert a["name"]==b["name"]==name and a["meta"]==b["meta"]==meta
            assert manifest["ended"]<=b["started"]<=b["ended"]
            old = identifiers(part,public(first_key,name,part))
            other = identifiers(part,public(second_key,name,part,directory))
            assert identifiers(part,a)==old and identifiers(part,b)==other and old!=other
            assert all(one!=two for one,two in zip(old,other,strict=True))
            if name[0]=="G":
                assert identifiers(part,b)==identifiers(part,read("C"+name[1],part))
        inspect(fresh["layout"],read(name,"layout","examples"))
        assert set(read(name,"pictures","examples"))==set(ARMS+["all_first"])
        assert set(read(name,"sessions","examples"))=={"D"}|{k+"_"+m for k in "CNAL" for m in ("yes","no")}
        assert set(read(name,"alias","examples"))==set("DWSNU")
        talk = public(tag,name,"language")["speech"]
        tests[name] = (assess(name,"first",primary,talk,log),assess(name,"second",fresh,talk,log))
    log.append("")
    for arm in "CG":
        for panel in "MWHO":
            result = [all(all(mark[panel].values()) for mark in tests[arm+s]) for s in "123"]
            log.append(arm+" "+panel+" "+"".join("P" if x else "F" for x in result)+
                       (" PASS WRONG" if all(result) else " FAIL RIGHT"))
    text = "\n".join(log)+"\n"
    path = TARGET/"digest.txt"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text)
    return tests


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
