"""PWX. Score every wire control against the full PWE record."""
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_select import MODES,FACTORY,WORK,HERE,load_json,save_json,material,Codec
from pulse_edits_report import validate_answers,COUNT,GROUPS,PANELS


def grades(rows):
    # Columns dog, unchanged cat, description, drawing. A pass requires
    # good baseline performance on every one of the changed answers.
    def triple(mode):
        return rows[mode][[0,2,3]]
    base = triple("full")
    def gain(one,two,pp):
        return bool(np.all(100*(triple(one)-triple(two))>=pp*COUNT))
    ok = bool(np.all(100*base>=80*COUNT))
    result = {}
    for test,where,side in (("R","ask","out"),("W","edit","out"),
                            ("I","ask","in"),("J","edit","in")):
        result[test] = (ok and gain("full",where+"_one_"+side,30)
                        and gain(where+"_drop_"+side,"full",-10))
    for test,side in (("X","out"),("Y","in")):
        result[test] = ok and gain("ask_top_"+side,"ask_rand_"+side,15)
    result["C"] = bool(ok and gain("edit_top_out","full",-10) and
                       100*(rows["edit_top_out"][1]-rows["full"][1])>=25*COUNT)
    return result


def counts(hit):
    assert hit.shape==(COUNT,4) and hit.dtype==bool
    changed = hit[:,[0,2,3]].all(1)
    return np.array([*hit.sum(0),changed.sum(),hit.all(1).sum(),changed.reshape(GROUPS,4).all(1).sum()])


def report(tag,export=False):
    folder = HERE/"results"/"PWX"
    lines = [f"PWX | {tag} | Ordinary and restricted replies on the PWE visits.",
             "A recent, B early, U recent with held pictures. Ask affects only the four question ticks.",
             "Edit affects only the eight ticks of the two corrections. All questions independent.",
             "One strongest, drop strongest, top tenth, random tenth, self with no outside input.",
             "In selects per receiver, out per sender. GRU candidate only. No retraining.",
             "Dog, cat, picture words, path, three changed right, all four /768. All variants of three /192.",
             "Name set mode                 dog  cat text  pen  all3 all4 group"]
    table = {}
    c = Codec()
    for seed in "123":
        books = material(c,int(seed))
        for arm in "CFGP":
            name = arm+seed
            prior = load_json(HERE/"results"/"PWE"/f"PWE_{tag}_{name}_result.json")
            file = f"PWX_{tag}_{name}_result.json"
            raw = load_json((WORK if export else folder)/file)
            assert raw["meta"]==prior["meta"] and raw["meta"]["name"]==name
            assert raw["meta"]==load_json(HERE/"results"/tag/f"{tag}_{name}_result.json")["model"]
            assert set(raw["panels"])==set(books)==set(PANELS)
            if arm=="C":
                training = raw["meta"]
            else:
                assert abs(training["total"]/raw["meta"]["total"]-1)<.01
                assert all(training[k]==raw["meta"][k] for k in ("practice","practice_count","updates","pairs"))
            for key,b in books.items():
                ref = prior["panels"][key]
                row = raw["panels"][key]
                assert row["inputs"]==b["inputs"]==ref["inputs"]
                assert row["states"]==ref["states"] and len(row["states"])==COUNT//48
                assert row["answers"]["full"]==ref["answers"]["full"]
                assert set(row["answers"])==set(MODES)
                scores = {}
                target = np.asarray(b["y"],dtype=object).reshape(-1,4)
                for mode in MODES:
                    out = validate_answers(row["answers"][mode],c,COUNT*4)
                    score = counts(np.asarray(out,dtype=object).reshape(-1,4)==target)
                    lines.append(f"{name}    {key}   {mode:<17} "+" ".join(f"{v:4d}" for v in score))
                    scores[mode] = score
                table[key,name] = grades(scores)
            if export:
                save_json(folder/file,raw,compact=True)
    lines.extend(["","R W one exit vs removing it while asking or editing. I J one input.",
                  "X Y top tenth vs random on the question, outgoing then incoming.",
                  "C stronger untouched memory while changing the exit pattern on edits.",
                  "All require >=80% of each ordinary changed answer in that seed. A primary.",
                  "Forecast C R I Y on A for both versions, no other passes."])
    for key in PANELS:
        for arm in "CFGP":
            wanted = set("RIY") if arm=="C" and key=="A" else set()
            for mark in "RWIJXYC":
                checks = [table[key,arm+s][mark] for s in "123"]
                flag = "".join("P" if passed else "F" for passed in checks)
                word = "PASS" if all(checks) else "FAIL"
                forecast = "RIGHT" if all(checks)==(mark in wanted) else "WRONG"
                lines.append(f"{key} {arm} {mark} {flag} {word} {forecast}")
    file = folder/("digest.txt" if tag=="PW1" else "second.txt")
    out = "\n".join(lines)+"\n"
    if export:
        file.write_text(out,encoding="utf-8",newline="\n")
    assert file.read_text(encoding="utf-8")==out
    print(out)


def fixtures():
    words = np.ones((COUNT,4),dtype=bool)
    words[0,1] = False
    assert counts(words).tolist()==[COUNT,COUNT-1,COUNT,COUNT,COUNT,COUNT-1,GROUPS]
    words[4,2] = False
    assert counts(words).tolist()[-3:]==[COUNT-1,COUNT-2,GROUPS-1]
    z = {key:np.array([600,0,700,700]) for key in MODES}
    assert not any(grades(z).values())
    for k in MODES:
        z[k][0] = 700
        if "_one_" in k or "_rand_" in k:
            z[k][:] = 200
    z["edit_top_out"][1] = 192
    assert all(grades(z).values())
    z["ask_drop_in"][3] = 623
    z["edit_top_out"][1] -= 1
    assert {k for k,v in grades(z).items() if not v}=={"I","C"}
    print("Grouped counts, sign, exact integer limits and baseline checks passed.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",choices=tuple(FACTORY),default="PW1")
    parser.add_argument("--export",action="store_true")
    a = parser.parse_args()
    fixtures()
    report(a.source,a.export)
    if not a.export and a.source=="PW1" and (HERE/"results"/"PWX"/"second.txt").exists():
        report("PW1R")
