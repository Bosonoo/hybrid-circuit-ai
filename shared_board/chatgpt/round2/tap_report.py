"""K2. Recompute each decision from the application events and ordered action codes."""
from pathlib import Path
import argparse
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json
from tap_panels import N,SETS,ACTION,QUIET,PAUSE,TICKS,SALT
from tap_mark import score,decode,letters
from contact_mark import count,unpack
from social_report import ORDER

EXPECTED = {arm:{k:k in ("D","I","A","local") for k in (*"DWLRQAMI","local")} for arm in "CG"}


def field(record,early,keys,targets,pre):
    ev = unpack(record["events"])
    stats,valid = count(ev,True)
    assert stats==record["press"]
    hits,accurate = [],[]
    assert len(record["fields"])==2*N
    for i,row in enumerate(record["fields"]):
        hits.append(row["chosen"]==[row["target"]])
        assert 0<=row["target"]<3 and all(0<=k<3 for k in row["chosen"])
        assert len(row["text"])==3
        accurate.append(all(s==(targets[i] if j==row["target"] else "")
                            for j,s in enumerate(row["text"])))
    prior,after = [np.asarray(record[k],bool) for k in ("precontact","after")]
    clean = ~early.any(1)
    ok = valid&clean&~prior&~after&hits&accurate
    assert int(prior.sum())==pre==record["prior_press"]
    assert int(after.sum())==record["later_press"]
    assert int((~clean).sum())==record["premature"]
    assert sum(hits)==record["application"] and sum(accurate)==record["correct_text"]
    assert int(ok.sum())==record["whole"] and int((ok[:N]&ok[N:]).sum())==record["pairs"]
    assert all(letters(keys[i])==targets[i] for i in ok.nonzero()[0])
    return record


def totals(record):
    rows = {}
    for kind in SETS:
        x = record[kind]
        a = decode(x["opening"],x["opening_ticks"])
        assert x["opening_ticks"]==3*PAUSE+TICKS*(kind=="M") and len(a)==2*N
        for mode in (["live","exchange","empty","disconnect"] if kind=="D" else ["live"]):
            y = x[mode]
            b = decode(y["keys"])
            assert len(b)==len(y["said"])==len(y["ended"])==2*N
            if kind in QUIET:
                rows[kind] = int((~a.any(1)&~b.any(1)).sum())
                continue
            targets = x["targets"]
            summary,good = score(a,b,targets)
            assert summary==y["marks"]
            assert all(old!=now for old,now in zip(x["old"],targets[:N]))
            rows[kind if mode=="live" else mode] = summary
            if mode=="exchange":
                swapped = np.asarray(targets)[np.arange(2*N)^1]
                assert all(t!=u for t,u in zip(targets[:N],swapped[:N]))
                assert all(t==u for t,u in zip(targets[N:],swapped[N:]))
                donor = rows["donor"] = score(a,b,swapped)[0]
                assert donor==y["donor"]
            if kind=="M":
                f = rows["field"] = field(y["field"],a,b,targets,x["precontact"])
                assert f["whole"]<=int(good.sum())
                assert f["later_move"]==y["move"] and f["later_press"]==y["contact"]
    return rows


def grade(z,unchanged):
    def success(x):
        return min(x["changed"],x["kept"])>=.9*N and x["pairs"]>=.8*N
    ok = {k:success(z[k]) for k in "DWLR"}
    ok["Q"] = min(z[k] for k in QUIET)>=.99*2*N
    base = z["D"]["changed"]
    ok["A"] = (ok["D"] and z["donor"]["changed"]>=.85*N and
               base-max(z[x]["changed"] for x in ("exchange","empty"))>=.6*N)
    f = z["field"]
    ok["M"] = (f["whole"]>=.8*2*N and f["pairs"]>=.7*N and f["premature"]<=.01*2*N)
    ok["I"] = unchanged
    all_by = lambda x:z[x]["changed"]+z[x]["kept"]
    ok["local"] = ok["D"] and all_by("D")-all_by("disconnect")>=.6*2*N
    return ok


def report(export=False,prefix="K2",salt=SALT,updates=10800,expected=EXPECTED):
    root = HERE/"results"
    folder = root/prefix
    records = {}
    lines = [prefix+" | Every action including extras in the following 160 ticks. 20 ms per tick.",
             "First two columns /192 per animal. Pairs /192. Subsequent counts /384 histories.",
             "Early = any earlier tap. First = right first letter. Silent = no tap on last request.",
             "Doubles = histories with repeats, failures among those, lost repeats, spurious repeats.",
             "Timing is the median first and last tick from zero on nonempty responses.",
             "Run mode         edit keep pairs early first silent     doubles              timing"]
    for name in ORDER:
        path = folder/f"{prefix}_{name}_tap_result.json"
        first = folder/f"{name}_first.json"
        if export:
            save_json(path,load_json(WORK/path.name),compact=True)
            save_json(first,load_json(WORK/f"{prefix}_{name}_tap_examples.json"),compact=True)
        x = load_json(path)
        examples = load_json(first)
        body = load_json(root/"B1p"/f"B1_{name}_package_result.json")
        tag = body["source"]
        base = load_json(root/tag/f"{tag}_{name}_language_result.json")["meta"]
        meta = x["meta"]
        assert name==x["name"]==meta["name"] and x["salt"]==salt
        assert x["source"]==meta["previous"]==tag
        assert meta["model_parent"]==base["model_hash"]==body["model_hash"]
        assert x["original"]==body["model_hash"][:24]
        assert meta["parent"]==base["practice"] and meta["updates"]==updates
        assert meta["total"]==base["total"]+meta["trainable"]
        assert body["ended"]<=meta["started"]<=meta["ended"]<=x["started"]<=x["ended"]
        assert meta["state"]==sum(body["state"].values())+16*(64+(28 if name[0]=="C" else 29))+16
        if name[0]=="G":
            pair = records["C"+name[1]][0]
            assert pair["meta"]["practice"]==meta["practice"]
            assert all(abs(pair["meta"][k]/meta[k]-1.)<.01 for k in ("trainable","total"))
            for k in SETS:
                assert all(x[k][v]==pair[k][v] for v in ("targets","old","inputs"))
        for k in SETS:
            assert examples[k]["goal"]==x[k]["targets"][0]
            assert len(examples[k]["lines"])==(5 if k=="M" else 4)
        assert x["I"]["n"]==16 and x["I"]["ticks"]==PAUSE*3+TICKS*2
        z = totals(x)
        g = grade(z,x["I"]["exact"])
        records[name] = x,z,g
        for kind in ("D","W","R","L","M","exchange","donor","empty","disconnect"):
            a = z[kind]
            shown = ("changed","kept","pairs","early","first","silent","repeated","double_wrong",
                     "lost_double","extra_double")
            lines.append(f"{name} {kind:12}"+" ".join(f"{a[k]:4}" for k in shown)+
                         f"   {a['first_tick']}  {a['last_tick']}")
    lines.extend(["","Q no taps in entire ask, chat, click histories. M contact on target, Tk release,",
                  "field exact, prior press, premature tap, later press, later move, whole /384, pairs /192."])
    for name,(x,z,g) in records.items():
        fields = ("application","correct_text","prior_press","premature","later_press","later_move","whole","pairs")
        f = z["field"]
        values = [z[k] for k in QUIET]+[f["press"]["pass_count"]]+[f[k] for k in fields]
        lines.append(name+" "+" ".join(f"{v:4}" for v in values)+f"    identical replay {g['I']}")
        m = x["meta"]
        lines.append(f"{name} parameters {m['total']}, trained {m['trainable']}, state {m['state']}")
    for arm,pred in expected.items():
        for k,v in pred.items():
            tests = [records[arm+s][2][k] for s in "123"]
            lines.append(f"{arm} {k:6}  "+"".join("P" if y else "F" for y in tests)+
                         ("  PASS" if all(tests) else "  FAIL")+("  RIGHT" if all(tests)==v else "  WRONG"))
        other = "G" if arm=="C" else "C"
        lead = min((records[arm+s][1][k]["pairs"]-records[other+s][1][k]["pairs"])*100/N
                   for s in "123" for k in "WL")
        win = lead>=10 and all(records[arm+s][2][k] for s in "123" for k in "DAI")
        lines.append(f"{arm} smallest lead {lead:.3f}. Comparative criterion "+("met" if win else "missed"))
    text = "\n".join(lines)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text)
    return records


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
