"""CALICOR paired responses and trajectory receipts. Never export any generated prose."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study_volumes import split
import calicor_read as study
from calicor_read import r,c,d,w,m,torch,travel
import report
from test_calicor_public import grade


def collect(home, t, i, a, tok, ids):
    dest = home/f"v2calicor{i}"/a
    other = d.root(home,i)
    tag = dict(seed=i,arm=a)
    plan = w.read(other/"plan.json")
    assert plan["code"] == d.material() and plan["deck"] == d.DECK == c.verify()
    if a in m.MODES:
        if not (dest/"fit.json").is_file():
            return
        for k,v in plan["data"].items():
            assert w.digest(other/k) == v
        pre,fit = [w.read(dest/name) for name in ("pre.json","fit.json")]
        ref = w.digest(dest/"fit.json")
        spec = fit["spec"]
        assert spec == m.config(home,i,a,plan,spec["plain"]["fixed"]) == pre["spec"]
        assert spec["plain"] == w.read(other/"plain"/"fit.json")["spec"]
        assert fit["history"][:110] == pre["history"] and fit["offset"]==100 and fit["restored"]==10
        assert fit["combined"] == w.digest(dest/"writer.f32")
        meta = w.read(dest/"step100.json")
        assert meta["proof"] == fit["history"][99]["proof"]
        assert meta["file"] == w.digest(dest/"step100.pt") and meta["history"] == w.stamp(fit["history"][:100])
        assert meta["spec"] == w.stamp(spec)
        assert all(z["checks"]["changed"]==0 for z in (fit,pre))
        assert sum(z["labels"] for z in fit["history"])==plan["labels"]
        assert sum(z["old_labels"] for z in fit["history"])==plan["rehearsal"]
        t["fit"].append(dict(**tag,active=w.AMOUNT,whole=fit["combined"],file=ref,pre=w.digest(dest/"pre.json"),
                 split=w.digest(dest/"step100.json"),plan=w.stamp(plan),spec=w.stamp(spec),
                 identical=min(z["checks"]["identical"] for z in (fit,pre)),resumed=1,
                 changed_early=fit["changes"]["earlier"],changed_tail=fit["changes"]["plain"],
                 heat=max(z["maximum"] for z in (pre,fit)),peak=max(z["peak"] for z in (pre,fit)),
                 seconds=sum(z["elapsed"] for z in (pre,fit))))
        for z in fit["history"]:
            t["history"].append(dict(**tag,**{k:z[k] for k in ("step","labels","old_labels","rate",
                         "lower_rate","source","rehearsal","loss","norm")},receipt=w.stamp(z)))
        source = dest
    else:
        source = other/a
        if not (dest/"repeat.json").is_file():
            return
        ref = w.digest(source/"fit.json" if a=="plain" else home/f"v2blueleaf{i}"/"calibration.json")
        prev = w.read(source/"exam.json")["proof"]
        assert prev == w.read(source/"repeat.json")["proof"] and prev["source"] == ref
    if not (dest/"repeat.json").is_file():
        return
    proof = w.read(dest/"exam.json")["proof"]
    assert proof == w.read(dest/"repeat.json")["proof"]
    assert proof["code"] == study.code() and proof["source"] == ref and proof["schedule"] == w.stamp(plan)
    assert proof["writer"] == (fit["combined"] if a in m.MODES else prev["writer"])
    step = proof["step"]
    words = w.read(source/"outputs.json")
    assert proof["file"] == w.digest(source/"outputs.json") and proof["responses"] == w.stamp(words)
    book = w.read(home/f"v2seafoldcourse{i}"/"queries.json")
    assert proof["mask"] == w.stamp(book) and proof["input"] == w.stamp(list(r.prepare(i,ids)))
    groups,flags = r.grade.check(words["swatches"],tok,book["legal"],c.sw.tag(i,a,step))
    assert w.stamp(groups) == proof["groups"] and w.stamp(flags)==proof["flags"]
    assert dict(c.sw.analyse(flags,c.sw.tag(i,a,step))) == proof["counts"]
    actions = r.grade_writing(words["writing"],i,tok,book["legal"])
    assert w.stamp(actions) == proof["actions"] and r.r.totals(words["older"]) == proof["legacy"]
    daily = w.read(source/f"ordinary{step}_exam.json")["proof"]
    assert daily == w.read(source/f"ordinary{step}_repeat.json")["proof"]
    dailyfile = source/f"ordinary{step}_answers.json"
    whole = w.read(dailyfile)
    assert w.stamp(daily)==proof["daily"] and daily["whole"]==proof["writer"]
    assert r.daily.totals(whole)==daily["summary"] and w.digest(dailyfile)==daily["file"]
    visits = []
    for j in range(16):
        for h,v in enumerate(whole[str(j)]["rows"]):
            visits.append(dict(**tag,case=j*12+h,**{k:v[k] for k in
                ("kind","i","twin","attempts","first","exact","final","complete","failure","unwanted")}))
    fire = proof["fire"]
    raw = w.read(dest/"voices.json")
    assert fire["file"] == w.digest(dest/"voices.json") and fire["contents"] == w.stamp(raw)
    items = travel.grade(raw,tok,torch.tensor(book["legal"],dtype=torch.bool))
    assert fire["items"] == items and fire["summary"]==travel.totals(items)
    tasks = dict(outcomes=flags,answers=[dict(**tag,**z) for z in actions],visits=visits,
                 retention=[dict(**tag,**z) for z in words["older"]["old"]],
                 stories=[dict(**tag,**{k:z[k] for k in ("j","swap","words","form","cause","stated",
                   "both","unsolicited","long","tool","effect","remembered","quiet","ended")}) for z in items])
    for k,values in tasks.items():
        t[k].extend(values)
    t["runs"].append(dict(**tag,writer=proof["writer"],plan=w.stamp(plan),source=ref,code=w.stamp(proof["code"]),
                 exam=w.digest(dest/"exam.json"),repeat=w.digest(dest/"repeat.json"),output=proof["file"],
                 story=fire["file"],ordinary=daily["file"],**{k:c.b.digest(v) for k,v in tasks.items()}))


def emit(home):
    t = defaultdict(list)
    tok = r.Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids = r.b.encoder(home)
    for i in (1,2,3):
        if (d.root(home,i)/"plan.json").is_file():
            for a in study.ARMS:
                collect(home,t,i,a,tok,ids)
    grade(t)
    for name,rows in t.items():
        size = 2000
        for j in range(0,len(rows),size):
            report.output(f"calicor_{name}_{1+j//size:03d}.csv", rows[j:j+size])
    print("CALICOR",len(t["runs"]),[(v["seed"],v["arm"],v["named"],v["sets"],v["everyday"],
                                   v["formed_cause"]) for v in t["summary"]])


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(split(*map(Path,sys.argv[1:3])))
