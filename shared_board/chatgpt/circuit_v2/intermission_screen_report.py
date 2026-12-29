"""Only count a correct spoken answer when it also appears on the rendered desk."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import intermission_screen as run
import intermission_screen_counts as public
from intermission_screen import restored, folder, sha, pin, setup, optical, deck
from frontrow_report import trial
from loom_counts import rows
from report import output


def export(h, i):
    d = folder(h, i)
    cfg, paired = restored(h, i)
    grades = {q["n"]:q for q in rows("records","intermission")
              if q["seed"] == i and q["arm"] == "coupled"}
    controls = [r for r in rows("visits","frontrow") if r["seed"] == i]
    forward = [r for r in rows("visits","gangway") if r["seed"] == i]
    trials, lines = [], []
    for j, (n, (x,y)) in enumerate(zip(optical(),paired,strict=True)):
        t = run.base.pictures(i)[j]
        case = deck(i)[n]
        data = x["proof"]
        history = data["history"]
        assert all(z["reply"]["state"] == w["before"] for z,w in zip(history,history[1:]))
        direct = run.read(run.hear.path(d,"coupled",n,"exam"))
        r = grades[n]
        assert direct["digest"] == r["digest"]
        assert history == direct["proof"]["data"]["history"]
        which = {role:q for (role,_),q in zip(case["turns"],history,strict=True)}
        story = which["story"]["reply"]
        bits = {k:r[k] for k in public.BITS}
        proper = int(bool(story["text"] and story["ended"] and not story["attempts"]))
        narrative = int(proper and all(bits.values()))
        log = [trial(i,j,n,k,t,z,history[k],dict(narrative=narrative)) for k,z in enumerate(data["turns"])]
        lines.extend(log)
        pressure = data["internal"]
        assert 2 <= pressure["size"] == len(pressure["gap"]) <= 6
        trials.append(dict(seed=i,j=j,index=n,task=data["task"],logs=pin(log),count=len(log),
                   snapshot=data["snapshot"],file=data["file"],saved_gain=data["saved_gain"],
                   exam=x["stamp"],repeat=sha(run.path(d,j,"restore")),ms=round(x["seconds"]*1000),
                   again=round(y["seconds"]*1000),reader=pin(history),gates=pin(pressure),
                   internal=int(min(pressure["gap"])>1.e-6),
                   selected=int(which["route"]["order"]==2+int(case["scene"]=="far")),
                   observed=data["observed"],nonzero=data["nonzero"],maximum=data["maximum"],
                   trace=data["pulse"],proper=proper,card=r["signature"],speech=r["digest"],
                   narrative=narrative,**bits))
    model = dict(seed=i,pack=cfg["pack"],live=cfg["author"],n=cfg["n"],cfg=pin(cfg),
                 code=cfg["script"],control=pin(controls),forward=pin(forward),
                 neutral=sha(run.path(d,0,"screen")),trials=pin(trials))
    return dict(models=[model], trials=trials, lines=lines)


def report(h):
    setup()
    table = {k:[] for k in public.RAW}
    for i in (1,2,3):
        if not (h/run.hear.ROOT/str(i)/"restore_0.json").is_file(): continue
        for k, group in export(h, i).items(): table[k].extend(group)
    table.update(public.total(**table))
    for k, group in table.items():
        output(f"{public.PUBLIC}_{k}_001.csv",group)
        assert list(rows(k,public.PUBLIC)) == group
    public.verify()


if __name__ == "__main__": report(Path(sys.argv[1]))
