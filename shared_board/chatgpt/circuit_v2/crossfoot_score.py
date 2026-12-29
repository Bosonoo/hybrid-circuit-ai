"""Recount completed CROSSFOOT exams against Fork. Read-only, no trial writes."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crossfoot_run as driver
from barter_cases import pin
from barter_counts import compare, one_arm, training, KEYS

CONTROLS = ("fork", "focus", "local")
CONDITIONS = (*CONTROLS, "joint")


def development(seed, panels):
    """Return the paired development comparisons. Never award retention or promotion."""
    assert set(panels) == set(CONDITIONS)
    comparisons = []
    for arm in CONDITIONS:
        assert len(panels[arm][0]) == 192 and len(panels[arm][1]) == 96
        assert [r["panel"] for r in panels[arm][1]] == ["familiar"]*48 + ["recast"]*48
    for earlier in CONDITIONS:
        before, original = panels[earlier]
        for arm in CONDITIONS:
            if earlier == arm:
                continue
            after, new = panels[arm]
            assert all(tuple(u[k] for k in KEYS) == tuple(v[k] for k in KEYS)
                       for u, v in zip(before, after, strict=True))
            scores = list(compare(seed, earlier, arm, original, new))
            changes = {(s["panel"], s["measure"]): s for s in scores}
            recast = changes["recast", "counts"]
            active_lost = sum((x["live"] & ~y["live"]).bit_count() for x, y in zip(before, after))
            new_starts = sum(y["raw"] and not x["raw"] for x, y in zip(before, after))
            invalid = sum(y["bad"] for y in after)
            quiet_failures = sum(1 - y["silent"] for y in after)
            retained = all(changes[p, key]["net"] >= 0 for p in ("familiar", "recast")
                           for key in ("roles", "operands"))
            ok = (recast["net"] >= 6 and recast["spoils"] <= 2
                  and changes["familiar", "counts"]["net"] >= 4
                  and changes["recast", "complete"]["net"] >= 3 and retained
                  and invalid == new_starts == quiet_failures == active_lost == 0)
            comparisons.append(dict(arm=arm, baseline=earlier, scores=scores,
                                    active_lost=active_lost, new_starts=new_starts, invalid=invalid,
                                    quiet_failures=quiet_failures, preserved_prerequisites=retained,
                                    pair_criterion=ok))
    tests = [r for r in comparisons if r["arm"] == "joint"]
    return dict(seed=seed, comparisons=comparisons,
                joint_development=all(x["pair_criterion"] for x in tests),
                prior_companion_gates="separate", promoted=False)


def complete(root, i, name):
    # Never create the paths of missing arms just to score them.
    base = root / ("v2barter30" if name == "fork" else driver.STUDY) / str(i) / name
    for filename in ("fit/check.json", "fit/pre.json", "fit/fit.json", "fit/step100.pt",
                     "fit/step640.pt", "answers/model.json", "answers/exam.json", "answers/repeat.json"):
        driver.obj.regular(base / filename)


def gather(root, seed):
    for name in CONDITIONS:
        complete(root, seed, name)
    import barter_report as report
    report.setup()
    panels, facts, control = {}, {}, None
    for name in CONDITIONS:
        with driver.variant(report.fit, report.trial, root, seed, name, False) if name != "fork" else nullcontext():
            with patch.object(report, "room", report.trial.room):
                model, visits, answers, config = report.gather(root, seed, "fork")
                meta, steps = report.learned(root, seed, "fork", config)
                fit = report.fit.workspace(root, seed, "fork")
                cfg = report.verify(fit / "check.json")["cfg"]
                assert ("crossfoot" in cfg) == (name != "fork")
                if name != "fork":
                    extra = cfg["crossfoot"]
                    assert extra == config["crossfoot"]
                    assert (extra["arm"], extra["weight"]) == (name, driver.obj.WEIGHT)
                    assert extra["driver"] == report.sha(Path(driver.__file__))
                    assert extra["loss"] == report.sha(Path(driver.obj.__file__))
                    assert extra["contract"] == report.sha(Path(driver.obj.divergence.__code__.co_filename))
                    assert extra["control"] == facts["fork"]["configuration"]
                list(training(model, meta, steps))
                exposure = pin([[s[k] for k in ("sample", "live", "ticks", "pieces", "starts")] for s in steps])
                ref = (meta["course"], meta["parent"], meta["start"], meta["cache"], exposure)
                if name == "fork":
                    control = ref
                assert ref == control
                trials, groups, totals = one_arm(model, visits, answers)
                panels[name] = trials, groups
                totals = [dict(row, arm=name) for row in totals if row["first"] == -1]
                facts[name] = dict(author=model["author"], exam=model["exam"], exposure=exposure,
                                   configuration=pin(cfg), totals=totals,
                                   replay=meta["replay"], peak=meta["peak"], fit_ms=meta["fit_ms"])
    return dict(development(seed, panels), evidence=facts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("seed", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    root = args.home.absolute()
    driver.require_space(root)
    print(json.dumps(gather(root, args.seed), allow_nan=False, sort_keys=True))
