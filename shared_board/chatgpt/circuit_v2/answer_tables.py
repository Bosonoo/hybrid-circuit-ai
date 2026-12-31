"""Recreate displays for the recurrent writer and alphabet study using public tables only.

Use in addition to, not in place of, the certificate and source checks.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkrelay_count as public

MILE = tuple(product((1, 2, 3), ("named", "implied")))
SPUR = tuple(product((1, 2, 3), ("agree", "vary")))
CHANNELS = ("trace", "half", "center", "text", "clear", "cold")


@lru_cache(None)
def data(name):
    return public.rows(*name.split("_")[::-1])


def subset(study, **fields):
    return [row for row in data(study)
            if all(str(value) == row[key] for key, value in fields.items())]


def single(study, **fields):
    row, = subset(study, **fields)
    return row


def pull(d, keys):
    return [int(d[k]) for k in keys.split()]


def total(group, keys):
    return [sum(int(row[k]) for row in group) for k in keys.split()]


def tags(i, a):
    return [a.capitalize(), i]


def learn(out):
    basics, rescue, gains, traces, cuts, expose = [], [], [], [], [], []
    for i, a in MILE:
        z = dict(seed=i, arm=a)
        name = tags(i, a)
        legs = single("milepost_more", **z, form=0)
        h, p, t = [single("milepost_follow", **z, branch=k)
                   for k in ("there", "take", "interrupted")]
        lives = [single("milepost_new", **z, form=k)
                 for k in ("seen", "next", "place")]
        assert all(r["complete_pairs"] == "0" for r in lives)
        basics.append(name+pull(legs, "correct")
                      + pull(h, "first next_correct first_and_next both_pairs")
                      + pull(p, "next_correct both_pairs")+pull(t, "next_correct"))
        x = dict(**z, prompt="live")
        rows = [single("cabshift_allocation", **x, state=g)
                for g in ("bottom", "upper", "rivet", "rolling", "goal", "pen")]
        d = single("cabshift_decisions", **z, state="pen")
        repairs = single("inkveil_effects", **x, intervention="empty")
        g = rows[-1]
        assert g["restore_one"] == repairs["correct"]
        rescue.append(name+pull(g, "cold intact restore_one carry_only")
                      + pull(repairs, "repairs spoils")+pull(d, "candidate"))
        margins = [int(s["orders_720"]) for s in rows]
        delta = int(g["cold"])-int(g["intact"])
        assert sum(margins) == 720*delta
        gains.append(name+[f"{v/720:.2f}" for v in margins]+[delta])
        w = single("inkveil_runs", **z)
        diff = float(w["smallest"])
        fraction = 1.-float(w["spread"])/float(w["power"])
        phases = single("inkveil_decisions", **z)
        assert int(w["distinct"]) == 253 and diff > 0.
        traces.append(name+[f"{diff:.4f}", f'{float(w["separation"]):.4f}',
                            f"{fraction*100:.3f}"]+pull(phases, "valid identical"))
        count = {r["intervention"]: int(r["correct"])
                 for r in subset("inkveil_effects", **x)}
        cuts.append(name+[count[k] for k in
                          ("native", "empty", "rest", "mean", "half", "residual")]
                    +pull(phases, "centring common"))
        implicit = {r["intervention"]: int(r["correct"])
                    for r in subset("inkveil_effects", **z, prompt="there")}
        expose.append(name+[d[k] for d in (count, implicit)
                            for k in ("sham", "mute", "word", "context")])
    out.update(pbasic=basics, prescue=rescue, pgains=gains, ptraces=traces,
               pcuts=cuts, pexpose=expose)


def alphabet(out):
    ranks, hands, shifts, margins, rows, raw, blocked = [], [], [], [], [], [], []
    clinical, origin, controls, widths, reach = [], [], [], [], []
    for i, a in MILE:
        z = dict(seed=i, arm=a)
        name = tags(i, a)
        b = single("inkrelay_decisions", **z)
        assert b["primary"] == b["contrast"] == b["limited"] == "1"
        assert pull(b, "valid same distinct") == [270, 270, 253]
        def score(ch, stage="complete"):
            return single("inkrelay_summary", **z, stage=stage, channel=ch)
        tr, half, center, text, clear, cold = [score(k) for k in CHANNELS]
        conflict = score("conflict")
        ranks.append(name+pull(tr, "direct local")+pull(text, "direct local")
                     +pull(clear, "direct local")+pull(cold, "direct local"))
        hands.append(name+pull(tr, "target oracle oracle_pairs")
                     +pull(text, "target oracle oracle_pairs")
                     +pull(clear, "target oracle"))
        controls.append(name+pull(conflict, "direct valid constant all_right none")
                        +pull(conflict, "oracle oracle_pairs"))
        for channel in ("trace", "text", "clear"):
            y = score(channel)
            u = single("replyseal_summary", **z, channel=channel, panel="all")
            assert pull(u, "fixed common service after") == pull(y, "direct common service local")
            assert pull(u, "actual oracle") == pull(y, "target oracle")
            if channel in ("trace", "text"):
                shifts.append([channel.capitalize()]+name
                              +pull(u, "fixed common service ahead after"))
            if channel in ("text", "clear"):
                origin.append([channel.capitalize()]+name
                              +pull(u, "actual choose oracle good possible perfect"))
            if channel in ("trace", "clear"):
                parts = [single("inkrelay_parts", **z, channel=channel,
                                stage="complete", panel=d)
                         for d in ("practice", "monitor", "reserved")]
                assert [int(s["trials"]) for s in parts] == [3254, 1234, 1722]
                assert sum(int(s["hits"]) for s in parts) == int(y["direct"])
                blocked.append([channel.capitalize()]+name
                               +[v for r in parts for v in pull(r, "hits invalid")])
        c = single("inkrelay_changes", **z, initial="text", final="clear", stage="complete")
        h = single("inkrelay_changes", **z, initial="half", final="center", stage="complete")
        margins.append(name+pull(c, "repair spoil")
                       +pull(half, "direct local")+pull(center, "direct local")
                       +pull(h, "repair spoil"))
        census = single("inkrelay_ranges", **z, channel="trace", stage="complete")
        nums = [int(census[f"n{k}"]) for k in range(24)]
        assert sum(nums) == 270 and sum(k*n for k, n in enumerate(nums)) == int(tr["local"])
        rows.append(name+nums[:4]+[sum(nums[4:]), max(k for k,n in enumerate(nums) if n)]
                    +pull(tr, "valid constant"))
        raw.append(name+[v for k in ("unmasked", "permitted", "complete")
                         for v in pull(score("trace", k), "direct local valid")])
        clinical.append(name+[v for label in ("trace", "text", "clear")
                              for v in pull(score(label), "direct local")])
        for channel in ("trace", "text", "clear", "cold"):
            all_rows = subset("replyseal_width", **z, channel=channel)
            def width(crit, cut, field="maximum"):
                r, = [r for r in all_rows if r["criterion"] == crit
                      and F(int(r["num"]), int(r["den"])) == cut]
                return int(r[field])
            if channel in ("trace", "clear"):
                widths.append([channel.capitalize()]+name+
                              [width(crit, F(4,5), attr)
                               for crit in ("pooled", "minimum", "branches")
                               for attr in ("direct", "maximum")])
            reach.append([channel.capitalize()]+name+
                         [width("pooled", cut) for cut in (F(1,2), F(4,5), F(9,10), F(19,20), 1)])
    out.update(pmain=ranks, pact=hands, pclock=shifts, pcross=margins, prange=rows,
               praw=raw, pparts=blocked, pshow=clinical, porigin=origin, pconflict=controls,
               pwidth=widths, ptrend=reach)

def example(out):
    # First two visits in file order, then the full square of success counts.
    H = subset("milepost_onward", seed=1, arm="implied")
    assert len(H) == 270
    paths = []
    services = []
    for j, r in enumerate(H):
        assert int(r["j"]) == j
        start, u, middle = public.ROUTES[2][int(r["first_i"])]
        m, v, end = public.ROUTES[2][int(r["next_i"])]
        assert middle == m
        paths.append([start, u, middle, v, end, int(r["first"])])
        services.append(v)
    out["pexample"] = [paths[j]+[int(H[j]["there"])] for j in range(2)]
    combined = []
    moments = []
    for channel in ("trace", "text", "clear"):
        cells = [[0]*23 for i in range(23)]
        panel = subset("inkrelay_items", seed=1, arm="implied", channel=channel)
        assert len(panel) == 270
        weighted = Counter()
        for j, z in enumerate(panel):
            assert int(z["j"]) == j
            y = public.decode(z["complete"])
            for d, dest in enumerate(y):
                if dest >= 0:
                    orig = public.INVERSE[services[j], dest]
                    cells[orig][d] += 1
                    weighted[orig, d] += 1
            if j < 2:
                moments.append([channel, j]+y)
        total = single("inkrelay_summary", seed=1, arm="implied",
                       channel=channel, stage="complete")
        assert sum(cells[d][d] for d in range(23)) == int(total["direct"])
        assert sum(map(sum, cells)) == int(total["valid"])
        assert all(cells[i][d] == weighted[i, d] for i, d in product(range(23), repeat=2))
        combined.append(cells)
    out.update(pmat=combined, pbranch=moments)


def supervised(out):
    foot, build = [], []
    for i in (1, 2, 3):
        y = subset("footbridge_status", seed=i)
        assert len({tuple(s[k] for k in ("span", "stage", "bias")) for s in y}) == 1
        z = single("footbridge_status", seed=i, arm="mapped")
        value = f'{float(z["bias"]):.2f}' if z["bias"] else "—"
        build.append([i, f'{float(z["step1024"]):.4f}', f'{float(z["span"]):.4f}', value, z["stage"]])
    for arm in ("mapped", "rotated", "average"):
        for form in ("there", "take"):
            x = single("footbridge_access", seed=1, arm=arm, form=form)
            foot.append([arm.capitalize(), form]+pull(x, "first second complete_pairs explicit switch_pairs"))
    out.update(pbuild=build, pfoot=foot)

def mixed(out):
    component, changes, branch, older, cost = [], [], [], [], []
    cols = ("first", "there", "live", "redirect", "all_there", "all_take", "all_forms")
    for i, arm in SPUR:
        z = dict(seed=i, mode="actual")
        side = "before" if arm == "agree" else "after"
        tag = tags(i, arm)
        def points(k, unit="pair", mode="actual"):
            return single("spurtrack_paired", seed=i, mode=mode, field=k, unit=unit)
        score = [int(points(k)[side]) for k in cols]
        component.append(tag+score)
        for field in ("first", "there", "live", "redirect", "take"):
            v = single("spurtrack_answers", **z, arm=arm, branch=field)
            assert int(v["correct"]) == int(points(field, "history")[side])
            assert sum(pull(v, "correct wrong tie premature invalid")) == 270
        branch.append(tag+[int(points(k, "history")[side]) for k in
                           ("first", "there", "live", "redirect", "common",
                            "old_destination", "switched_early")]
                      +[int(points("all_there", mode="raw")[side])])
        if arm == "agree":
            c = []
            for key in ("there", "live", "redirect", "all_there"):
                c.extend(pull(points(key), "repairs spoils"))
            changes.append([i]+c)
            for group in ("ordinary", "user_wait", "worker", "worker_wait",
                          "story", "story_wait", "report_wait", "interrupt"):
                item = single("spurtrack_retention", seed=i, family=group)
                older.append([i, group]+pull(item, "n before after repairs spoils"))
    for name, keys in (("milepost", MILE), ("spurtrack", SPUR)):
        for i, a in keys:
            r = single(name+"_runs", seed=i, arm=a)
            assert pull(r, "steps size active state") == [1024, 52464160, 4524288, 28197]
            cost.append(tags(i, a)
                        +[f'{float(r[t]):.1f}' for t in ("practice", "evaluation")]
                        +pull(r, "hot")+[f'{int(r["peak"])/2**20:.1f}'])
    out.update(pmixed=component, pchange=changes, pbranching=branch,
               polder=older, pcost=cost)
def norm(value):
    if isinstance(value, list):
        return list(map(norm, value))
    text = str(value)
    return text.replace("−", "-").replace(",", "") if text[0] in "−0123456789" else text


def build():
    out = {}
    learn(out)
    alphabet(out)
    example(out)
    supervised(out)
    mixed(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    options = parser.parse_args()
    dataset = build()
    if not options.check:
        print(json.dumps(dataset, sort_keys=True))
        return
    meta = json.loads(options.check.read_bytes())
    found = set()
    for key, obj in meta.items():
        for name, table in obj.get("support", {}).items():
            assert norm(dataset[name]) == norm(table), name
            found.add(name)
        declared = obj.get("checked")
        if not declared:
            continue
        field = "data" if "heads" in obj else "values"
        assert norm(dataset[declared]) == norm(obj[field]), key
        found.add(declared)
    assert found == set(dataset), sorted(set(dataset)-found)
    print(len(found), "display data blocks matched")


if __name__ == "__main__":
    assert __debug__ and sys.flags.isolated
    main()
