"""RECALLWATCH. Match public writing trajectories to direct answers and elected inspection."""
import argparse
import csv
import hashlib
import io
from collections import defaultdict
from pathlib import Path
from itertools import product

HERE = Path(__file__).resolve().parent
ACTORS = ("onceballadlarge", "barebriefbase", "bareequalres")
FIT = ("actor", "seed", "course")
DRAW = ("panel", "draw", "j")
GROUPS = tuple(product(ACTORS, "123", ("open", "early")))
CUTS = ("32", "256", "1024", "4096")


def demand(cond, *details):
    if not cond:
        raise ValueError(details)


def only(root, name, extra=(), keep=lambda r: True):
    tab = {}
    files = sorted(root.glob(name + "_[0-9][0-9].csv"))
    demand(files, "missing", name)
    for p in files:
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if not keep(r):
                    continue
                if name.startswith("bookend_"):
                    r.setdefault("course", "open")
                key = tuple(r[k] for k in FIT + extra)
                demand(key not in tab and key[:3] in GROUPS, name, key)
                tab[key] = r
    return tab


def same(a, b, *fields):
    for item in fields:
        x, y = (item, item) if isinstance(item, str) else item
        demand(a[x] and a[x] == b[y], x, y)


def tables(root):
    def name(r):
        return r["target"] == "name"
    return dict(
        end=only(root, "endpaper_qualification"),
        port=only(root, "foreleaf_decisions"),
        hand=only(root, "bookend_final"),
        end_cfg=only(root, "endpaper_settings"),
        port_cfg=only(root, "foreleaf_settings"),
        hand_cfg=only(root, "bookend_settings"),
        histories=only(root, "endpaper_items", DRAW, lambda r: r["transfer"] == "1"),
        tapes=only(root, "endpaper_traces", DRAW[:2]),
        reads=only(root, "foreleaf_sources", DRAW[:2]),
        choices=only(root, "foreleaf_choices", DRAW,
                     lambda r: name(r) and r["transfer"] == "1"),
        answers=only(root, "foreleaf_cases", DRAW + ("arm",),
                     lambda r: name(r) and r["panel"] in ("return", "single")),
        visits=only(root, "bookend_visits", DRAW))


def outcomes(t, k, data, hand):
    choice = t["choices"][k]
    same(data, choice, "valid", "pieces", ("name4096", "direct"))
    demand(choice["unchanged"] == data["same_name4096"] == "1", k)
    tape = t["tapes"][k[:-1]]
    same(tape, t["reads"][k[:-1]], ("end", "state"))
    result = dict(shifted=int(choice["extended"] != data["eligible"]),
                  distinct=int(choice["distinct"]))
    direct = int(choice["direct"])
    for arm in ("direct", "chosen", "probability", "own", "blank", "other"):
        r = t["answers"][k + (arm,)]
        good = int(r["correct"])
        repair, harm = good * (1-direct), direct * (1-good)
        look = int(r["inspected"])
        demand((repair, harm) == (int(r["repair"]), int(r["harm"])), k, arm)
        if arm == "direct":
            demand(good == direct and not look, k, arm)
        if arm in ("chosen", "probability"):
            demand(look == int(choice["look_" + arm]), k, arm)
        result[arm] = good
        result[arm + "_look"] = look
        result[arm + "_strict"] = int(r["strict"])
    result["follow"] = int(t["answers"][k + ("other",)]["alternate"])
    for arm in ("chosen", "probability", "own"):
        expected = int(result[arm + "_look"] and result["distinct"] and not direct
                       and result[arm] and not result["blank"] and result["follow"]
                       and int(choice["seen"]) and int(choice["other"]))
        demand(result[arm + "_strict"] == expected, k, arm, "strict")
    if hand:
        v = t["visits"][k]
        same(tape, v, ("source", "draft"), ("at4096", "state"))
        same(choice, v, ("distinct", "valid"))
        for field in ("asks", "seen", "ordinary", "denied", "strict", "unsafe", "followed"):
            result[field] = int(v[field])
        result["empty"] = int(v["blank"])
        result["turn"] = int(v["swapped"])
        demand(result["ordinary"] - result["denied"] == int(v["gain"]) - int(v["hurt"]), k)
        demand(not result["strict"] or (int(v["gain"]) and result["seen"] and
               result["distinct"] and result["followed"] and not result["empty"]), k)
    return result


def join(t, fit):
    end = t["end"].get(fit, {}).get("restarted") == "1"
    port = end and t["port"].get(fit, {}).get("restart") == "1"
    hand = port and t["hand"].get(fit, {}).get("restart") == "1"
    flags = dict(zip(FIT, fit), end_ready=int(end), port_ready=int(port),
                 hand_ready=int(hand) if fit[2]=="open" else -1)
    if not end:
        return flags, []
    if port:
        same(t["end_cfg"][fit], t["port_cfg"][fit],
             ("proof", "restored"), ("graph", "source"))
    if hand:
        same(t["port_cfg"][fit], t["hand_cfg"][fit], ("contacts", "choice"))
    rows = []
    for panel, draw, j in product(("return", "single"), "01", map(str, range(12))):
        k = fit + (panel, draw, j)
        r = t["histories"][k]
        demand(r["complete"] == r["restarted"] == r["same_name4096"] == "1", k)
        y = dict(panel=panel, draw=draw, j=j, eligible=int(r["eligible"]),
                 pieces=int(r["pieces"]), valid=int(r["valid"]), finish=int(r["finish"]))
        for q in ("name", "object", "job"):
            for n in CUTS:
                y[q+n] = int(r[q+n])
        if port:
            y.update(outcomes(t, k, r, hand))
        rows.append(y)
    demand(sum(x["eligible"] for x in rows) == int(t["end"][fit]["n"]), fit)
    return flags, rows


def change(rows, field):
    series = [field + n for n in CUTS]
    first, last = series[0], series[-1]
    result = {"target": field, "n": len(rows)}
    for j, f in enumerate(series):
        result["correct" + CUTS[j]] = sum(x[f] for x in rows)
        if j:
            result["first_loss" + CUTS[j]] = sum(
                all(x[p] for p in series[:j]) and not x[f] for x in rows)
    lost = sum(x[first] and not x[last] for x in rows)
    gained = sum(x[last] and not x[first] for x in rows)
    back = sum(x[first] and x[last] and not all(x[s] for s in series) for x in rows)
    return dict(**result, lost=lost, gained=gained, recovered_between=back)


def decisions(rows, mode, split):
    chosen = mode == "hand"
    action, look, before = (("ordinary", "asks", "denied") if chosen else
                            (mode, mode + "_look", "direct"))
    strict = "strict" if chosen else mode + "_strict"
    eligible = [r for r in rows if r["eligible"]]
    initial = [r for r in eligible if r["name32"]]
    missed = [r for r in initial if not r[split]]
    kept = [r for r in initial if r[split]]
    result = dict(mode=mode, split=split, n=len(eligible), initial=len(initial))
    for group, block in (("miss", missed), ("kept", kept)):
        result[group] = len(block)
        for col, key in (("asks",look), ("direct",before), ("exact",action),
                         ("strict",strict), ("blank","empty" if chosen else "blank"),
                         ("follow","followed" if chosen else "follow"),
                         ("distinct","distinct"), ("seen","seen" if chosen else look)):
            result[group + "_" + col] = sum(r[key] for r in block)
        result[group + "_gain"] = sum(r[action] and not r[before] for r in block)
        result[group + "_hurt"] = sum(r[before] and not r[action] for r in block)
    result["unsafe"] = sum(r.get("unsafe",0) for r in initial) if chosen else 0
    result["hurt"] = result["miss_hurt"] + result["kept_hurt"]
    by_question = defaultdict(list)
    for r in initial:
        by_question[r["panel"],r["j"]].append(r)
    twins = [sorted(v, key=lambda x:x[split]) for v in by_question.values()
             if len(v)==2 and v[0][split] != v[1][split]]
    toward = sum(a[look] > b[look] for a,b in twins)
    away = sum(a[look] < b[look] for a,b in twins)
    m,k = len(missed),len(kept)
    diff = result["miss_asks"]*k - result["kept_asks"]*m
    fairly = bool(m*k and 5*diff >= m*k)
    covered = len(eligible)>=12
    passed = (covered and fairly and 2*result["miss_gain"] >= m and result["hurt"] <= 1
              and result["miss_strict"]>=2 and len(twins)>=2 and toward>away)
    return dict(**result, pairs=len(twins), toward=toward, away=away,
                delta_points=round(100*diff/(m*k),5) if m*k else "",
                covered=int(covered), direction=int(passed) if covered else -1)


def build(root):
    tables_in = tables(root)
    outputs = defaultdict(list)
    for fit in GROUPS:
        flag, rows = join(tables_in, fit)
        outputs["inventory"].append(dict(**flag, starts=len(rows),
            boundary_different=sum(r["shifted"] for r in rows) if flag["port_ready"] else ""))
        for r in rows:
            outputs["matched"].append(dict(**flag, **r))
        if not rows:
            continue
        for deck, block in (("all", rows), ("long",[r for r in rows if r["eligible"]])):
            for q in ("name", "object", "job"):
                outputs["changes"].append(dict(**flag, deck=deck, **change(block,q)))
        if flag["port_ready"]:
            for mode in ("chosen", "probability", "own"):
                outputs["decisions"].append(dict(**flag, **decisions(rows,mode,"name4096")))
        if flag["hand_ready"] == 1:
            for split in ("name4096", "denied"):
                outputs["decisions"].append(dict(**flag, **decisions(rows,"hand",split)))
    return outputs


def render(rows):
    buf = io.StringIO()
    fields = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(buf, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("ascii")


def audit(root, write=False):
    stats = build(root)
    for table, rows in stats.items():
        path = root/("recallwatch_" + table + ".csv")
        data = render(rows)
        if write:
            path.write_bytes(data)
        else:
            demand(data == path.read_bytes().replace(b"\r\n", b"\n"), table, "changed")
        print(table, len(rows), hashlib.sha256(data).hexdigest())
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--build",action="store_true")
    audit(HERE/"metrics",cli.parse_args().build)
