"""Print a compact digest of every result file in results/ (first and second set).

usage: python -I -B digest.py [results folder] [experiment names...]
"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
WANT = sys.argv[2:]


def load(exp):
    out = {}
    for p in sorted(R.glob(f"{exp}_s*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out.setdefault(d["seed"], {}).update(d["runs"])
    return out


def first_reach(curve, key, level=90.0):
    for c in curve:
        if c.get(key, -1.0) >= level:
            return c["update"]
    return None


def trail(curve, key):
    return " ".join(f"{c.get(key, float('nan')):.0f}" for c in curve)


def copy_line(final_view, lens):
    return "  ".join(f"{L}:{final_view[str(L)]['words_right_pct']:.0f}/{final_view[str(L)]['symbols_right_pct']:.0f}"
                     for L in lens if str(L) in final_view)


def show_copy(exp, title, key="words_right_pct"):
    data = load(exp)
    if not data:
        return
    print(f"\n==== {title}   (per length: words right % / symbols right %)")
    for seed in sorted(data):
        for name, r in data[seed].items():
            for view, fv in r["final"].items():
                lens = [k for k in fv if k.isdigit()]
                extra = ""
                if "at_8_steps_per_beat" in fv:
                    extra += f" | at 8 steps: {fv['at_8_steps_per_beat']['words_right_pct']:.0f}/{fv['at_8_steps_per_beat']['symbols_right_pct']:.0f}"
                extra += f" | pooled symbols {fv['pooled_symbols_right_pct_unseen_words']:.1f}"
                if "mean_presses" in fv[lens[-1]]:
                    extra += " | presses " + " ".join(f"{L}:{fv[L]['mean_presses']:.2f}" for L in lens)
                    last = fv[lens[-1]]
                    extra += f" first press beat {last['first_press_beat']} gap {last['beats_between_presses']}"
                ckey = (f"{view}_" if view != "test" else "") + key
                print(f"  s{seed} {name:22s} {view:11s} {copy_line(fv, lens)}{extra}")
                print(f"       {'':22s} first 90% at {first_reach(r['curve'], ckey)} | curve({ckey}): {trail(r['curve'], ckey)} | {r['seconds']:.0f}s size {r['size']:,}")


def show_pointer(exp, title, key):
    data = load(exp)
    if not data:
        return
    print(f"\n==== {title}")
    for seed in sorted(data):
        for name, r in data[seed].items():
            f = r["final"]
            u, s = f["unseen_cells"], f["seen_cells"]
            line = (f"  s{seed} {name:8s} unseen cells: {u[key]:.1f}% (end distance {u['mean_end_distance_cells']:.2f}) | seen cells: {s[key]:.1f}% "
                    f"| floor {u['floor_not_moving_pct']:.1f}% | hand-written {u['hand_written_controller_pct']:.0f}%")
            if "unseen_cells_at_8_steps_per_beat" in f:
                line += f" | at 8 steps {f['unseen_cells_at_8_steps_per_beat'][key]:.1f}%"
            if "on_the_other_target_pct" in u:
                line += f" | on the other {u['on_the_other_target_pct']:.1f}% | told big {u['on_named_when_told_big_pct']:.0f}% told small {u['on_named_when_told_small_pct']:.0f}%"
            print(line)
            print(f"       first 90% at {first_reach(r['curve'], key)} | curve: {trail(r['curve'], key)} | {r['seconds']:.0f}s size {r['size']:,}")
            if name == "circuit":
                for ex in u.get("examples", [])[:2]:
                    print(f"       example: start {ex['start']} goal {ex['goal']} path {ex['path']}")


def want(x):
    return not WANT or x in WANT


if want("e1"):
    show_copy("e1", "E1 copy-typing, 16 symbols, words 1-6 (8 and 10 never trained)")
if want("e2"):
    show_copy("e2", "E2 lanes in, 8 symbols, words 1-4, mark on 3")
if want("e3"):
    show_copy("e3", "E3 lanes out (dials read by a typing function)", key="symbols_right_pct")
if want("e4"):
    show_copy("e4", "E4 typing at its own pace (no-press output)")
if want("e5"):
    show_copy("e5", "E5 general lane, 8 symbols, mark on 3")
if want("e6"):
    show_pointer("e6", "E6 pointer from raw pixels (within 0.75 of a cell)", "on_target_pct")
if want("e7"):
    show_pointer("e7", "E7 go to the named target", "on_named_target_pct")

if want("x"):
    for p in sorted(R.glob("x*_s*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"\n==== {p.stem}: {d['job']} seed {d['seed']}, {d['updates']} updates, lr scale {d.get('lr_scale', 1.0)}, {d['seconds']:.0f}s")
        f = d["final"]
        if "test" in f:
            fv = f["test"]
            print("  final: " + copy_line(fv, [k for k in fv if k.isdigit()]) + f" | pooled symbols {fv['pooled_symbols_right_pct_unseen_words']}")
            print("  curve(words right, mark length): " + trail(d["curve"], "words_right_pct"))
        else:
            u, s = f["unseen_cells"], f["seen_cells"]
            print(f"  final: unseen cells {u['on_target_pct']}% (end distance {u['mean_end_distance_cells']}) | seen cells {s['on_target_pct']}%"
                  + (f" | at 8 steps {f['unseen_cells_at_8_steps_per_beat']['on_target_pct']}%" if "unseen_cells_at_8_steps_per_beat" in f else ""))
            print("  curve(on target, unseen cells): " + trail(d["curve"], "on_target_pct"))

if want("b"):
    for p in sorted(R.glob("b*_s*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"\n==== {d['job']} s{d['seed']}  ({d.get('seconds')} s)")
        if d["job"].startswith("b1"):
            for k in ("loaded_circuit_types_the_same_symbols", "largest_output_voltage_difference", "test_symbols_compared", "saved_file_mb"):
                if k in d:
                    print(f"  {k}: {d[k]}")
            print("  curve(words right, 4-symbol): " + " ".join(f"{c['update']}:{c['words_right_pct']:.1f}" for c in d["curve"]))
            print("  curve(loss): " + " ".join(f"{c['loss']:.4f}" for c in d["curve"]))
            if "final" in d:
                fv = d["final"]["test"]
                print("  final: " + copy_line(fv, [k for k in fv if k.isdigit()]))
        elif d["job"].startswith("b2"):
            def t(v):
                fv = v["test"]
                return copy_line(fv, [k for k in fv if k.isdigit()]) + f" | pooled symbols {fv['pooled_symbols_right_pct_unseen_words']}"
            print(f"  links {d['links_before']:,} -> {d['links_after']:,}; new links start at {d['new_links_start_at']}")
            print(f"  typing before surgery : {t(d['typing_before_surgery'])}")
            print(f"  typing after surgery  : {t(d['typing_after_surgery'])}   same typed symbols {d['same_typed_symbols_before_and_after_surgery_pct']}%")
            print(f"  typing at the end     : {t(d['typing_final'])}   same typed symbols as after surgery {d['same_typed_symbols_after_surgery_and_at_end_pct']}%")
            p0, p1 = d["pointer_after_surgery"], d["pointer_final"]
            print(f"  pointer after surgery : {p0['on_target_pct']}% (end distance {p0['mean_end_distance_cells']})")
            print(f"  pointer at the end    : unseen {p1['unseen_cells']['on_target_pct']}% (end distance {p1['unseen_cells']['mean_end_distance_cells']}) seen {p1['seen_cells']['on_target_pct']}%")
            print("  curve: " + " ".join(f"{c['update']}:{c['on_target_pct']:.0f}/{c['typing_words_right_pct']:.0f}" for c in d["curve"]) + "   (pointer on target / typing 4-symbol words)")
        else:
            key = d["score_name"]
            def s(v):
                extra = f" (end distance {v['mean_end_distance_cells']}, not moving {v['floor_not_moving_pct']}%)" if "mean_end_distance_cells" in v else f" (symbols {v['symbols_right_pct']})"
                return f"{v[key]}{extra}"
            print(f"  lanes: {d['dedicated_lanes']} dedicated + {d['general_lanes']} general; links {d['links_before_cut']:,}, deleted {d['links_deleted']:,}, kept {d['links_kept']:,}")
            print(f"  before the cut, everything on : {s(d['before_cut_everything_on'])}")
            print(f"  dedicated lanes switched off  : {s(d['dedicated_lanes_switched_off'])}")
            print(f"  dedicated lanes cut out       : {s(d['dedicated_lanes_cut_out'])}   => keeps {d['kept_after_cut_pct_of_score']}% of its score")
            print(f"  after the top-up              : {s(d['after_top_up'])}   => {d['after_top_up_minus_before_points']:+} points against before the cut")
            tu = d["top_up"]
            print(f"  top-up: {tu['updates']} updates; kept links' mean conductance {tu['mean_conductance_of_kept_links']:.5f}, mean change {tu['mean_change_of_kept_links']:.5f}, "
                  f"changed by > 0.01: {tu['kept_links_changed_by_more_than_0p01_pct']}%, match {tu['match_before_after']}")
            ck = [k for k in d["curve"][0] if k not in ("update", "loss")]
            for k in ck:
                print(f"  curve({k}): {trail(d['curve'], k)}")
