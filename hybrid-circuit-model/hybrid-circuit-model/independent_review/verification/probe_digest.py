"""Print a short digest of champion_probe.py's results file and apply the pass marks from
pass_marks_fixed_before_results.txt exactly as written.

usage: python -I -B probe_digest.py <results json>
"""
import json
import sys

r = json.load(open(sys.argv[1], encoding="utf-8"))


def ms(d):
    return f"{d['mean']:+.4f} +/- {d['se']:.4f}"


def row(d, keys=None):
    return "  ".join(f"{k}: {ms(v)}" for k, v in d.items() if keys is None or k in keys)


def clear(d, floor):
    """At least `floor`, and at least 3 standard errors above zero."""
    return d["mean"] >= floor and d["mean"] >= 3.0 * d["se"]


def keys_with(prefix, where=None):
    where = r if where is None else where
    return [k for k in where if k.startswith(prefix)]


print("== SCORES")
print(f"original report {r['original_report_bits']}   this run {r['this_run_bits']}   my re-score {r.get('rescored_bits')}")
print("this run by steps per character:", r["this_run_by_steps"], f"  ({r['this_run_seconds']} s of training)")
print(f"mode {r['mode']}  nodes {r['nodes']}  links {r['active_links']}  organs {r['organs']}")

if "loss_by_position_after_fresh_start" in r:
    print("\n== LOSS BY POSITION AFTER A COLD START")
    print(r["loss_by_position_after_fresh_start"])
    print("== SWAP TEST (bits on the next 100 chars when only the last K context chars are the true ones)")
    print(r["swap_test_bits_by_true_context_kept"])

for k in keys_with("fact_tests"):
    print(f"\n== {k.upper()}")
    for fill, d in r[k].items():
        print(f"  {fill:24s} recall {d['recall']['pct']:5.1f}% ({d['recall']['right']}/{d['recall']['of']})   "
              f"binding {d['binding_overall_pct']:5.1f}%")


def show_distance(name, d):
    print(f"\n== {name}  ({d['windows']} windows)")
    print("  loss with the right story :", "  ".join(f"{k}: {v['mean']:.4f}" for k, v in d["loss_with_right_story"].items()))
    print("  extra loss, wrong story   :", row(d["extra_loss_from_wrong_story"]))
    for off, s in d["by_distance"].items():
        print(f"    after {off:>4} shared chars:", "  ".join(f"{k.replace('voltage_difference_', 'dV_').replace('prediction_difference_bits', 'pred_diff')}={v}" for k, v in s.items()))


def show_hold(name, d):
    print(f"\n== {name}  ({d['windows']} windows)   nothing read before: {row(d['loss_with_nothing_read_before'])}")
    for S, s in d["by_silence_seconds"].items():
        left = "  ".join(f"{k.replace('story_difference_left_pct_', 'left%_')}={v}" for k, v in s.items() if k.startswith("story_difference_left_pct_"))
        dvs = "  ".join(f"{k.replace('story_difference_volts_', 'dV_')}={v}" for k, v in s.items() if k.startswith("story_difference_volts_"))
        print(f"  silence {S:>3} s | loss after right story 1-10: {s['loss_after_right_story']['1-10']['mean']:.3f}  1-50: {s['loss_after_right_story']['1-50']['mean']:.3f}"
              f" | gain over wrong story 1-10: {ms(s['gain_over_wrong_story']['1-10'])}  1-50: {ms(s['gain_over_wrong_story']['1-50'])}"
              f" | gain over nothing 1-50: {ms(s['gain_over_nothing_read']['1-50'])}")
        print(f"               | {left} | {dvs}")


for k in keys_with("distance_test"):
    show_distance(k.upper(), r[k])
for k in keys_with("hold_test"):
    show_hold(k.upper(), r[k])

for k in keys_with("transplant_test"):
    d = r[k]
    print(f"\n== {k.upper()}  ({d['windows']} windows)   baseline loss: " + "  ".join(f"{b}: {v['mean']:.4f}" for b, v in d["baseline_loss"].items()))
    for kk in keys_with("extra_loss_after_swapping_", d):
        print(f"  swap {kk.replace('extra_loss_after_swapping_', ''):10s}: {row(d[kk])}")

if "activity_test" in r:
    print("\n== ACTIVITY WHILE READING")
    for organ, d in r["activity_test"].items():
        print(f"  {organ:6s} {d}")
if "freeze_test" in r:
    print("\n== FREEZE TEST")
    for k, v in r["freeze_test"].items():
        print(f"  {k}: {v}")

for k in keys_with("compare_"):
    for kk in keys_with("distance_test", r[k]):
        show_distance(f"{k.upper()} / {kk}", r[k][kk])
    for kk in keys_with("hold_test", r[k]):
        show_hold(f"{k.upper()} / {kk}", r[k][kk])

for s in r.get("samples", []):
    print("\nSAMPLE:", s.replace("\n", " / "))

print("\n== PASS MARKS (as fixed before the results)")
m1 = abs(r["this_run_bits"] - r["original_report_bits"]) <= 0.02
print(f"1. score reproduces within 0.02 of {r['original_report_bits']}: {'PASS' if m1 else 'FAIL'} ({r['this_run_bits']}, difference {r['this_run_bits'] - r['original_report_bits']:+.4f})")
facts = {k: r[k]["after ~150 characters"]["recall"]["pct"] for k in keys_with("fact_tests")}
if facts:
    print(f"2. fact recall after ~150 chars at least 60%: {'PASS' if max(facts.values()) >= 60 else 'FAIL'} {facts}")
dist = {k: r[k]["extra_loss_from_wrong_story"]["201-500"] for k in keys_with("distance_test") if "201-500" in r[k]["extra_loss_from_wrong_story"]}
if dist:
    print(f"3. wrong story still costs >= 0.01 bits at 201-500 chars: {'PASS' if any(clear(v, 0.01) for v in dist.values()) else 'FAIL'} "
          + str({k: ms(v) for k, v in dist.items()}))
hold = {k: r[k]["by_silence_seconds"].get("60") for k in keys_with("hold_test")}
hold = {k: v for k, v in hold.items() if v}
if hold:
    left = {k: v.get("story_difference_left_pct_highz") for k, v in hold.items()}
    gain = {k: v["gain_over_wrong_story"]["1-50"] for k, v in hold.items()}
    a = any(x is not None and x >= 30 for x in left.values())
    b = any(clear(v, 0.02) for v in gain.values())
    print(f"4a. >= 30% of the story difference left in the memory part after 60 s of silence: {'PASS' if a else 'FAIL'} {left}")
    print(f"4b. right story still helps the next 50 chars by >= 0.02 bits after 60 s of silence: {'PASS' if b else 'FAIL'} " + str({k: ms(v) for k, v in gain.items()}))
    print(f"    => '5.2 minutes of memory' confirmed: {'YES' if (a and b) else 'NO'}")
tp = {k: r[k]["extra_loss_after_swapping_highz"]["1-50"] for k in keys_with("transplant_test") if "extra_loss_after_swapping_highz" in r[k]}
fz = r.get("freeze_test", {}).get("highz_held_at_its_average_reading_voltage")
if tp or fz:
    a = any(clear(v, 0.01) for v in tp.values())
    b = bool(fz) and fz["cost"] >= 0.01 and fz["cost"] >= 3.0 * fz["se"]
    print(f"5a. swapping the memory part's contents costs >= 0.01 bits over the next 50 chars: {'PASS' if a else 'FAIL'} " + str({k: ms(v) for k, v in tp.items()}))
    print(f"5b. freezing the memory part at its average costs >= 0.01 bits: {'PASS' if b else 'FAIL'} {fz}")
