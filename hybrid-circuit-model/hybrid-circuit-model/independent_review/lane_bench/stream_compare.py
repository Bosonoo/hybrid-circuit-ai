"""Stream H against turns12 H (both kept): the same marks side by side (pass_marks_stream.txt). Reads saved results."""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent / "results" / "remember"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
run = sys.argv[2] if len(sys.argv) > 2 else "stream"
warm = "_warm" if len(sys.argv) > 3 and sys.argv[3] == "warm" else ""


def j(p):
    p = R / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


s = j(f"stream/test_H_s{seed}{warm}.json" if run == "stream" else f"stream/test_{run}_H_s{seed}{warm}.json")
st = j(f"conversation/{run}_H_s{seed}{warm}.json")
t, tf, tc = j(f"test/turns12_H_s{seed}.json"), j(f"followup/turns12_H_s{seed}.json"), j(f"conversation/turns12_H_s{seed}.json")
rows = []


def add(name, mark, stream_v, turns_v):
    rows.append((name, mark, stream_v, turns_v))


np_s, np_t = s["sets"]["new pairing"], t["sets"]["new pairing"]
ns_s, ns_t = s["sets"]["new subject"], t["sets"]["new subject"]
add("M1 own question cheaper", ">= 75%", np_s["own_cheaper_pct"], np_t["own_cheaper_pct"])
add("M2 names the subject (control)", ">= 50%, 3x", f"{np_s['names_subject_pct']} ({np_s['names_subject_when_asked_about_another_pct']})",
    f"{np_t['names_subject_pct']} ({np_t['names_subject_when_asked_about_another_pct']})")
add("C1 real words", ">= 90%", np_s["real_words_pct"], np_t["real_words_pct"])
add("never-seen subjects named", "-", ns_s["names_subject_pct"], ns_t["names_subject_pct"])
add("bits per answer character", "-", np_s["bits_per_char_own"], np_t["bits_per_char_own"])
fs, ft = s["followup"]["new pairing"], tf["sets"]["new pairing"]
add("T1 follow-up names it (control)", ">= 50%, 3x", f"{fs['names_subject_pct']} ({fs['names_subject_when_turn_before_was_another_pct']})",
    f"{ft['names_subject_pct']} ({ft['names_subject_when_turn_before_was_another_pct']})")
add("T1 never-seen subjects", "-", s["followup"]["new subject"]["names_subject_pct"], tf["sets"]["new subject"]["names_subject_pct"])
ss, ts = s["session"], tf["session"]
add("S2 named in session / fresh", ">= half", f"{ss['names_subject_in_session_pct']} / {ss['names_subject_fresh_pct']}",
    f"{ts['names_subject_in_session_pct']} / {ts['names_subject_from_rest_pct']}")
add("S2 loops", "<= 10%", ss["loops_pct"], ts["loops_pct"])
add("S1 words / finished (PART 2)", ">= 90% each", f"{st['session_real_words_pct']} / {st['session_finished_pct']}",
    f"{tc['session_real_words_pct']} / {tc['session_finished_pct']}")
tm = np_s["timing"]
add("K1 starts 0.1-1.0 s after you stop", ">= 90%", tm["onset_in_window_pct"], "(told by 'A:')")
add("   median start", "-", tm["onset_median_ms"], "-")
add("   no answer at all", "-", tm["no_answer_pct"], "-")
add("K2 talks over a mid-sentence pause", "<= 5%", s["hesitation"]["talked_over_pct"], "(cannot)")
add("   talks over, no pause", "-", tm["talked_over_pct"], "(cannot)")
add("K3 quiet through 60 s of nothing", ">= 90%", ss["quiet_60s_pct"], "(never tested)")
print(f"{'':38s} {'mark':12s} {run + warm + ' H':>18s} {'turns12 H':>18s}")
for r in rows:
    print(f"{r[0]:38s} {r[1]:12s} {str(r[2]):>18s} {str(r[3]):>18s}")
print("60 turns in one stream, by round of 12:", json.dumps(s["sixty_turns"]))
print("held out:", json.dumps(s["held_out"]))
