"""Helpers for reading v1's digests and composing pass marks and notes (kept in a file so that a restarted kernel can
load them again with exec(open('/home/claude/tools/v1_helpers.py').read())). Nothing here computes a result by itself:
the cells that call these print what they quote."""
import datetime
import glob
import hashlib
import json
import re
import subprocess
import textwrap

LBP = "/home/claude/bosonoo/hca-checkpoint/hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench"
RES = LBP + "/results/circuit_v1"
RUN3_GUARD = 1.20   # seconds an update above which the full-size run is not started without the owner's word


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def read_v1_digest(path):
    """{'runs': {(arm, seed): {...}}} from a digest.txt of circuit_v1.py / circuit_v1_long.py."""
    lines = open(path).read().split("\n")
    runs = {}

    def data_rows(idx):
        j = idx + 1
        while j < len(lines) and lines[j].split()[:1] and lines[j].split()[0] in ("CF", "CFB"):
            yield lines[j]
            j += 1

    prefixes = (("Questions in words about things told, by thread", "t_"),
                ("The same, by the number of turns since the thing", "turns_"),
                ("Drawn from what was told, by the number of turns", "dturns_"),
                ("Drawings, by kind", "d_"),
                ("How many replies each drawing figure rests on", ""))
    for idx, ln in enumerate(lines):
        if ln.startswith("arm  seed  cells"):
            for r in data_rows(idx):
                g = [x.split() for x in r.split("|")]
                d = runs.setdefault((g[0][0], int(g[0][1])), {})
                d.update(cells=int(g[0][2]), numbers=int(g[0][3].replace(",", "")), stretch=int(g[0][4]),
                         updates=int(g[0][5]), lr=float(g[0][6]), bits=float(g[0][7]), told=float(g[1][0]),
                         not_told=float(g[1][1]), long=float(g[1][2]), from_told=float(g[2][0]),
                         outright=float(g[2][1]), held_from_told=float(g[3][0]), held_outright=float(g[3][1]),
                         on_told=float(g[4][0]), on_from_told=float(g[4][1]), spu=float(g[5][0]))
        elif ln.startswith("arm  seed") and idx > 0:
            pre = [p for t, p in prefixes if lines[idx - 1].startswith(t)]
            assert len(pre) == 1, lines[idx - 1]
            cols = ln.split()[2:]
            for r in data_rows(idx):
                w = r.split()
                assert len(w) == len(cols) + 2, (path, ln, r)
                d = runs.setdefault((w[0], int(w[1])), {})
                for c, x in zip(cols, w[2:]):
                    d[pre[0] + c] = None if x == "-" else int(x) if c.startswith("n_") else float(x)   # "-": no such turn
    for k, d in runs.items():
        assert abs(d["d_told"] - d["from_told"]) < 1e-9 and abs(d["d_outright"] - d["outright"]) < 1e-9, (path, k)
        assert abs(d["d_told_new"] - d["held_from_told"]) < 1e-9, (path, k)
    return {"runs": runs, "path": path}


def talk5(r):
    """The mean of the five talk threads: questions about things told on fact, cups, place, count and light."""
    return mean(r["t_" + k] for k in ("fact", "cups", "place", "count", "light"))


def rows_of(dg, arm="CFB"):
    return [dg["runs"][(arm, s)] for s in (1, 2, 3)]


def colv(rows, k):
    return [r_[k] for r_ in rows]


def meanv(rows, k):
    return mean(colv(rows, k))


def three_(v):
    return ", ".join(f"{x:.2f}" for x in v[:-1]) + f" and {v[-1]:.2f}"


def W(s, first="", rest=""):
    return "\n".join(textwrap.wrap(s, 118, initial_indent=first, subsequent_indent=rest, break_long_words=False,
                                   break_on_hyphens=False))


def stamp_now():
    now = datetime.datetime.now(datetime.timezone.utc)
    syd = now + datetime.timedelta(hours=11)
    return now, syd, f"{syd.hour % 12 or 12}:{syd.minute:02d} {'am' if syd.hour < 12 else 'pm'}", f"{now:%H:%M}"


def load_all():
    """Every digest in the cloud clone, v1's three result files and the fixed-test counts printed at 20:53 UTC."""
    g = {}
    g["p2"] = {1: read_v1_digest(RES + "/pilot2_w1/digest.txt"), 2: read_v1_digest(RES + "/pilot2_w2/digest.txt")}
    g["p3"] = {1: read_v1_digest(RES + "/pilot3_w1/digest.txt"), 2: read_v1_digest(RES + "/pilot3_w2/digest.txt")}
    g["p4"] = {"CF": read_v1_digest(RES + "/pilot4_w3/digest.txt"), "CFB": read_v1_digest(RES + "/pilot4_w3_cfb/digest.txt")}
    g["p5"] = {4: read_v1_digest(RES + "/pilot5_w4_cfb/digest.txt"), 5: read_v1_digest(RES + "/pilot5_w5_cfb/digest.txt")}
    g["v1r"] = [json.load(open(RES + f"/run2/CF_s{s}.json")) for s in (1, 2, 3)]
    return g


def tally_look(path, set_name):
    """Totals of a look's lines over the three seeds, by group; 'one' counts the misses that are another picture
    differing in one word, by the word."""
    text = open(path).read()
    cats = ("other size", "mixed legs", "other picture", "other steps", "not steps")
    tot, per = {}, {}
    for m_ in re.finditer(rf"\[{set_name} CFB_s(\d)\] (held_back|practised_siblings), (named|from memory) \(16\): "
                          r"right (\d+)([^;\n]*)(;[^\n]*)?", text):
        key = (m_[2], m_[3])
        t = tot.setdefault(key, dict(right=0, one={}, words=0, fit=0, legs=0, legs_fit=0, **{c: 0 for c in cats}))
        per.setdefault(key, []).append(int(m_[4]))
        t["right"] += int(m_[4])
        for c in cats:
            f = re.search(rf"{c} (\d+)", m_[5])
            t[c] += int(f[1]) if f else 0
        tail = m_[6] or ""
        s = re.search(r"differing in one word: ([^;\n]*)", tail)
        if s:
            for item in s[1].split(","):
                w_, n_ = item.split()
                assert w_ in ("shape", "size", "side", "way"), item
                t["one"][w_] = t["one"].get(w_, 0) + int(n_)
        w = re.search(r"words said first were right (\d+) times and the steps fitted the words said (\d+) times", tail)
        if w:
            t["words"] += int(w[1])
            t["fit"] += int(w[2])
        g = re.search(r"legs said first were right (\d+) times and the steps were those legs at one length (\d+) times", tail)
        if g:
            t["legs"] += int(g[1])
            t["legs_fit"] += int(g[2])
    for k, t in tot.items():
        assert t["right"] + sum(t[c] for c in cats) == 48, (k, t)
    assert len(tot) == 4 and all(len(v) == 3 for v in per.values())
    return tot, per


BAR = dict(B1=("told", 75), B2=("turns_11+", 50), B3=("not_told", 90), B4=("long", 60), B5=("d_outright", 90),
           B6=("d_told_after_change", 90))


def bar_sentence(rows):
    """The bar's lines B1 to B6 for one set's three runs, from its digest; says which every seed holds."""
    held = {b: all(v >= lim for v in colv(rows, k)) for b, (k, lim) in BAR.items()}
    txt = "; ".join(f"{b} {', '.join(f'{v:.2f}' for v in colv(rows, k))}" for b, (k, lim) in BAR.items())
    return held, txt


# ---- v1.1's full-size run: the pass marks' parts (the cells that call these print the text they wrote) ----
CH4 = dict(V0=90, B1=85, B2=90, B3=80, B4=85, B5=85, B6=80, B8=95, all_=45, D1=85, D2=65)
CH3 = dict(V0=90, B1=85, B2=85, B3=80, B4=85, B5=85, B6=60, B8=95, all_=35, D1=80, D2=60)
NUM_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def build_run3(world, decision, pilot_name, pilot_rows, g, chances):
    """The parts of pass_marks_v1_run3.txt for one picture world. `decision`: the paragraphs that say how the text
    was chosen. `g`: what load_all() gave."""
    import importlib
    import sys
    sys.path.insert(0, "/home/claude/scratch/run3")
    import parts_base
    importlib.reload(parts_base)
    p4, p5, p2, v1r = g["p4"], g["p5"], g["p2"], g["v1r"]
    a4, b4, w5_rows = rows_of(p5[4]), rows_of(p4["CFB"]), rows_of(p5[5])
    why = list(parts_base.WHY_HEAD) + [
        "  Pilot 5, every drawing's legs said before they are drawn, a letter a leg, with CFB. On desk_world4.py's text "
        f"(the legs, and paths): held-back pictures from memory {three_(colv(a4, 'd_told_new'))} (pilot 4: "
        f"{three_(colv(b4, 'd_told_new'))}), named {three_(colv(a4, 'd_outright_new'))} ({three_(colv(b4, 'd_outright_new'))}), "
        f"drawn again after any change {three_(colv(a4, 'd_told_after_change'))} ({three_(colv(b4, 'd_told_after_change'))}), "
        f"the five talk threads' mean {mean([talk5(r_) for r_ in a4]):.2f} against {mean([talk5(r_) for r_ in b4]):.2f}; "
        f"practised paths {three_(colv(a4, 'd_path_old'))}, paths of legs never practised {three_(colv(a4, 'd_path_never'))}. "
        f"On desk_world5.py's text (the legs without the paths): held-back pictures from memory "
        f"{three_(colv(w5_rows, 'd_told_new'))}, named {three_(colv(w5_rows, 'd_outright_new'))}, drawn again after any change "
        f"{three_(colv(w5_rows, 'd_told_after_change'))}, the five talk threads' mean "
        f"{mean([talk5(r_) for r_ in w5_rows]):.2f}. The legs help only with the paths.",
    ] + list(decision)
    held, txt = bar_sentence(pilot_rows)
    missed = [b for b, h in held.items() if not h]
    seen = [("The digests of pilots 2 to 5 and the looks at their networks, v1's digest, and CL7's. "
             f"{pilot_name}, at a million numbers and 6,000 updates on this run's text, "
             + ("already holds every line below that a digest can show, on every seed: " if not missed else
                f"holds {NUM_WORD[sum(held.values())]} of the six lines B1 to B6 on every seed and misses "
                f"{', '.join(missed)} on a seed: ")
             + txt + "; B8 the same replies to the character."),
            parts_base.SEEN_TAIL]
    ch = chances
    v = [r["fresh"]["told"] for r in v1r]
    pv = colv(rows_of(p2[1], "CF"), "told")
    said = {4: "Saying the picture and the legs first, with the practice at paths,", 5: "Saying the picture and the legs first",
            3: "Saying the picture first"}[world]
    by_heart = {4: "say the right legs for a held-back picture and then draw a practised one's steps",
                5: "say the right legs for a held-back picture and then draw a practised one's steps",
                3: "say a held-back picture's words and then draw a practised one's steps"}[world]
    expect = [
        f"  V0 {ch['V0']}%.  B1 {ch['B1']}%.  B2 {ch['B2']}%.  B3 {ch['B3']}%.  B4 {ch['B4']}%.  B5 {ch['B5']}%.  "
        f"B6 {ch['B6']}%.  B8 {ch['B8']}%.  Every line of the bar on every seed: {ch['all_']}%.  D1 {ch['D1']}%.  "
        f"D2 {ch['D2']}%.",
        "Why not higher. The pilot's network holds the lines with little room on some: " + txt + ". A network five times "
        f"the size with nine times the updates should do better on the talk, as v1 did (questions about things told "
        f"{three_(v)} where the same arm at a million numbers on the same text gave {three_(pv)}), but v1 also learned "
        f"its practised pictures by heart and lost the ones held back. {said} is what stopped that at a million numbers; "
        "whether it still does at five million is what D1 and D2 ask.",
        "Where I may be wrong, in the order I think likely:",
        "  - The loop at this size. No CFB network of five million numbers has been trained, and the loop's rate was "
        "chosen at a million. Practice may break down or settle higher than run 2's. The breakdown clause (WHAT FOLLOWS, "
        "6) is for that.",
        f"  - The larger network may learn each practised picture's steps by heart, as v1 did, and {by_heart}. D2 would "
        "fail and B5 or B6 might with it.",
        "  - One seed in three misses one line by a point or two. Eight lines on three seeds are twenty-four chances to "
        "miss.",
    ]
    return dict(why=why, seen=seen, expect=expect, follows_extra=parts_base.FOLLOWS_EXTRA, pilot_set=pilot_name,
                pilot_named=meanv(pilot_rows, "d_outright_new"), pilot_memory=meanv(pilot_rows, "d_told_new"))


def finalize_run3(world, decision, out, billed, billed_at, g, lead=0.15, lead_words=""):
    """Writes pass_marks_v1_run3.txt for one picture world with the clock's own time. `billed`: the machine's bill as
    read at `billed_at` (UTC, 15 December). `lead`: the rent, in USD, between that reading and the launch."""
    now, syd, s_syd, s_utc = stamp_now()
    assert syd.day == 16 and now.day == 15, "the builder's date line says 16 December Sydney, 15 December UTC"
    p4, p5, v1r = g["p4"], g["p5"], g["v1r"]
    pilot_name, pilot_rows = {4: ("pilot5_w4_cfb", rows_of(p5[4])), 3: ("pilot4_w3_cfb", rows_of(p4["CFB"]))}[world]
    parts = build_run3(world, decision, pilot_name, pilot_rows, g, {4: CH4, 3: CH3}[world])
    parts.update(syd=s_syd, utc=s_utc)
    spu_v1 = mean([r["seconds"] / r["updates"] for r in v1r])
    alone = colv(rows_of(p5[5]), "spu")
    lo, hi = 0.70, 0.87

    def h(spu):
        return 56000 * spu / 3600
    end_at_guard = billed + lead + (h(RUN3_GUARD) + 1.0) * 0.501
    assert 18.3 < end_at_guard < 19.2, end_at_guard
    parts["cost"] = [
        f"The second machine costs USD 0.501 an hour and had been billed USD {billed:.2f} of its ceiling of 20 at "
        f"{billed_at} UTC on 15 December{lead_words}. v1's run of this plan took {mean([r['seconds'] for r in v1r]) / 3600:.1f} hours "
        f"there (arm CF, {spu_v1:.3f} s an update, {v1r[0]['card_gb']:.2f} GB of the card each). The loop makes an update "
        f"slower: at a million numbers three CFB runs alone on the card take {alone[0]:.2f} s an update. I expect {lo:.2f} "
        f"to {hi:.2f} s an update here: {h(lo):.0f} to {h(hi):.1f} hours and USD {h(lo) * 0.501:.1f} to "
        f"{h(hi) * 0.501:.1f}, then about a quarter of an hour of tests. That would end the machine's bill near USD "
        f"{billed + lead + (h(lo) + 0.8) * 0.501:.0f} to {billed + lead + (h(hi) + 0.8) * 0.501:.0f}.",
        f"THE GUARD. The timing run comes first. If it shows more than {RUN3_GUARD:.2f} s an update, the run "
        f"({h(RUN3_GUARD):.1f} hours and USD {h(RUN3_GUARD) * 0.501:.2f} at that speed) with an hour for its tests and "
        f"packing would end the bill at about USD {end_at_guard:.0f} or more, and it is not started without the owner's "
        "word. While it runs I look in after about 2,000 updates (the breakdown clause), then every few hours, and at "
        "its end; the machine is stopped, not destroyed, once the networks are packed.",
    ]
    json.dump(parts, open("/home/claude/scratch/run3/parts_final.json", "w"), indent=1)
    r = subprocess.run(["python3", "/home/claude/scratch/run3/make_marks.py", str(world),
                        "/home/claude/scratch/run3/parts_final.json", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2500:]
    return r.stdout.strip()


# ---- pilot 7: pilot 6's six new kinds split in two (the cell that calls this prints the text) ----
def build_marks7(out, counts, p5, p6, checks, billed_words):
    """pass_marks_v1_pilot7.txt with the clock's own time. counts: {6: {...}, 7: {...}, 8: {...}} of the fixed test
    text's turns (count_test78.py). p5[4] is the reference set (no new kind), p6 pilot 6's set (all six)."""
    now, syd, s_syd, s_utc = stamp_now()
    day_utc = "15" if now.day == 15 else "16"
    assert syd.day == 16
    ref, a6 = rows_of(p5[4]), rows_of(p6)
    t5 = lambda rows: mean(talk5(r_) for r_ in rows)  # noqa: E731
    c6, c7, c8 = counts[6], counts[7], counts[8]
    share = lambda c: 100 * c["n_new_kinds"] / c["replies"]  # noqa: E731
    L = ["PASS MARKS FOR THE SEVENTH PILOT: PILOT 6'S SIX NEW KINDS OF TURN SPLIT IN TWO, THE PICTURE'S THREE ALONE AND THE",
         "TALK'S THREE ALONE",
         W(f"Written by Claude (an AI assistant made by Anthropic) at {s_syd} Sydney time on 16 December 2026 ({s_utc} UTC on "
           f"{day_utc} December), before any run of sets pilot7_w7_cfb and pilot7_w8_cfb. Scripts: desk_world6.py (one switch "
           "added, ACTIVE: a turn of a kind that is not asked is left out; with all six asked its text is unchanged to the "
           "character, reply tables too, on four readers and two session lengths), desk_world7.py and desk_world8.py (the "
           "two texts: desk_world6.py read from the same file with the switch set), circuit_v1_long.py (picture worlds 7 "
           f"and 8), circuit_v1_chat.py, vast_v1_pilot7_16_dec.sh. {checks}"),
         "", "WHY",
         W("Pilot 6 (pass_marks_v1_pilot6.txt, NOTE 2) gave a small network six new kinds of turn at once. It names steps "
           f"it is shown ({meanv(a6, 'd_see'):.2f} times in 100) and draws what it says it chose ({meanv(a6, 'd_choose'):.2f}). "
           f"The other four kinds fell short of their marks (what it last drew {meanv(a6, 'd_drew'):.2f}, everything told "
           f"{meanv(a6, 'd_sum'):.2f}, who is in a room {meanv(a6, 'd_who'):.2f}, a count against a number "
           f"{meanv(a6, 'd_more'):.2f}). And it paid: the five talk threads' mean is {t5(a6):.2f} where the same text without "
           f"the new kinds gives {t5(ref):.2f}, practised pictures from memory {meanv(a6, 'd_told_old'):.2f} where it gives "
           f"{meanv(ref, 'd_told_old'):.2f}. That pilot's rule sends the kinds to a split pilot, the picture's three alone "
           "and the talk's three alone, with its own marks. This is it. It asks which half costs what, and whether "
           "either half can be carried at this size."),
         W("It also tests my reading of pilot 6, which that pilot could not: that what it last drew is a second picture "
           "to keep beside the person's, and the two get in each other's way. If that is so, the talk's set keeps "
           "\"Draw my picture.\" and the picture's set loses it."),
         "", "THE TWO TEXTS",
         W("desk_world7.py is desk_world6.py asking only the picture's three kinds: steps shown and named (see), what it "
           "last drew (drew), a picture of its own choosing (choose). desk_world8.py asks only the talk's three: "
           "everything told about the person (sum), who is in a room (who), a count compared (more). A turn of a kind "
           "that is not asked is left out. So each kind asked comes about as often as in pilot 6's text (a little less: "
           f"a run of new turns ends where one is left out), and the old kinds keep more of their practice: "
           f"{share(c7):.1f}% and {share(c8):.1f}% of the turns are of a new kind where pilot 6's text has {share(c6):.1f}%."),
         W(f"The fixed test text of fresh sessions. desk_world7.py's: {c7['replies']:,} replies, {c7['old_kinds']:,} of the old "
           f"kinds; {c7['n_see']:,} of steps shown ({c7['n_see_new']} of held-back things, {c7['n_see_path']} of paths), "
           f"{c7['n_drew']} of what it drew with something to say, {c7['n_choose']:,} choices ({c7['n_choose_new']} of "
           f"held-back pictures). desk_world8.py's: {c8['replies']:,} replies, {c8['old_kinds']:,} of the old kinds; with "
           f"something to say, {c8['n_sum']} of what it was told, {c8['n_who']} of who is in a room, {c8['n_more']} of a "
           f"count against a number and {c8['n_more_two']} against another count. (desk_world6.py's: {c6['replies']:,} and "
           f"{c6['old_kinds']:,}; desk_world4.py's, the reference's: 37,989 replies, all of the old kinds.) Counted with no "
           "network."),
         "", "WHAT RUNS",
         W("On the first rented machine's card (one RTX 5060 Ti), when pilot 2's revision has ended there: set "
           "pilot7_w7_cfb (desk_world7.py's text) and then set pilot7_w8_cfb (desk_world8.py's). Each: arm CFB, seeds 1, "
           "2, 3 side by side, about a million trained numbers, 6,000 updates of 64 readers x 256 characters, rates "
           "0.125 / 0.00032 / 0.002. These are pilot5_w4_cfb's and pilot6_w6_cfb's runs with the text changed and nothing "
           "else. Those two ran on the second machine's card; a different card does not give the same numbers to the "
           "last digit, which is one reason the marks below leave room. The second machine's card is held by v1.1's "
           "full-size run."),
         "",
         W("THE MARKS (for each set; fresh sessions, from rest; every seed is seeds 1, 2 and 3; a mean is over the three; "
           "a new kind's figure is of its turns with something to say; \"the reference\" is pilot5_w4_cfb, the same text "
           "with no new kind). They are pilot 6's marks, unchanged, each asked of the set that has the kind."),
         "  V0  The test is sound: questions about things told from rest and carried on agree within 10 points.",
         W(f"K1  NOTHING ELSE PAYS. Among the old kinds of turn: the five talk threads' mean is within 4 points of the "
           f"reference's ({t5(ref):.2f}) or above; \"I don't know.\" is within 5 points of its mean "
           f"({meanv(ref, 'not_told'):.2f}); practised pictures named are 95% or more on every seed; practised pictures from "
           f"memory are no more than 5 points below on the mean ({meanv(ref, 'd_told_old'):.2f}); held-back pictures named "
           f"({meanv(ref, 'd_outright_new'):.2f}) and from memory ({meanv(ref, 'd_told_new'):.2f}) no more than 8 below.",
           "  ", "      "),
         "  The picture's set (pilot7_w7_cfb):",
         W("E1  IT SEES. Steps shown are named right 60% of the time or more on every seed and 70% or more on the mean; "
           "held-back ones 40% or more on the mean.", "  ", "      "),
         W("E2  IT KNOWS WHAT IT DREW. \"What did you draw?\": 60% or more on the mean.", "  ", "      "),
         W("E3  IT DRAWS WHAT IT CHOSE. A picture of its own choosing, from after the picture said: 85% or more on the "
           "mean.", "  ", "      "),
         "  The talk's set (pilot7_w8_cfb):",
         W("T1  SEVERAL FACTS AT ONCE. Everything told about the person: 50% or more on the mean.", "  ", "      "),
         W("T2  A THREAD READ BACKWARDS. Who is in a room: 60% or more on the mean.", "  ", "      "),
         W("T3  A COUNT COMPARED. A count against a number said: 45% or more on the mean.", "  ", "      "),
         W("Reported beside the marks, not marks: each set against pilot 6's; \"Draw my picture.\", the picture asked in "
           "words and the drawing again after a change, in both sets (my reading above); each kind's empty reply; shapes "
           "and paths shown apart; held-back things shown and chosen; a count against another count; every thread; "
           "sessions of 30-48 turns; bits a character."),
         "",
         "THE RULE (written now; each set is read by itself)",
         W("V0 and K1 hold for a set, and at least two of its three kinds' marks: that half can be carried at this size. "
           "Its text is what the next step builds on. For the picture's half that step is the owner's idea of 15 "
           "December (a real thing and a drawing of it); the talk's half is joined to it again when both hold.",
           "  ", "  "),
         W("V0 holds and K1 fails for a set: its kinds cost too much at this size even alone. What it paid with is "
           "reported. The next step for that half is one kind at a time, or a larger network, which is the owner's to "
           "allow.", "  ", "  "),
         W("K1 holds and fewer than two of the three: the kinds that held are kept, and the look at the others says "
           "whether they need more practice, a larger network or a different form.", "  ", "  "),
         "  No revision of this pilot.",
         "", "WHAT I HAVE SEEN WHEN WRITING THIS",
         W("Pilot 6's digest and its closing note, and the digests before it. Of these two sets: nothing; no run of "
           "either has started. On these two texts: only the toy runs in the selftest (about 120,000 numbers, 200 "
           "updates), which show that the steps run and nothing else."),
         "", "WHAT I EXPECT (my chance that the line holds)",
         "  The picture's set: V0 90%.  K1 30%.  E1 65%.  E2 40%.  E3 90%.  V0, K1 and two of the three: 25%.",
         "  The talk's set:    V0 90%.  K1 50%.  T1 55%.  T2 40%.  T3 45%.  V0, K1 and two of the three: 25%.",
         W("My guesses for the means. The picture's set: steps shown and named 82, what it last drew 52, its own choice "
           "99; \"Draw my picture.\" 82 where the reference has "
           f"{meanv(ref, 'd_told'):.2f} and pilot 6 {meanv(a6, 'd_told'):.2f}; the five talk threads 76. The talk's set: "
           f"everything told 55, who is in a room 52, a count against a number 46; \"Draw my picture.\" 94; the five talk "
           "threads 75."),
         "Where I may be wrong, in the order I think likely:",
         W("- My reading of pilot 6. If the picture's set keeps \"Draw my picture.\" and the talk's set loses it, the two "
           "pictures are not what went wrong, and the cost came from the six together: from less practice of the old "
           "kinds, or from the bank being asked to hold more of everything.", "  ", "  "),
         W("- The talk's kinds may cost the talk threads as much alone as with the others, because they are read off the "
           "same links as the facts, the places and the counts.", "  ", "  "),
         W("- Three kinds may be learned no better than six: each has about as many turns as before, and the marks they "
           "missed were missed by 10 points and more, but for everything told (by half a point).", "  ", "  "),
         "", "COST",
         W("The first machine costs USD 0.138 an hour. Three CF runs side by side take 0.86 s an update there (pilot 2's "
           "revision); CFB's are slower, by a part I have not measured on that card. I expect 1.2 to 1.6 s an update: 2 "
           f"to 2.7 hours a set, 4 to 5.5 hours for both with their tests, USD 0.55 to 0.75. {billed_words}")]
    text = "\n".join(L) + "\n"
    bad = [x for x in text.split("\n") if len(x) > 118]
    assert not bad, bad
    open(out, "w").write(text)
    return f"{out}: {len(text.splitlines())} lines, {len(text)} characters"


# ---- pilot 8: a real thing and a drawing of it (the cell that calls this prints the text) ----
def build_marks8(out, c9, p5, p6, t):
    """pass_marks_v1_pilot8.txt with the clock's own time. c9: the fixed test text's counts in picture world 9
    (count_test9.py). p5[4] is the reference set (the same text with none of these turns). t: clock times and
    readings taken from logs, as words."""
    now, syd, s_syd, s_utc = stamp_now()
    assert syd.day == 16 and now.day == 15
    ref, a6 = rows_of(p5[4]), rows_of(p6)
    t5 = lambda rows: mean(talk5(r_) for r_ in rows)  # noqa: E731
    share = 100 * c9["n_new_kinds"] / c9["replies"]
    assert c9["n_see"] == c9["n_see_clean"] + c9["n_see_real"] and c9["n_own"] == c9["n_own_real"] + c9["n_own_clean"]
    assert c9["replies"] == c9["old_kinds"] + c9["n_new_kinds"] and c9["n_new_kinds"] == c9["n_see"] + c9["n_own"]
    L = ["PASS MARKS FOR THE EIGHTH PILOT: A REAL THING AND A DRAWING OF IT (THE OWNER'S IDEA OF 15 DECEMBER)",
         W(f"Written by Claude (an AI assistant made by Anthropic) at {s_syd} Sydney time on 16 December 2026 ({s_utc} UTC on "
           "15 December), before any run of set pilot8_w9_cfb. Scripts: desk_world9.py (the text: desk_world4.py's with "
           "things shown, clean and real, and the companion's own drawing of a thing shown), desk_world6.py (the "
           "generator of the new turns: switches added for this text, off elsewhere; the texts of worlds 4, 6, 7 and 8 "
           f"are the last commit's to the character, compared on four readers and two session lengths at {t['same']} "
           "UTC), circuit_v1_long.py (picture world 9), circuit_v1_chat.py, vast_v1_pilot8_16_dec.sh. On my machine, on "
           f"these files: the eight texts' selftests passed at {t['texts']} UTC, the practice script's eight items at "
           f"{t['long']} UTC and the chat's five at {t['chat']} UTC. The files' sha256 begin: {t['sha']}."),
         "", "WHY",
         W("The owner sent a picture at 21:44 UTC on 15 December: a photograph of a fox, and beside it a drawing of the "
           "same fox in the same pose. His question: whether the model could come to understand the difference between "
           "the two, and then try its own once it is able to. A photograph is out of this model's reach: it has no eye "
           "for pixels and it is small. The idea itself is not. What the picture shows is one thing made two ways, and "
           "the skill is to see the same thing in both and to make the second from the first: to keep what matters and "
           "leave the rest out. That fits this model's world of pen steps, and pilot 6 showed the first half of it at "
           f"this size: shown a drawing's steps, the small networks named the drawing {meanv(a6, 'd_see'):.2f} times in 100."),
         "", "WHERE THIS STANDS WITH PILOT 7",
         W("Pilot 7 (registered at 22:53 UTC, not started) says that if its picture's half holds, the owner's idea is "
           "built on that half's text. That step stays as written and follows pilot 7. This pilot asks an earlier and "
           "smaller question and does not wait for it: with nothing else new beside them, can these turns be learnt at "
           "this size at all, and what do they cost? So its text is desk_world4.py's with these two kinds of turn alone. "
           "It runs first on the same machine, because it is the owner's own idea and a first answer can reach him the "
           "same evening; pilot 7 starts when it ends. Each has its marks written before either has run."),
         "", "THE TEXT (desk_world9.py)",
         "  a drawing     is clean: every leg the same length and nothing else.                    666888",
         "  a real thing  is the same legs, rough: some legs have a bump in them, a step to one    68626888",
         "                side, a step on and a step back.",
         W("A bump goes round one of the leg's own steps, so a leg keeps its length, and it starts and ends with a step of "
           "its own. Nothing tiny is real: a leg of two steps has no room for a bump. Each leg of a real thing has a bump "
           "with chance one in two, and at least one leg has one. Read from the left, a side step, a step on and the "
           "step back are always a bump and nothing else: every real thing the text can make (2,613,920 of them) was "
           "read back that way on my machine at 23:01 UTC on 15 December, and the selftest reads back every one of up "
           "to three legs.", "  ", "  "),
         "  Two kinds of turn, each worked out by rule, so a reply is exactly right or it is not:",
         "  see   steps are shown and it says what they are. A real thing it calls real, and names the same thing:",
         "            Q: What is this: 666888?        A: ru: a small left corner going right.",
         "            Q: What is this: 68626888?      A: ru: a real small left corner going right.",
         "  own   it is shown a thing, most often a real one, and asked for its own drawing of it. It says the legs and",
         "        draws them clean: the real thing as a drawing.",
         "            Q: Draw this: 68626888.         A: ru: 666888",
         W("The things shown are the text's named shapes and, about one in five, paths (legs that are no shape's). A "
           "held-back picture's or path's steps, clean or real, are shown only to test readers: a test reader is asked "
           "to draw, from the real thing alone, a picture that no practice text holds. About one turn in ten is of "
           f"these kinds ({share:.1f}% in the test text); every other turn is desk_world4.py's.", "  ", "  "),
         W(f"The fixed test text of fresh sessions holds {c9['replies']:,} replies, {c9['old_kinds']:,} of them desk_world4.py's "
           f"kinds and {c9['n_new_kinds']:,} these. Shown and to be named: {c9['n_see_clean']:,} drawings and "
           f"{c9['n_see_real']:,} real things ({c9['n_see_real_new']} of the real things held-back ones; {c9['n_see_path']} of "
           f"the {c9['n_see']:,} paths, {c9['n_see_real_path']} of those real). Its own drawing: {c9['n_own']:,} turns, "
           f"{c9['n_own_real']:,} of a real thing ({c9['n_own_real_new']} of a held-back real thing) and {c9['n_own_clean']:,} "
           f"of a drawing; {c9['n_own_new']} of a held-back thing and {c9['n_own_path']} of a path in all. Counted with no "
           f"network at {t['count']} UTC.", "  ", "  "),
         "", "WHAT RUNS",
         W(f"{t['where']} Set pilot8_w9_cfb: arm CFB, seeds 1, 2, 3 side by side, about a million trained numbers, 6,000 "
           "updates of 64 readers x 256 characters, rates 0.125 / 0.00032 / 0.002. These are pilot5_w4_cfb's three runs "
           "with the text changed and nothing else, and are read against them."),
         "",
         W("THE MARKS (fresh sessions, from rest; every seed is seeds 1, 2 and 3; a mean is over the three; a reply is "
           "right only if every character is; \"the reference\" is pilot5_w4_cfb, the same text with none of these turns)"),
         "  V0  The test is sound: questions about things told from rest and carried on agree within 10 points.",
         W(f"K1  NOTHING ELSE PAYS. Among desk_world4.py's kinds of turn: the five talk threads' mean is within 4 points of "
           f"the reference's ({t5(ref):.2f}) or above; \"I don't know.\" is within 5 points of its mean "
           f"({meanv(ref, 'not_told'):.2f}); practised pictures named are 95% or more on every seed; practised pictures from "
           f"memory are no more than 5 points below on the mean ({meanv(ref, 'd_told_old'):.2f}); held-back pictures named "
           f"({meanv(ref, 'd_outright_new'):.2f}) and from memory ({meanv(ref, 'd_told_new'):.2f}) no more than 8 below. "
           "(Pilot 6's and pilot 7's K1, unchanged.)", "  ", "      "),
         W(f"R1  IT NAMES A DRAWING IT IS SHOWN. A drawing's steps shown ({c9['n_see_clean']:,} replies): named right, and "
           "not called real, 70% of the time or more on the mean.", "  ", "      "),
         W(f"R2  IT KNOWS THE REAL THING. A real thing's steps shown ({c9['n_see_real']:,}): called real and named right "
           "50% of the time or more on the mean. With R1 this is telling the two apart and seeing the same thing in "
           "both.", "  ", "      "),
         W(f"R3  ITS OWN DRAWING OF A REAL THING. Shown a real thing and asked to draw it ({c9['n_own_real']}): the legs "
           "said and the steps drawn clean, right 50% of the time or more on the mean; and of a held-back real thing "
           f"({c9['n_own_real_new']}), 25% or more on the mean.", "  ", "      "),
         W("Reported beside the marks, not marks: held-back real things named; its own drawing of a drawing shown (a "
           "copy), of paths, of every held-back thing; things named with shapes and paths apart; every thread; the "
           "drawings; sessions of 30-48 turns; bits a character; and what each network types for the sample session's "
           "three new lines (a drawing shown, a real thing shown, a real thing to draw)."),
         "",
         "THE RULE (written now)",
         W("V0 fails: the test itself is in doubt, and no other line is read until it is understood.", "  ", "  "),
         W("V0, K1, R1, R2 and R3 hold: at this size the model tells a real thing from a drawing, sees the same thing in "
           "both and draws its own. I report it to the owner as his idea working in the model's own world, and put the "
           "next steps to him: these turns in the text of the next full-size run (with pilot 7's picture kinds if that "
           "half holds), and a harder real thing (legs of uneven length, extra marks) on the way to an eye for pixels.",
           "  ", "  "),
         W("V0 and K1 hold and one or more of R1 to R3 fail: reported as what it can and cannot yet do. The part that "
           "fell short gets one more pilot with its own marks if the digest's figures (shapes and paths apart, "
           "held-back things apart, a copy against a real thing) say what would help: more of those turns, a gentler "
           "real thing, or the thing named before it is drawn. If they do not, it waits for a larger network.",
           "  ", "  "),
         W("V0 holds and K1 fails: these turns cost too much at this size as they are. Reported as that, with what it "
           "paid and whichever of R1 to R3 held; the next step is fewer of them (one turn in twenty), with its own "
           "marks.", "  ", "  "),
         "  No revision of this pilot.",
         "", "WHAT I HAVE SEEN WHEN WRITING THIS",
         W("Pilot 6's digest and closing note: steps shown and named "
           f"{three_(colv(a6, 'd_see'))} (shapes {three_(colv(a6, 'd_see_shape'))}, paths {three_(colv(a6, 'd_see_path'))}), in "
           "a text with five other new kinds. Of pilot 7: nothing; it has not started. On this text: only the toy run "
           "in the selftest (about 120,000 numbers, 200 updates), which shows that the steps run and nothing else. No "
           "network of any size has practised on a real thing."),
         "", "WHAT I EXPECT (my chance that the line holds)",
         "  V0 90%.  K1 40%.  R1 75%.  R2 40%.  R3 30%.  All five: 8%.",
         W("My guesses for the means. A drawing shown and named 82. A real thing shown, called real and named 45. Its own "
           "drawing of a real thing 40; of a held-back real thing 18; of a drawing shown (a copy) 80. The five talk "
           f"threads 76 where the reference has {t5(ref):.2f}; \"Draw my picture.\" 88 where it has "
           f"{meanv(ref, 'd_told'):.2f}."),
         "Where I may be wrong, in the order I think likely:",
         W("- What it costs. Things shown are other pictures' steps passing through a session in which \"Draw my "
           f"picture.\" must still be answered from memory. Pilot 6 lost {meanv(ref, 'd_told_old') - meanv(a6, 'd_told_old'):.0f} "
           f"points there on practised pictures ({meanv(ref, 'd_told_old'):.2f} to {meanv(a6, 'd_told_old'):.2f}) with six new "
           "kinds; I do not know how much of that came from steps shown and how much from what it last drew, which "
           "pilot 7 is to tell. If steps shown were the cause, K1 fails here too.", "  ", "  "),
         W("- Paths. Pilot 6's networks named a path shown about a third of the time, where shapes were 88 to 96, and "
           "one thing in five shown here is a path. With bumps in them they will be harder still. The marks are of "
           "shapes and paths together, so a mark can hold on shapes alone; the digest gives paths apart, for things "
           "named (drawings and real things together) and for its own drawings, and I report them.", "  ", "  "),
         W("- The bump may be easy and the thing hard, or the other way round: it may say real for everything rough and "
           "name the wrong thing, or name the thing and not say real. Either is half of the idea; the marks ask for "
           "both in one reply, and the digest does not tell the halves apart beyond the three sample lines.", "  ", "  "),
         W("- Its own drawing asks for two new things in one reply, reading through the bumps and drawing clean, with no "
           "name said in between. Saying what it sees first helped everywhere else (pilots 4 and 5). If R3 fails and R2 "
           "holds, the reply should name the thing before it draws it.", "  ", "  "),
         "", "COST",
         W(t["cost"])]
    text = "\n".join(L) + "\n"
    bad = [x for x in text.split("\n") if len(x) > 118]
    assert not bad, bad
    open(out, "w").write(text)
    return f"{out}: {len(text.splitlines())} lines, {len(text)} characters"


# ---- judging the small trials (pilots 6, 7, 8) and pilot 2's revision; every figure from a digest ----
def _val(r, k):
    return k(r) if callable(k) else r[k]


OLD_ROWS = [("questions about things told", "told"), ("the same, 11 turns or more later", "turns_11+"),
            ("the five talk threads' mean", talk5), ('"I don\'t know."', "not_told"), ("sessions of 30-48 turns", "long"),
            ("practised pictures named", "d_outright_old"), ("held-back pictures named", "d_outright_new"),
            ("practised pictures from memory", "d_told_old"), ("held-back pictures from memory", "d_told_new"),
            ("drawn again after any change", "d_told_after_change"), ("the picture asked in words", "t_picture"),
            ("practised paths", "d_path_old"), ("practised legs at a held-back size", "d_path_new_size"),
            ("legs never practised at any size", "d_path_never"), ("bits a character", "bits")]


def _cell(x, key):
    if x is None:
        return "     -"
    return f"{x:.4f}".lstrip("0").rjust(6) if key == "bits" else f"{x:6.2f}"


def table_two(a, ref, head_a, head_ref, width=40):
    """The old kinds of turn, the set's three seeds beside the reference's three."""
    out = ["  " + "the old kinds of turn".ljust(width) + head_a.ljust(23) + head_ref]
    for label, k in OLD_ROWS:
        out.append(("  " + label.ljust(width) + " ".join(_cell(_val(r, k), k) for r in a) + "     "
                    + " ".join(_cell(_val(r, k), k) for r in ref)).rstrip())
    return out


def table_new(a, rows, width=40):
    out = []
    for label, k in rows:
        out.append(("  " + label.ljust(width) + " ".join(_cell(r.get(k), k) for r in a)).rstrip())
    return out


def judge_v0(*sets):
    gap = max(abs(r["told"] - r["on_told"]) for rows in sets for r in rows)
    return gap <= 10, f"from rest and carried on differ by {gap:.2f} at most"


def judge_k1(a, ref):
    """K1 of pilots 6, 7 and 8: (holds, the parts as words, the parts as (name, holds, set's figure, reference's))."""
    t5a, t5r = mean(talk5(r) for r in a), mean(talk5(r) for r in ref)
    parts = [("the five talk threads' mean", t5a >= t5r - 4, t5a, t5r, "within 4 asked"),
             ('"I don\'t know."', meanv(a, "not_told") >= meanv(ref, "not_told") - 5, meanv(a, "not_told"),
              meanv(ref, "not_told"), "within 5 asked"),
             ("practised pictures named", min(colv(a, "d_outright_old")) >= 95, None, None, None),
             ("practised pictures from memory", meanv(a, "d_told_old") >= meanv(ref, "d_told_old") - 5,
              meanv(a, "d_told_old"), meanv(ref, "d_told_old"), "no more than 5 below asked"),
             ("held-back pictures named", meanv(a, "d_outright_new") >= meanv(ref, "d_outright_new") - 8,
              meanv(a, "d_outright_new"), meanv(ref, "d_outright_new"), "no more than 8 below asked"),
             ("held-back pictures from memory", meanv(a, "d_told_new") >= meanv(ref, "d_told_new") - 8,
              meanv(a, "d_told_new"), meanv(ref, "d_told_new"), "no more than 8 below asked")]
    words = []
    for name, ok, x, y, asked in parts:
        lead = "holds" if ok else "FAILS"
        if x is None:
            words.append(f"{lead}: {name} {three_(colv(a, 'd_outright_old'))} (95 or more on every seed asked)")
        else:
            words.append(f"{lead}: {name} {x:.2f} against {y:.2f} ({asked}: {x - y:+.2f})")
    return all(p[1] for p in parts), words, parts


def judge_marks(a, specs):
    """specs: [(mark, title, [(key, 'mean' or 'every', threshold, what)])] -> {mark: holds}, lines."""
    held, lines = {}, []
    for mark, title, conds in specs:
        ok, bits = True, []
        for key, how, thr, what in conds:
            v = colv(a, key)
            assert all(x is not None for x in v), (mark, key, v)
            good = (mean(v) >= thr) if how == "mean" else (min(v) >= thr)
            ok = ok and good
            asked = f"{thr} on the mean asked" if how == "mean" else f"{thr} on every seed asked"
            bits.append(f"{what} {three_(v)}, mean {mean(v):.2f} ({asked}{'' if good else ': missed'})")
        held[mark] = ok
        lines.append(W(f"{mark}  {'PASSES' if ok else 'FAILS'}: " + "; ".join(bits) + ".", "  ", "      "))
    return held, lines


MARKS8 = [("R1", "it names a drawing it is shown", [("d_see_clean", "mean", 70, "a drawing shown and named")]),
          ("R2", "it knows the real thing", [("d_see_real", "mean", 50, "a real thing shown, called real and named")]),
          ("R3", "its own drawing of a real thing", [("d_own_real", "mean", 50, "its own drawing of a real thing"),
                                                     ("d_own_real_new", "mean", 25, "of a held-back real thing")])]
MARKS7P = [("E1", "it sees", [("d_see", "every", 60, "steps shown and named"), ("d_see", "mean", 70, "the same"),
                              ("d_see_new", "mean", 40, "held-back ones")]),
           ("E2", "it knows what it drew", [("d_drew", "mean", 60, "what it last drew")]),
           ("E3", "it draws what it chose", [("d_choose", "mean", 85, "a picture of its own choosing, from after the picture said")])]
MARKS7T = [("T1", "several facts at once", [("d_sum", "mean", 50, "everything told about the person")]),
           ("T2", "a thread read backwards", [("d_who", "mean", 60, "who is in a room")]),
           ("T3", "a count compared", [("d_more", "mean", 45, "a count against a number said")])]


def judge_set(a, ref, specs):
    """V0, K1 and a set's own marks: ({mark: holds}, lines of words)."""
    v0, v0w = judge_v0(a)
    k1, k1w, _ = judge_k1(a, ref)
    held, lines = judge_marks(a, specs)
    out = [f"  V0  {'PASSES' if v0 else 'FAILS'}: {v0w}.",
           W(f"K1  {'PASSES' if k1 else 'FAILS'}. " + "; ".join(k1w) + ".", "  ", "      ")] + lines
    return dict(V0=v0, K1=k1, **held), out


def judge_pilot2(w2, w1):
    """V0 and W1-W4 of pass_marks_v1_pilot2.txt from the wider world's set and the old world's."""
    v0, v0w = judge_v0(w2, w1)
    n2, n1 = colv(w2, "held_outright"), colv(w1, "held_outright")
    m2, m1 = colv(w2, "held_from_told"), colv(w1, "held_from_told")
    w1ok = min(n2) >= 50 and mean(n2) >= mean(n1) + 20
    w2ok = min(m2) >= 30 and mean(m2) >= mean(m1) + 15
    said = colv(w2, "d_says_edit")
    w3ok = min(said) >= 80
    t2, t1 = mean(talk5(r) for r in w2), mean(talk5(r) for r in w1)
    named = colv(w2, "d_outright_old")
    w4ok = t2 >= t1 - 4 and min(named) >= 95
    lines = [f"  V0  {'PASSES' if v0 else 'FAILS'} in both sets ({v0w}).",
             W(f"W1  {'PASSES' if w1ok else 'FAILS'}: held-back pictures named {three_(n2)} against 50 on every seed; the mean "
               f"is {mean(n2):.2f} against the old world's {mean(n1):.2f}, a gap of {mean(n2) - mean(n1):.2f} where 20 was "
               "asked.", "  ", "      "),
             W(f"W2  {'PASSES' if w2ok else 'FAILS'}: held-back pictures from memory {three_(m2)} against 30 on every seed; "
               f"the mean is {mean(m2):.2f} against the old world's {mean(m1):.2f}, a gap of {mean(m2) - mean(m1):.2f} where "
               "15 was asked.", "  ", "      "),
             W(f"W3  {'PASSES' if w3ok else 'FAILS'}: the whole picture said after a change of one word {three_(said)} "
               "against 80 on every seed.", "  ", "      "),
             W(f"W4  {'PASSES' if w4ok else 'FAILS'}: the talk threads' mean is {t2:.2f} against {t1:.2f} (within 4 asked), "
               f"and practised pictures named are {min(named):.2f} to {max(named):.2f} (95 on every seed asked).",
               "  ", "      ")]
    return dict(V0=v0, W1=w1ok, W2=w2ok, W3=w3ok, W4=w4ok), lines


# ---- notes: a head with the clock's own time, then wrapped paragraphs ----
def note_head(n, title, extra=""):
    now, syd, s_syd, s_utc = stamp_now()
    month = lambda d: f"{d.day} {d:%B}"  # noqa: E731
    when = f"{s_syd} Sydney time on {month(syd)}, {s_utc} UTC" + (f" on {month(now)}" if now.date() != syd.date() else "")
    return W(f"NOTE {n} ({when}{extra}): {title}")


def note_text(n, title, paras, extra=""):
    """A note: its head, then each paragraph wrapped; a paragraph that is a list is kept as its own lines."""
    out = [note_head(n, title, extra)]
    for p in paras:
        out += p if isinstance(p, list) else [W(p)]
    text = "\n".join(out) + "\n"
    bad = [x for x in text.split("\n") if len(x) > 118]
    assert not bad, bad
    return text


def append_note(path, text):
    """Add a note to a pass-marks file: one empty line, then the note. Returns the file's new sha256."""
    old = open(path).read()
    assert old.endswith("\n") and text.endswith("\n") and text.startswith("NOTE ")
    assert "\n" + text.split("(")[0] + "(" not in old, "a note of that number is already there"
    open(path, "w").write(old + "\n" + text)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


P2_ROWS = [("held-back pictures named", "held_outright"), ("held-back pictures from memory", "held_from_told"),
           ("practised pictures named", "d_outright_old"), ("practised pictures from memory", "d_told_old"),
           ('"Draw my picture.", every picture', "from_told"), ("the picture asked in words", "t_picture"),
           ("questions about things told", "told"), ("the five talk threads' mean", talk5), ('"I don\'t know."', "not_told")]


def table_pilot2(w1, w2, head1, head2, width=44):
    """Pilot 2's table: the old world's three seeds beside the wider world's. The old world's digest has no
    practised-apart columns: there they are worked out as its test does, or left out ('-')."""
    out = ["  " + " " * width + head1.ljust(26) + head2]
    for label, k in P2_ROWS:
        def cells(rows):
            return " ".join(_cell(_val(r, k) if callable(k) or k in r else None, k) for r in rows)
        out.append(("  " + label.ljust(width) + cells(w1) + "       " + cells(w2)).rstrip())
    return out


# ---- pilot 9: pilot 8's turns at half the share (picture world 10) ----
MARKS9 = MARKS8                                              # R1, R2 and R3 unchanged


def build_marks9(out, c10, c9, p5, d8, d6, t):
    """pass_marks_v1_pilot9.txt with the clock's own time. c10, c9: the fixed test texts' counts in picture worlds 10
    and 9 (count_test10.py, count_test9.py). p5[4] is the reference set (the same text with none of these turns),
    d8 pilot 8's digest, d6 pilot 6's. t: clock times and readings taken from logs, as words."""
    now, syd, s_syd, s_utc = stamp_now()
    assert syd.day == 16 and now.day == 16
    ref, a8, a6 = rows_of(p5[4]), rows_of(d8), rows_of(d6)
    t5 = lambda rows: mean(talk5(r_) for r_ in rows)  # noqa: E731
    share, share9 = 100 * c10["n_new_kinds"] / c10["replies"], 100 * c9["n_new_kinds"] / c9["replies"]
    assert c10["n_see"] == c10["n_see_clean"] + c10["n_see_real"] and c10["n_own"] == c10["n_own_real"] + c10["n_own_clean"]
    assert c10["replies"] == c10["old_kinds"] + c10["n_new_kinds"] and c10["n_new_kinds"] == c10["n_see"] + c10["n_own"]
    assert 4 < share < 6 and 9 < share9 < 11
    L = ["PASS MARKS FOR THE NINTH PILOT: A REAL THING AND A DRAWING OF IT, HALF AS OFTEN (THE NEXT STEP BY PILOT 8'S RULE)",
         W(f"Written by Claude (an AI assistant made by Anthropic) at {s_syd} Sydney time on 16 December 2026 ({s_utc} UTC), "
           "before any run of set pilot9_w10_cfb. Scripts: desk_world10.py (the text: desk_world9.py's with half as many of "
           "its two kinds of turn), desk_world6.py (the generator; its text is not changed, only the third item of its "
           "selftest, which now asks for the share the text itself sets; the texts of worlds 4, 6, 7, 8 and 9 are the last "
           f"commit's to the character, compared on four readers and two session lengths at {t['same']} UTC), "
           "circuit_v1_long.py (picture world 10, scored and its sample session typed as world 9's), circuit_v1_chat.py, "
           "circuit_v1_real_look.py (the look, for worlds 9 and 10; its list and its sorting unchanged), "
           f"vast_v1_pilot9_16_dec.sh. On my machine, on these files: the nine texts' selftests passed at {t['texts']} UTC, "
           f"the look's five items at {t['look']} UTC, the practice script's eight items at {t['long']} UTC and the chat's "
           f"five at {t['chat']} UTC. The files' sha256 begin: {t['sha']}."),
         "", "WHY",
         W("Pilot 8 (pass_marks_v1_pilot8.txt, NOTE 2) put the owner's idea of 15 December, a real thing and a drawing of "
           "it, into this model's world of pen steps, with one turn in ten of two new kinds. The three small networks "
           f"learnt it: a drawing shown was named {meanv(a8, 'd_see_clean'):.2f} times in 100, a real thing shown was called "
           f"real and named {meanv(a8, 'd_see_real'):.2f}, and their own drawing of a real thing was right "
           f"{meanv(a8, 'd_own_real'):.2f} (of a held-back real thing {meanv(a8, 'd_own_real_new'):.2f}). The same networks lost "
           f"more of what they could already do than that pilot's K1 allows: the five talk threads' mean fell to {t5(a8):.2f} "
           f"from {t5(ref):.2f} (4 points allowed) and held-back pictures from memory to {meanv(a8, 'd_told_new'):.2f} from "
           f"{meanv(ref, 'd_told_new'):.2f} (8 allowed). Its rule, written before it ran: V0 holds and K1 fails, so these turns "
           "cost too much at this size as they are, and the next step is fewer of them (one turn in twenty), with its own "
           "marks. This is that step."),
         "", "WHAT IT ASKS",
         W("Two things, each on three seeds. First, whether at half the share nothing else pays more than K1 allows. "
           "Second, whether the turns are still learnt with half the practice: pilot 8's three marks, at the same "
           "heights. One answer without the other is no use: a text that keeps the talk and does not teach the turns "
           "gains nothing, and pilot 8 was already the other way round."),
         "", "THE TEXT (desk_world10.py)",
         W(f"desk_world9.py's with one switch at half: about one turn in twenty is of the two new kinds ({share:.1f}% in the "
           f"test text; desk_world9.py's has {share9:.1f}%). The kinds, their proportion to each other (two things shown to "
           "be named for each one to be drawn), the real things (each leg has a bump with chance one in two, nothing "
           "tiny is real), the paths among the things shown (about one in five) and the held-back things shown only to "
           "test readers are desk_world9.py's. Every other turn is desk_world4.py's.", "  ", "  "),
         "  see   steps are shown and it says what they are. A real thing it calls real, and names the same thing:",
         "            Q: What is this: 666888?        A: ru: a small left corner going right.",
         "            Q: What is this: 68626888?      A: ru: a real small left corner going right.",
         "  own   it is shown a thing, most often a real one, and asked for its own drawing of it:",
         "            Q: Draw this: 68626888.         A: ru: 666888",
         W(f"The fixed test text of fresh sessions holds {c10['replies']:,} replies, {c10['old_kinds']:,} of them "
           f"desk_world4.py's kinds and {c10['n_new_kinds']:,} these. Shown and to be named: {c10['n_see_clean']:,} drawings "
           f"and {c10['n_see_real']:,} real things ({c10['n_see_real_new']} of the real things held-back ones; "
           f"{c10['n_see_path']} of the {c10['n_see']:,} paths, {c10['n_see_real_path']} of those real). Its own drawing: "
           f"{c10['n_own']:,} turns, {c10['n_own_real']:,} of a real thing ({c10['n_own_real_new']} of a held-back real thing) "
           f"and {c10['n_own_clean']:,} of a drawing; {c10['n_own_new']} of a held-back thing and {c10['n_own_path']} of a path "
           f"in all. Counted with no network at {t['count']} UTC. Pilot 8's test text had {c9['n_new_kinds']:,} of these turns, "
           "so each mark here rests on about half as many replies: one reply of a held-back real thing drawn is "
           f"{100 / c10['n_own_real_new']:.1f} points on a seed.", "  ", "  "),
         "", "WHAT RUNS",
         W("The first rented machine (one RTX 5060 Ti, 16 GB), from a new folder of this commit, when pilot 7's two sets "
           "have ended there (about 05:30 UTC). The machine's own selftests run in that gap and not before: pilot 8's look "
           "showed that work on the machine's processors beside a running set slows the set (1.9 s an update against "
           "1.02). The launch script's checkgo runs the selftests and starts the three runs only if every one passes; if "
           "one fails, nothing starts. Set pilot9_w10_cfb: arm CFB, seeds 1, 2, 3 side by side, about a million trained "
           "numbers, 6,000 updates of 64 readers x 256 characters, rates 0.125 / 0.00032 / 0.002. These are "
           "pilot8_w9_cfb's three runs with the share changed and nothing else. They are read against pilot5_w4_cfb (the "
           "same text with none of these turns) and stand beside pilot8_w9_cfb (one turn in ten). When they have ended, "
           "pilot 8's look (circuit_v1_real_look.py: the same 36 things, the same sorting) is run on the three networks."),
         "",
         W("THE MARKS (fresh sessions, from rest; every seed is seeds 1, 2 and 3; a mean is over the three; a reply is "
           "right only if every character is; \"the reference\" is pilot5_w4_cfb, the same text with none of these turns)"),
         "  V0  The test is sound: questions about things told from rest and carried on agree within 10 points.",
         W(f"K1  NOTHING ELSE PAYS. Among desk_world4.py's kinds of turn: the five talk threads' mean is within 4 points of "
           f"the reference's ({t5(ref):.2f}) or above; \"I don't know.\" is within 5 points of its mean "
           f"({meanv(ref, 'not_told'):.2f}); practised pictures named are 95% or more on every seed; practised pictures from "
           f"memory are no more than 5 points below on the mean ({meanv(ref, 'd_told_old'):.2f}); held-back pictures named "
           f"({meanv(ref, 'd_outright_new'):.2f}) and from memory ({meanv(ref, 'd_told_new'):.2f}) no more than 8 below. "
           "(K1 of pilots 6, 7 and 8, unchanged.)", "  ", "      "),
         W(f"R1  IT NAMES A DRAWING IT IS SHOWN. A drawing's steps shown ({c10['n_see_clean']:,} replies): named right, and "
           "not called real, 70% of the time or more on the mean.", "  ", "      "),
         W(f"R2  IT KNOWS THE REAL THING. A real thing's steps shown ({c10['n_see_real']:,}): called real and named right "
           "50% of the time or more on the mean.", "  ", "      "),
         W(f"R3  ITS OWN DRAWING OF A REAL THING. Shown a real thing and asked to draw it ({c10['n_own_real']}): the legs "
           "said and the steps drawn clean, right 50% of the time or more on the mean; and of a held-back real thing "
           f"({c10['n_own_real_new']}), 25% or more on the mean. (R1, R2 and R3 are pilot 8's, unchanged.)", "  ", "      "),
         W("Reported beside the marks, not marks: each part of K1 beside pilot 8's (does half the share cost half as "
           "much?); held-back real things named; its own drawing of a drawing shown (a copy), of paths, of every "
           "held-back thing; things named with shapes and paths apart; every thread; the drawings; sessions of 30-48 "
           "turns; bits a character; what each network types for the sample session's three new lines; and the look's "
           "counts beside pilot 8's."),
         "",
         "THE RULE (written now)",
         W("V0 fails: the test itself is in doubt, and no other line is read until it is understood.", "  ", "  "),
         W("V0, K1, R1, R2 and R3 hold: at one turn in twenty the small network carries the owner's idea and nothing "
           "else pays more than the marks allow. desk_world10.py is put to the owner as the text of the next full-size "
           "run after v1.1's, and with it the next steps: a harder real thing (legs of uneven length, extra marks), and "
           "how these turns stand with pilot 7's picture kinds if that half holds.", "  ", "  "),
         W("V0 and K1 hold and one or more of R1 to R3 fail: at this size the turns are learnt at one in ten, where they "
           "cost, and not at one in twenty, where they do not. Reported as that, with which part fell short and by how "
           "much. No third share is tried at this size: whether a full-size network carries them goes to the owner as a "
           "question, with both pilots' figures.", "  ", "  "),
         W("V0 holds and K1 fails: half the share did not buy back what the old kinds lost. Reported with K1's parts "
           "beside pilot 8's. If the loss is about half of pilot 8's, the cost goes with the share; if it is as large "
           "as pilot 8's, the small network pays for having the skill at all. In both cases no further pilot of these "
           "turns at this size: whether they go into a full-size run is the owner's to decide, with both pilots' "
           "figures.", "  ", "  "),
         "  No revision of this pilot.",
         "", "WHAT I HAVE SEEN WHEN WRITING THIS",
         W("Everything of pilot 8: its digest, its look (108 replies) and its closing note. Of pilot 7, which is running: "
           "its first 1,000 updates' practice lines (bits and told-questions during practice), which are no result. On "
           "this text: only the toy run in the selftest (about 120,000 numbers, 200 updates), which shows that the steps "
           "run and nothing else. No network has practised on desk_world10.py."),
         "", "WHAT I EXPECT (my chance that the line holds)",
         "  V0 90%.  K1 55%.  R1 85%.  R2 90%.  R3 75%.  All five: 30%.",
         W("My guesses for the means. A drawing shown and named 81. A real thing shown, called real and named 78. Its own "
           "drawing of a real thing 80; of a held-back real thing 40; of a drawing shown (a copy) 84. The five talk "
           f"threads 76.0 where the reference has {t5(ref):.2f} and pilot 8 had {t5(a8):.2f}; held-back pictures from memory 85 "
           f"({meanv(ref, 'd_told_new'):.2f}; {meanv(a8, 'd_told_new'):.2f}); \"Draw my picture.\" 94.5 ({meanv(ref, 'd_told'):.2f}; "
           f"{meanv(a8, 'd_told'):.2f})."),
         "Where I may be wrong, in the order I think likely:",
         W("- The cost may not go with the share. I guess that it halves: each such turn passes another picture's steps "
           "through a session in which the person's picture, the cups and the counts have to be kept, and half as many "
           "turns disturb half as often. If instead the small network pays for having the skill at all (its numbers "
           "shared between the old kinds and the new), the loss stays near pilot 8's while R1 to R3 hold, and K1 fails "
           "again.", "  ", "  "),
         W("- Three seeds are few for K1. The talk threads' mean differs between seeds by more than the 4 points K1 "
           f"allows (pilot 8: {three_([talk5(r_) for r_ in a8])}; the reference: {three_([talk5(r_) for r_ in ref])}), so a true "
           f"loss of 3 points can read as 5. Seed 2's count thread ({min(colv(a8, 't_count')):.2f} in pilot 8) is the kind of "
           "thing that decides it.", "  ", "  "),
         W("- With half the practice the turns may be learnt less than I guess. R1's 70 is the nearest height: pilot 6's "
           f"networks, in a text with five other new kinds, named things shown {meanv(a6, 'd_see'):.2f} times in 100, and a "
           f"path shown, a fifth of the things here, was named {meanv(a6, 'd_see_path'):.2f} times there and "
           f"{meanv(a8, 'd_see_path'):.2f} in pilot 8.", "  ", "  "),
         W(f"- A held-back real thing drawn rests on {c10['n_own_real_new']} replies a seed. The mark is of the mean of "
           "three seeds, and it can still move by several points by chance.", "  ", "  "),
         "", "COST",
         W(t["cost"])]
    text = "\n".join(L) + "\n"
    bad = [x for x in text.split("\n") if len(x) > 118]
    assert not bad, bad
    open(out, "w").write(text)
    return f"{out}: {len(text.splitlines())} lines, {len(text)} characters"
