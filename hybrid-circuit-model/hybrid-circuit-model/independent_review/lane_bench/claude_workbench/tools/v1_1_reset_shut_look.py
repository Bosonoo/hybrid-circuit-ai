#!/usr/bin/env python3
"""V1.1 with its reset line held shut: does it answer from the session before? A look, not a test.

Written by Claude (an AI assistant made by Anthropic) on 16 December 2026. It trains nothing and changes nothing.

WHY. Run 3's test says that with the reset line held shut, "I don't know." about things not told falls from 99.9 to
about 20 in 100 (pass_marks_v1_run3.txt, NOTE 4). I told the owner this was because the network then answers from
the session before, and later told him the opposite. Neither had been checked. This script checks.

WHAT THE TEST'S TEXT IS. circuit_lang.test_text gives 64 readers of 32,000 characters. Each reader reads many
sessions one after another, an empty line between them. Only a reader's first session starts from rest.

WHAT THIS DOES, for each seed asked (set run3, arm CFB):
  1. THE TEST'S OWN TEXT, BY SESSION. It types the first --chars characters of every reader, the right characters
     fed in as the test does, once as trained and once with the reset line held shut. A reply counts as right when
     every character of it, its line end too, was the first choice (the test's own rule). Questions about things
     not told (the right reply is "I don't know.") are counted apart:
       - in a reader's first session;
       - in a later session, about a thing that an earlier session of the same reader did tell (worked out by
         rereading everything the reader has read so far as if no session had ever ended);
       - in a later session, about a thing no earlier session told.
     Questions about things told are counted for first and for later sessions.
  2. TYPED AS A CHAT, the circuit's own replies fed back, a character a beat (circuit_chat.Chat). For each of the
     first --readers readers: the lines of its first session are typed; then an empty line (a new session); then
     every line of that session that asks for a told thing is typed again. Such a line is one whose right reply is
     "I don't know." first thing in a new session, and something else at the end of the session it came from.
     Nothing has been told in the new session, so the right reply to each is "I don't know." Each reply is sorted:
     "I don't know."; the reply that was right at the end of the session before; a reply that was right earlier in
     that session; or something else. Once as trained, once with the reset line held shut.
  3. THE SAME LINES FIRST THING, from rest, with the reset line held shut: no session came before.
  4. WHERE THE WHOLE TEST'S QUESTIONS FALL (--text-only: no network is opened). Every question of all 32,000
     characters of every reader is put in one of part 1's groups, to see how many of the test's "I don't know."
     questions are about a thing that an earlier session told.

usage, from anywhere:
  python -I -B v1_1_reset_shut_look.py --nets FOLDER [--seeds 1,2,3] [--chars 3000] [--readers 24] [--out FILE.json]
  python -I -B v1_1_reset_shut_look.py --text-only [--out FILE.json]

FOLDER holds v1_run3_CFB_s<seed>.pt (not in the repository: see hf_v1_1/README.md). With --out, a seed already in
the file is not run again.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

LB = Path(__file__).resolve().parents[2]          # .../independent_review/lane_bench
if str(LB) not in sys.path:
    sys.path.insert(0, str(LB))

import numpy as np
import torch

import circuit_chat as cc
import circuit_lang as cl
import circuit_lang3 as c3
import circuit_v1 as v1
import circuit_v1_long as vl

IDK = "I don't know."
TURN = re.compile(r"Q: (.*)\nA: (.*)\n")


def said(turns):
    return "".join(f"Q: {q}\nA: {a}\n" for q, a in turns)


def right_reply(tw, turns, q):
    """The right reply to q after these turns, by the text's own rule; None where the rule has none (a change to
    a thing never told, say)."""
    try:
        return tw.reread(said(list(turns) + [(q, "")]))[-1][1]
    except (KeyError, ValueError, IndexError, TypeError):
        return None


def typed(arm, X, n, shut):
    """The arm's first choice for every next character of X[:, :n + 1], the right characters fed in (as the test)."""
    arm.net.links.no_reset = shut
    was, cl.FAST["on"] = cl.FAST["on"], False
    try:
        st, out = arm.start(X.shape[0]), []
        with torch.no_grad():
            for i in range(0, n, 256):
                lg, st = arm.run(X[:, i:min(i + 256, n)], st)
                out.append(lg.argmax(-1))
    finally:
        cl.FAST["on"] = was
        arm.net.links.no_reset = False
    return torch.cat(out, 1).numpy()


KEYS = ("not told, first session", "not told, later session, told in an earlier session",
        "not told, later session, never told before", "not told, later session, could not be worked out",
        "told, first session", "told, later session")


def place(tw, ids, spans, n):
    """Every question whose reply ends inside the first n characters: (reader, start, end, key)."""
    rows = []
    for b, sp in enumerate(spans):
        x = ids[b, :n + 1]
        text = tw.decode(x.tolist())
        assert len(text) == n + 1, "one character a symbol"
        empty = np.concatenate([[False], (x[1:] == 0) & (x[:-1] == 0)])          # an empty line ends a session
        before = np.cumsum(empty)                                               # sessions ended at or before a place
        turns = [(m.group(1), m.group(2), m.start(2), m.end(2) + 1) for m in TURN.finditer(text)]
        at = {s: i for i, (_, _, s, _) in enumerate(turns)}
        for row in sp[(sp[:, 1] <= n) & (sp[:, 3] == 2)]:
            s, e, known = int(row[0]), int(row[1]), int(row[4]) == 1
            i = at[s]
            q, a = turns[i][0], turns[i][1]
            assert turns[i][3] == e and (a != IDK) == known, (b, s, e, q, a, known)
            later = before[s] > 0
            if known:
                key = "told, later session" if later else "told, first session"
            elif not later:
                key = "not told, first session"
            else:                                                               # as if no session had ever ended
                carried = right_reply(tw, [(t[0], t[1]) for t in turns[:i]], q)
                key = ("not told, later session, could not be worked out" if carried is None else
                       "not told, later session, never told before" if carried == IDK else
                       "not told, later session, told in an earlier session")
            rows.append((b, s, e, key))
    return rows


def by_session(arm, tw, ids, spans, n):
    X = torch.from_numpy(ids[:, :n + 1].astype(np.int64))
    rows = place(tw, ids, spans, n)
    out = {}
    for name, shut in (("as trained", False), ("reset line held shut", True)):
        ok = typed(arm, X, n, shut) == ids[:, 1:n + 1]
        c = np.concatenate([np.zeros((ok.shape[0], 1), np.int64), np.cumsum(ok, 1)], 1)
        tally = {k: [0, 0] for k in KEYS}
        for b, s, e, key in rows:
            tally[key][0] += int((c[b, e - 1] - c[b, s - 1]) == (e - s))
            tally[key][1] += 1
        out[name] = {k: dict(right=v[0], of=v[1], pct=round(100.0 * v[0] / v[1], 2) if v[1] else None)
                     for k, v in tally.items()}
    return out


SORTS = ("I don't know.", "the reply right at the end of the session before",
         "a reply that was right earlier in that session", "something else")


def as_chat(arm, tw, ids, readers):
    names = ("as trained, after a session", "reset line held shut, after a session",
             "reset line held shut, first thing from rest")
    out = {name: {k: 0 for k in SORTS} for name in names}
    shown, n_q, used = [], 0, 0
    for b in range(readers):
        text = tw.decode(ids[b].tolist()).split("\n\n")[0] + "\n"
        turns = TURN.findall(text)
        at_end, earlier = {}, {}
        for q in dict.fromkeys(q for q, _ in turns):
            if right_reply(tw, [], q) != IDK:                                   # not a line that asks for a told thing
                continue
            end = right_reply(tw, turns, q)
            if end in (None, IDK):
                continue
            at_end[q] = end
            earlier[q] = {right_reply(tw, turns[:k], q) for k in range(len(turns))} - {None, IDK, end}
        if not at_end:
            continue
        used += 1
        n_q += len(at_end)
        for name, shut, with_session in zip(names, (False, True, True), (True, True, False)):
            arm.net.links.no_reset = shut
            try:
                chat = cc.Chat(arm, None, rest=True)
                if with_session:
                    for q, _ in turns:
                        chat.say(q)
                    chat.new()
                for q in at_end:
                    reply, want = chat.say(q)
                    assert want == IDK, (q, want)
                    key = (IDK if reply == IDK else SORTS[1] if reply == at_end[q] else
                           SORTS[2] if reply in earlier[q] else SORTS[3])
                    out[name][key] += 1
                    if b < 6:
                        shown.append(dict(reader=b, how=name, asked=q, reply=reply, right_at_the_end_before=at_end[q]))
            finally:
                arm.net.links.no_reset = False
    return dict(readers=readers, readers_with_such_lines=used, lines_asked_again=n_q, sorted=out, shown=shown)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", default=None, help="the folder that holds v1_run3_CFB_s<seed>.pt")
    ap.add_argument("--text-only", action="store_true", help="part 4 alone: count the whole test's questions by group")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--chars", type=int, default=3000)
    ap.add_argument("--readers", type=int, default=24)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.text_only:
        vl.use_world(vl.world_of("run3"))
        tw = vl.dw
        ids, spans = cl.test_text(tw.PRACTICE_TURNS)
        n = int(ids.shape[1] - 1)
        tally = {k: 0 for k in KEYS}
        for _, _, _, key in place(tw, ids, spans, n):
            tally[key] += 1
        v1.unpoint()
        res = dict(set="run3", readers=int(ids.shape[0]), characters=n, questions=tally)
        print(json.dumps(res), flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
        return res
    assert a.nets, "--nets is needed"
    c3.NETS = Path(a.nets)
    res = dict(set="run3", arm="CFB", chars=a.chars, seeds={})
    if a.out and Path(a.out).exists():
        old = json.loads(Path(a.out).read_text())
        if old.get("chars") == a.chars:
            res = old
    def save():
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1) + "\n")

    for seed in (int(s) for s in a.seeds.split(",")):
        one = res["seeds"].setdefault(str(seed), {})
        if "by_session" in one and one.get("as_chat", {}).get("readers") == a.readers:
            print(f"seed {seed}: already in {a.out}", flush=True)
            continue
        t0 = time.time()
        vl.use_world(vl.world_of("run3"))
        arm = vl.load("run3", "CFB", seed)
        arm.net.eval()
        tw = vl.dw
        cc.tw = tw
        ids, spans = cl.test_text(tw.PRACTICE_TURNS)
        one["test_text"] = dict(readers=int(ids.shape[0]), characters=int(ids.shape[1] - 1))
        if "by_session" not in one:
            one["by_session"] = by_session(arm, tw, ids, spans, a.chars)
            save()
        one["as_chat"] = as_chat(arm, tw, ids, a.readers)
        one["seconds"] = round(one.get("seconds", 0) + time.time() - t0, 1)
        v1.unpoint()
        print(f"seed {seed} by session: {json.dumps(one['by_session'])}", flush=True)
        print(f"seed {seed} as a chat: {json.dumps(one['as_chat']['sorted'])} over "
              f"{one['as_chat']['lines_asked_again']} lines; {one['seconds']} s", flush=True)
        save()
    return res


if __name__ == "__main__":
    main()
