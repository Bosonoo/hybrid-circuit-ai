"""Build step 1 check: spoken requests -> the right board tool call (pass mark: 10 of 10 on the test set).

    .venv\\Scripts\\python.exe test_board_tools.py --set dev       # tuning set: change prompts/descriptions here only
    .venv\\Scripts\\python.exe test_board_tools.py --set test      # held-out set: run once settings are frozen
    .venv\\Scripts\\python.exe test_board_tools.py --real-draw     # also: a spoken request draws on the real board

Each request is spoken by LFM3's own TTS (voices rotate) and fed back as 16 kHz audio, the way the app hears a
microphone. Scored on the FIRST tool call: right tool and right arguments (defaults count: size medium, steps 1).
Reported beside the same requests typed as text (the ceiling) and three non-board questions that must call nothing.
The tool calls are only scored, not run, except in the end-to-end checks at the end (simulated board, and the
real board with --real-draw). Results: logs\\board_tools_<set>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from board_agent import SYSTEM, BoardClient, first_calls, run_turn
from lfm3_core import OUT_RATE, Lfm3, to_16k

LOGS = Path(__file__).resolve().parent / "logs"
VOICES = ["British English using a female voice", "American English using a male voice",
          "British English using a male voice", "American English using a female voice"]
DEFAULTS = {"draw_shape": {"size": "medium"}, "move_line": {"steps": 1}, "read_lines": {}, "lines_off": {}}

D = lambda shape, size=None: ("draw_shape", {"shape": shape, **({"size": size} if size else {})})  # noqa: E731
M = lambda line, way, steps=None: ("move_line", {"line": line, "direction": way, **({"steps": steps} if steps else {})})  # noqa: E731

SETS = {
    "dev": [
        ("Draw a circle.", D("circle")),
        ("Could you draw a square for me?", D("square")),
        ("Draw a large circle please.", D("circle", "large")),
        ("Make line one brighter.", M(1, "up")),
        ("Make the second line pulse slower.", M(2, "down")),
        ("Turn line two up by two steps.", M(2, "up", 2)),
        ("What are the two lines doing right now?", ("read_lines", {})),
        ("Switch the lines off.", ("lines_off", {})),
        ("Dim line one.", M(1, "down")),
        ("Draw a small square on the board.", D("square", "small")),
    ],
    "test": [
        ("Please draw me a circle on the board.", D("circle")),
        ("Can you sketch a square?", D("square")),
        ("I'd like a big square, please.", D("square", "large")),
        ("Make the first line a bit brighter.", M(1, "up")),
        ("Speed up line two.", M(2, "up")),
        ("Slow the second line down by two steps.", M(2, "down", 2)),
        ("Make line one dimmer.", M(1, "down")),
        ("How fast is line two pulsing at the moment?", ("read_lines", {})),
        ("Turn both lines off now.", ("lines_off", {})),
        ("Draw a little circle.", D("circle", "small")),
    ],
}
NEGATIVES = ["What is the capital of France?", "Tell me a fun fact about octopuses.", "What's seven times eight?"]

# Several requests in one chat, history kept the way the app keeps it (added 27 Nov: on 26 Nov the app's
# follow-up requests called no tool and LFM3 said it had acted anyway). None = must call no tool.
CHATS = {
    "dev": [[
        ("Draw a circle.", D("circle")),
        ("Now draw a square.", D("square")),
        ("Make line one brighter.", M(1, "up")),
        ("Do that again.", M(1, "up")),
        ("What are the lines doing now?", ("read_lines", {})),
        ("Thanks! What's the capital of Italy?", None),
        ("Draw a big circle.", D("circle", "large")),
        ("Switch the lines off.", ("lines_off", {})),
    ]],
    "test": [[
        ("Could you draw me a square?", D("square")),
        ("Great, now a circle please.", D("circle")),
        ("And another circle, a small one this time.", D("circle", "small")),
        ("Speed up line two.", M(2, "up")),
        ("How bright is line one right now?", ("read_lines", {})),
        ("Turn everything off.", ("lines_off", {})),
    ], [
        ("Make line two slower.", M(2, "down")),
        ("What's seven plus five?", None),
        ("A large square next, please.", D("square", "large")),
        ("Dim the first line by two steps.", M(1, "down", 2)),
        ("Could you do one more circle?", D("circle")),
        ("Check the lines for me.", ("read_lines", {})),
    ]],
}
CLAIM_WORDS = ("drawn", "drew", "moved", "brighter", "dimmer", "faster", "slower", "switched off", "turned off",
               "is now", "are now", "has been")


class StandInBoard:
    """Answers the tools instantly with results shaped like the real server's (from the 26 Nov runs)."""

    def __init__(self, tools):
        self.tools = tools
        self.net = [0, 0]

    def _levels(self):
        return dict(line1_duty_pct=round(44.3 + 2.4 * self.net[0], 2), line2_rate_hz=round(11.27 * 1.12 ** self.net[1], 2))

    def call(self, name, args):
        if name == "draw_shape":
            if args.get("shape") not in ("circle", "square") or args.get("size", "medium") not in ("small", "medium", "large"):
                return {"error": f"invalid arguments {args}"}
            self.net = [0, 0]
            base = dict(shape=args["shape"], size=args.get("size", "medium"), passed=True, seconds=21.1, commands=19)
            return {**base, **(dict(closure_gap_pct=1.68, radius_spread_pct=3.62) if args["shape"] == "circle"
                               else dict(corner_angles=[89.0, 86.9, 92.0, 92.0], side_ratio=1.074))}
        if name == "move_line":
            line, way = args.get("line"), args.get("direction")
            if str(line) not in ("1", "2") or way not in ("up", "down"):
                return {"error": f"invalid arguments {args}"}
            i, sign, steps = int(line) - 1, (1 if way == "up" else -1), int(args.get("steps", 1))
            before = self._levels()
            n = max(0, min(steps, 2 - sign * self.net[i]))
            self.net[i] += sign * n
            out = dict(line=int(line), direction=way, steps_asked=steps, steps_done=n, steps_from_rest=self.net[i],
                       before=before, after=self._levels())
            if n < steps:
                out["note"] = f"line {line} can go at most 2 steps {way} from rest"
            return out
        if name == "read_lines":
            return {**self._levels(), "rest": dict(line1_duty_pct=44.3, line2_rate_hz=11.27),
                    "commands_from_rest": dict(line1=self.net[0], line2=self.net[1])}
        if name == "lines_off":
            self.net = [0, 0]
            return {"lines": "off (0 V)", "was_running": True}
        return {"error": f"no tool called {name}"}


OLD_SYSTEM = ("You are a helpful assistant running locally on this PC, connected to a small circuit board with two "
              "lines. Use the board tools when the user asks you to draw something, to change a line, to check the "
              "lines, or to switch them off. Otherwise just answer. Keep answers brief.")


def run_chats(lm, tools, chats, spoken: bool, old: bool = False):
    """old=True: the 26 Nov app (that prompt, and only the final answer kept in history): the floor."""
    import board_agent
    board_agent.SYSTEM = OLD_SYSTEM if old else SYSTEM
    rows, ok, n, claims = [], 0, 0, 0
    for ci, chat in enumerate(chats):
        board, history = StandInBoard(tools), []
        for ti, (said, expected) in enumerate(chat):
            if spoken:
                voice = VOICES[(ci + ti) % len(VOICES)]
                content = [Lfm3.audio_part(to_16k(lm.tts(said, voice=voice).audio, OUT_RATE))]
            else:
                voice, content = None, said
            history.append({"role": "user", "content": content})
            turn = run_turn(lm, history, board)
            if old:
                history.append({"role": "assistant", "content": turn.text})
            else:
                history.extend(turn.messages)
            got = (turn.calls[0][0], turn.calls[0][1]) if turn.calls else None
            good = matches(got, expected)
            false_claim = expected is not None and got is None and any(w in turn.text.lower() for w in CLAIM_WORDS)
            ok, n, claims = ok + good, n + 1, claims + false_claim
            rows.append(dict(chat=ci + 1, turn=ti + 1, request=said, voice=voice,
                             expected=expected and {"name": expected[0], "args": expected[1]},
                             got=got and {"name": got[0], "args": got[1]}, calls=len(turn.calls), right=good,
                             false_claim=false_claim, answer=turn.text[:200], seconds=round(turn.seconds, 2)))
            mark = "ok  " if good else ("CLAIM" if false_claim else "MISS")
            print(f"  {mark} chat {ci + 1} turn {ti + 1} {'spoken' if spoken else 'typed '} {said!r:46} -> {got}"
                  f"  | {turn.text[:60]!r}", flush=True)
    return ok, n, claims, rows


def first_call(calls):
    if not calls:
        return None
    c = calls[0]["function"]
    return c["name"], c["arguments"]


def matches(got, expected) -> bool:
    if expected is None:
        return got is None
    if got is None:
        return False
    name, args = got
    exp_name, exp_args = expected
    if name != exp_name:
        return False
    norm = lambda v: str(v).strip().lower()  # noqa: E731
    for k, v in exp_args.items():
        if norm(args.get(k, DEFAULTS[name].get(k))) != norm(v):
            return False
    for k, d in DEFAULTS[name].items():          # an unasked-for size or step count is wrong too
        if k not in exp_args and k in args and norm(args[k]) != norm(d):
            return False
    return True


def run_set(lm, client, items, spoken: bool):
    rows, ok = [], 0
    for i, (said, expected) in enumerate(items):
        if spoken:
            voice = VOICES[i % len(VOICES)]
            speech = lm.tts(said, voice=voice)
            content = [Lfm3.audio_part(to_16k(speech.audio, OUT_RATE))]
        else:
            voice, content = None, said
        t = time.perf_counter()
        raw, calls = first_calls(lm, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
                                 client)
        got = first_call(calls)
        good = matches(got, expected)
        ok += good
        rows.append(dict(request=said, voice=voice, expected=expected and {"name": expected[0], "args": expected[1]},
                         got=got and {"name": got[0], "args": got[1]}, extra_calls=max(0, len(calls) - 1),
                         right=good, seconds=round(time.perf_counter() - t, 2), raw=raw[:300]))
        mark = "ok  " if good else "MISS"
        print(f"  {mark} {'spoken' if spoken else 'typed '} {said!r:52} -> {got}", flush=True)
    return ok, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS) + ["none"], default="dev",
                    help="'none' skips the request sets (use with --real-draw)")
    ap.add_argument("--real-draw", action="store_true", help="end with a spoken request that draws on the real board")
    ap.add_argument("--chats", choices=list(CHATS), help="several requests per chat instead of the single-turn sets")
    ap.add_argument("--old", action="store_true", help="with --chats: the 26 Nov history and prompt (the floor)")
    args = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    lm = Lfm3().load()
    out = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), set=args.set, system=SYSTEM)
    if args.chats:
        client = BoardClient(sim=True, open_page=False)
        tools = client.tools
        client.close()
        chats = CHATS[args.chats]
        tag = f"{args.chats}{'_old' if args.old else ''}"
        print(f"[{tag} chats] spoken:")
        ok_s, n, claims_s, rows_s = run_chats(lm, tools, chats, spoken=True, old=args.old)
        print(f"[{tag} chats] typed (ceiling):")
        ok_t, _, claims_t, rows_t = run_chats(lm, tools, chats, spoken=False, old=args.old)
        out["system"] = OLD_SYSTEM if args.old else SYSTEM
        out.update(chats=tag, spoken=dict(right=ok_s, of=n, false_claims=claims_s, rows=rows_s),
                   typed=dict(right=ok_t, of=n, false_claims=claims_t, rows=rows_t),
                   pass_mark=f"{n} of {n} spoken turns right, no false claims", passed=ok_s == n and claims_s == 0)
        path = LOGS / f"board_chats_{tag}.json"
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n{tag} chats: spoken {ok_s}/{n} (false claims {claims_s}), typed {ok_t}/{n} "
              f"(false claims {claims_t})  -> {path}")
        return 0 if out["passed"] else 1
    if args.set != "none":
        run_sets(lm, args, out)
    if args.real_draw:
        real_draw(lm, out)
    name = args.set if args.set != "none" else "real_draw"
    path = LOGS / f"board_tools_{name}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"-> {path}")
    return 0 if out.get("passed", True) and out.get("real_draw", {}).get("passed", True) else 1


def run_sets(lm, args, out):
    client = BoardClient(sim=True, open_page=False)
    out["tools"] = [t["function"]["name"] for t in client.tools]
    items = SETS[args.set]

    print(f"[{args.set} set] spoken requests:")
    ok_s, rows_s = run_set(lm, client, items, spoken=True)
    print(f"[{args.set} set] typed requests (ceiling):")
    ok_t, rows_t = run_set(lm, client, items, spoken=False)
    print("non-board questions (must call no tool):")
    ok_n, rows_n = run_set(lm, client, [(q, None) for q in NEGATIVES], spoken=True)
    out.update(spoken=dict(right=ok_s, of=len(items), rows=rows_s), typed=dict(right=ok_t, of=len(items), rows=rows_t),
               negatives=dict(right=ok_n, of=len(NEGATIVES), rows=rows_n))
    out["pass_mark"] = f"{len(items)} of {len(items)} spoken requests give the right tool call"
    out["passed"] = ok_s == len(items)

    # end to end on the simulated board: speech -> tool -> board -> spoken-style answer
    said = "Make line one brighter, please."
    speech = lm.tts(said, voice=VOICES[0])
    turn = run_turn(lm, [{"role": "user", "content": [Lfm3.audio_part(to_16k(speech.audio, OUT_RATE))]}], client)
    out["end_to_end_sim"] = dict(request=said, calls=turn.calls, answer=turn.text, seconds=round(turn.seconds, 1))
    print(f"end to end (simulated board): {said!r} -> {[(n, a) for n, a, _ in turn.calls]} -> {turn.text!r}")
    client.close()
    print(f"\n{args.set}: spoken {ok_s}/{len(items)}, typed {ok_t}/{len(items)}, "
          f"non-board questions with no call {ok_n}/{len(NEGATIVES)}")


def real_draw(lm, out):
    """Speak, and the real board draws: the request goes through LFM3 and the board server to COM5."""
    real = BoardClient(sim=False, open_page=True)
    said = "Please draw a circle on the board."
    speech = lm.tts(said, voice=VOICES[1])
    turn = run_turn(lm, [{"role": "user", "content": [Lfm3.audio_part(to_16k(speech.audio, OUT_RATE))]}], real)
    res = next((r for n, a, r in turn.calls if n == "draw_shape"), None)
    gap = res.get("closure_gap_pct") if isinstance(res, dict) else None
    out["real_draw"] = dict(request=said, calls=turn.calls, answer=turn.text, seconds=round(turn.seconds, 1),
                            closure_gap_pct=gap, passed=gap is not None and gap <= 3.0)
    print(f"real board: {said!r} -> {[(n, a) for n, a, _ in turn.calls]}\n  result: {json.dumps(res)}\n"
          f"  answer: {turn.text!r}\n  closure gap {gap}% (pass mark <= 3%)")
    real.call("lines_off", {})
    real.close()


if __name__ == "__main__":
    sys.exit(main())
