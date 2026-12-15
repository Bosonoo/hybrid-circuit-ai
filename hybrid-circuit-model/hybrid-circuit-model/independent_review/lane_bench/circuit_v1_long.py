"""v1's long practice: the text written as it is read, in stages, with its place saved (15 December 2026).
Written by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v1_run1.txt.

circuit_v1.py's runs are circuit_lang3.practice as it stands: the whole practice text is written before the first
update, the stretch is one length from start to end, and a run that is stopped is lost. A run several times as long,
at five times the size, can afford none of the three. This script is the same practice (Adam, a cosine from the
starting rate to a tenth of it over the whole run, gradients clipped at 1, the state carried from update to update,
readers put to rest now and then, the memory cells' switches trimmed every fifth update) with three changes:

  1. The text is written as it is needed. A reader still reads a run of pieces, each piece its own desk_world reader
     read from the start of a session, each lasting a whole number of updates drawn with the same chance of ending.
  2. A run is a list of stages, each with its own readers and stretch ("12000x64x256,12000x16x1024": 12,000 updates
     of 64 readers x 256 characters, then 12,000 of 16 x 1,024). One cosine runs over all of it. At a new stage
     every reader starts a new session at rest. The stages after the first take their readers and stretch from
     results/circuit_v1/<set>/next_stage.txt (one line, say "16x1024") if that file is there when the stage starts:
     this is how a result that comes in while a run is going can decide the run's later stages by a rule written
     down before the run.
  3. Every 500 updates the run saves its place (the network, Adam's moments, the readers' states, where each reader
     is in its text). Started again with the same arguments it carries on from there; on a processor the numbers
     it ends with are the same to the last bit (selftest 4).

After practice a run is tested as circuit_v1.py tests one (fresh and long sessions, from rest and carried on, the
drawings scored, the sample session), its files are written where circuit_v1.py's go, so circuit_v1.py's `say` and
circuit_v1.load open it, and one test is added: the sample session typed in one go, and typed with the network and
its charges saved to files part way and opened again from the files. The same replies, to the character?

usage (from lane_bench/):
  python -I -B -u circuit_v1_long.py check
  python -I -B -u circuit_v1_long.py run --set run1 --arm CH --seed 1 --lr 0.125 --numbers 5000000 --plan 12000x64x256,12000x16x1024
  python -I -B -u circuit_v1_long.py run ... --tag time --stop 100           (a timing or rate run: no place saved, no tests)
  python -I -B -u circuit_v1_long.py rates --set run1 --arm CH --numbers 5000000 --plan ... --lrs 0.05,0.125,0.3125
  python -I -B -u circuit_v1_long.py all --set run1 --arm CH --lr 0.125 --numbers 5000000 --plan ... [--seeds 1,2,3]
  python -I -B -u circuit_v1_long.py digest --set run1
  python -I -B -u circuit_v1_long.py peek --set run1 --arm CH --seeds 1,2,3 [--cpu]     (runs still practising, tested as they stand)
  python -I -B -u circuit_v1_long.py say --set run1 --arm CH --seed 1 [--place] "My picture is a big line going up." "Draw my picture."
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import circuit_lang as cl  # noqa: E402
import circuit_lang3 as c3  # noqa: E402
import circuit_lang6 as c6  # noqa: E402
import circuit_lang7 as c7  # noqa: E402
import circuit_v1 as v1  # noqa: E402
import desk_world as dw  # noqa: E402

MARKS = "pass_marks_v1_run1.txt"
BANKED = c6.ARMS + c7.ARMS                                   # the arms with a bank of links: circuit_lang6's two, circuit_lang7's three
ARMS = c3.ARMS + BANKED                                      # circuit_lang3's arms, and those
P_256 = 1.0 / 32                                             # a reader's chance of being put to rest after 256 characters (CL3's)
LANE, CAL_LANE = 100, 990                                    # stage k's readers are numbered from k * LANE; start_up's from CAL_LANE
SAVE_EVERY, LOOK_EVERY = 500, 500
PILOT_SEED, PILOT_STOP = c3.PILOT_SEED, c3.PILOT_STOP
HALF = 7                                                     # the sample session is closed and opened again after this many lines
LN2 = math.log(2.0)
BAR = dict(told=75.0, late=50.0, untold=90.0, long=60.0, drawn=90.0, redrawn=90.0, v0=10.0)   # V1_SPEC.md's bar


def parse_plan(text):
    """'12000x64x256,12000x16x1024' -> [(12000, 64, 256), (12000, 16, 1024)]: a stage's updates, readers, characters."""
    plan = [tuple(int(v) for v in part.split("x")) for part in text.split(",")]
    assert plan and all(len(p) == 3 and min(p) > 0 and p[0] % 100 == 0 for p in plan), \
        "a stage is UPDATESxREADERSxCHARACTERS, its updates a whole number of hundreds"
    return plan


def stage_shape(out, k, plan):
    """Stage k's readers and stretch, and who said so: the plan, or for a stage after the first next_stage.txt."""
    f = out / "next_stage.txt"
    if k > 0 and f.exists():
        B, L = (int(v) for v in f.read_text().split()[0].split("x"))
        return B, L, "next_stage.txt"
    return plan[k][1], plan[k][2], "the plan"


# ------------------------------------------------------------------------------------ the text, written as it is read
class Stream:
    """One stage's practice text. Reader b reads piece after piece; a piece is desk_world's practice reader number
    seed, stage * LANE + b, j read from its first character (the start of a session), and lasts n updates, n drawn
    with chance p of ending after each. p is P_256 for 256 characters and in proportion for other stretches, so the
    characters between two rests are the same on average whatever the stretch (circuit_lang4.py's rule)."""

    def __init__(self, seed, stage, B, L):
        self.seed, self.stage, self.B, self.L = seed, stage, B, L
        self.p = min(1.0, P_256 * L / 256)
        self.rng = np.random.default_rng([seed, stage, 7919])
        self.j, self.n, self.pos, self.buf = [0] * B, [0] * B, [0] * B, [None] * B

    def _piece(self, b, j, n):
        return dw.reader(dw.PRACTICE_FROM + self.seed * 10 ** 9 + (self.stage * LANE + b) * 10 ** 6 + j, n * self.L + 1)

    def next(self):
        """One update's text: x and y, (B, L), what each reader reads and the character that follows each; rest,
        (B,), True where the reader starts a new piece and so is put to rest first."""
        B, L = self.B, self.L
        x, y, rest = np.empty((B, L), np.int64), np.empty((B, L), np.int64), np.zeros(B, bool)
        for b in range(B):
            if self.buf[b] is None or self.pos[b] >= self.n[b] * L:
                self.n[b] = int(self.rng.geometric(self.p))
                self.buf[b], self.pos[b], rest[b] = self._piece(b, self.j[b], self.n[b]), 0, True
                self.j[b] += 1
            i = self.pos[b]
            x[b], y[b] = self.buf[b][i:i + L], self.buf[b][i + 1:i + L + 1]
            self.pos[b] = i + L
        return x, y, rest

    def state(self):
        return dict(stage=self.stage, B=self.B, L=self.L, rng=self.rng.bit_generator.state, j=list(self.j),
                    n=list(self.n), pos=list(self.pos))

    @classmethod
    def from_state(cls, seed, s):
        me = cls(seed, s["stage"], s["B"], s["L"])
        me.rng.bit_generator.state = s["rng"]
        me.j, me.n, me.pos = list(s["j"]), list(s["n"]), list(s["pos"])
        me.buf = [me._piece(b, me.j[b] - 1, me.n[b]) if me.n[b] else None for b in range(me.B)]
        return me


def cal_text(seed):
    """What start_up reads: the first CAL_T3 characters of CAL_B practice readers of their own, whatever the plan."""
    return np.stack([dw.reader(dw.PRACTICE_FROM + seed * 10 ** 9 + CAL_LANE * 10 ** 6 + b, c3.CAL_T3)
                     for b in range(cl.CAL_B)])


def tile(st, n):
    """A state of some readers handed to n readers: reader i gets the state of reader i mod how many there were."""
    if st is None:
        return None
    if isinstance(st, dict):
        return {k: v.repeat(-(-n // v.shape[0]), 1)[:n] for k, v in st.items()}
    return st.repeat(1, -(-n // st.shape[1]), 1)[:, :n]


def make_arm(name, seed, dev, target=None, cal=None):
    """circuit_lang3's arm, or circuit_lang6's or circuit_lang7's if the name is one of theirs."""
    return (c7.Arm if name in c7.ARMS else c6.Arm if name in c6.ARMS else c3.Arm)(name, seed, dev, target, cal)


def load(set_, name, seed, dev="cpu"):
    """A finished run's network as its practice left it (circuit_v1.load, for the arms with links too). It leaves
    the other scripts pointed at desk_world's text; circuit_v1.unpoint() puts them back."""
    r = json.loads((v1.OUT / set_ / f"{name}_s{seed}.json").read_text())
    v1.point(r["asked"], r["stretch"])
    arm = make_arm(name, seed, dev, target=r["asked"])
    arm.net.load_state_dict(torch.load(v1.net_path(set_, name, seed), map_location=dev))
    return arm


def place_path(set_, name, seed):
    return c3.NETS / f"v1_{set_}_{name}_s{seed}_place.pt"


# ------------------------------------------------------------------------------------ practice
def practise(set_, name, seed, dev, lr0, numbers, plan, stop=None, quiet=False, places=True, save_every=SAVE_EVERY,
             own=None):
    """The practice described at the top. Returns the arm, the log, the seconds, the last state and the stages as
    they were run. With places, carries on from a saved place if there is one and saves its own as it goes.
    lr0 is the circuit's starting rate. An arm with links that remember (circuit_lang6's) also needs `own`, the
    starting rate of the bank's own numbers; its circuit rate is circuit_lang6's, and lr0 has to be that rate."""
    banked = name in BANKED
    assert not banked or (own and lr0 == c6.circuit_rate()), "an arm with links needs --own, and --lr at the circuit's rate"
    base = own if banked else lr0                            # what the groups' scales are measured against
    total = sum(p[0] for p in plan)
    end = min(stop or total, total)
    edges = np.cumsum([p[0] for p in plan])
    out, place = v1.OUT / set_, place_path(set_, name, seed)
    out.mkdir(parents=True, exist_ok=True)
    v1.point(numbers, 256, total)
    arm = make_arm(name, seed, dev, cal=torch.from_numpy(cal_text(seed).astype(np.int64)))
    opt = torch.optim.Adam(arm.groups(base))
    ids_t, spans_t = cl.test_text(dw.PRACTICE_TURNS)
    u0, log, recent, spent, used, stream, st = 0, [], [], 0.0, [], None, None
    if places and place.exists():
        ck = torch.load(place, map_location=dev, weights_only=False)
        assert (ck["arm"], ck["seed"], ck["lr"], ck["numbers"], ck.get("own")) == (name, seed, lr0, numbers, own) \
            and [list(p) for p in plan][:1] == ck["plan"][:1] and total == sum(p[0] for p in ck["plan"]), \
            "the saved place is another run's"
        arm.net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        u0, log, recent, spent, used, st = ck["update"], ck["log"], ck["recent"], ck["seconds"], ck["used"], ck["st"]
        stream = Stream.from_state(seed, ck["stream"])
    if not quiet:
        print(f"circuit_v1_long {name} s{seed}: {arm.numbers:,} trained numbers, size {arm.size}; updates {u0 + 1:,} to "
              f"{end:,} of {total:,}, plan {','.join('x'.join(map(str, p)) for p in plan)}, lr {lr0}"
              + (f", the links' own {own}" if banked else "")
              + (f"; carrying on from the place saved at update {u0:,}" if u0 else ""), flush=True)
    t0 = time.perf_counter()
    for u in range(u0, end):
        k = int(np.searchsorted(edges, u, side="right"))
        if stream is None or stream.stage != k:
            B, L, why = stage_shape(out, k, plan)
            stream, st = Stream(seed, k, B, L), arm.start(B)
            used.append(dict(stage=k, first_update=u + 1, readers=B, stretch=L, by=why))
            if not quiet:
                print(f"{time.strftime('%H:%M:%S')} {name} s{seed} stage {k + 1} from update {u + 1}: {B} readers x {L} "
                      f"characters ({why})", flush=True)
        x, y, rest = stream.next()
        x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        st = arm.rest(st, torch.from_numpy(rest).to(dev))
        if arm.trims and u % c3.TRIM_EVERY == 0:
            c3.trim(arm.net, x, st)
        for gr in opt.param_groups:
            gr["lr"] = base * gr["scale"] * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / total)))
        lg, st = arm.run(x, st, train=True)
        loss = F.cross_entropy(lg.reshape(-1, c3.V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(arm.live, 1.0)
        opt.step()
        recent.append(float(loss.detach()) / LN2)
        if not math.isfinite(recent[-1]):
            print("the loss is not a number: stopped", flush=True)
            break
        if (u + 1) % 100 == 0:
            row = dict(update=u + 1, bits=round(float(np.mean(recent)), 4))
            recent = []
            if (u + 1) % LOOK_EVERY == 0 or u + 1 == end:
                row["told"], row["test_bits"] = cl.quick(arm, ids_t, spans_t)
            log.append(row)
            if not quiet and "told" in row:
                dt = (time.perf_counter() - t0) / (u + 1 - u0)
                print(f"{time.strftime('%H:%M:%S')} {name} s{seed} update {u + 1:6d}/{total}  practice {row['bits']:.4f} "
                      f"bits  told-questions {row['told']}%  {dt:.3f} s/update", flush=True)
        if places and ((u + 1) % save_every == 0 or u + 1 == end):
            place.parent.mkdir(parents=True, exist_ok=True)
            tmp = place.with_suffix(".tmp")
            torch.save(dict(arm=name, seed=seed, lr=lr0, own=own, numbers=numbers, plan=[list(p) for p in plan], update=u + 1,
                            net=arm.net.state_dict(), opt=opt.state_dict(), st=st, log=log, recent=recent, used=used,
                            seconds=spent + time.perf_counter() - t0, stream=stream.state()), tmp)
            os.replace(tmp, place)
    return arm, log, spent + time.perf_counter() - t0, st, used


# ------------------------------------------------------------------------------------ closed and opened again
def say_on(arm, lines, st, max_len=80):
    """circuit_lang.say from a given state: the replies, and the state after them."""
    dev, out = arm.dev, []
    was, cl.FAST["on"] = cl.FAST["on"], False
    try:
        with torch.no_grad():
            for q in lines:
                ids = torch.from_numpy(dw.encode(f"Q: {q}\nA: ").astype(np.int64)).to(dev)[None]
                lg, st = arm.run(ids, st)
                nxt, reply = int(lg[0, -1].argmax()), []
                while nxt != 0 and len(reply) < max_len:     # symbol 0 is the newline
                    reply.append(nxt)
                    lg, st = arm.run(torch.tensor([[nxt]], device=dev), st)
                    nxt = int(lg[0, -1].argmax())
                lg, st = arm.run(torch.tensor([[0]], device=dev), st)
                out.append(dw.decode(reply))
    finally:
        cl.FAST["on"] = was
    return out, st


def reopened(arm, name, seed, numbers):
    """The sample session's lines after the first HALF, typed straight on, and typed to a second network built
    from files: the first one's numbers and its charges as they stood after line HALF. How many replies are the
    same to the character."""
    first, st = say_on(arm, v1.SAMPLE[:HALF], arm.start(1))
    with tempfile.TemporaryDirectory() as tmp:
        torch.save(arm.net.state_dict(), Path(tmp) / "net.pt")
        torch.save(st, Path(tmp) / "state.pt")
        on, _ = say_on(arm, v1.SAMPLE[HALF:], st)
        twin = make_arm(name, seed, arm.dev, target=numbers)
        twin.net.load_state_dict(torch.load(Path(tmp) / "net.pt", map_location=arm.dev))
        again, _ = say_on(twin, v1.SAMPLE[HALF:], torch.load(Path(tmp) / "state.pt", map_location=arm.dev))
    return dict(lines=len(on), same=sum(a == b for a, b in zip(on, again)), straight=first + on)


# ------------------------------------------------------------------------------------ one run
def run(set_, name, seed, dev, lr0, numbers, plan, tag="", stop=None, own=None):
    out, total = v1.OUT / set_, sum(p[0] for p in plan)
    try:
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        arm, log, seconds, st, used = practise(set_, name, seed, dev, lr0, numbers, plan, stop=stop, places=not tag,
                                               own=own)
        res = dict(set=set_, arm=name, seed=seed, lr=lr0, own_lr=own, updates=len(log) * 100, numbers=arm.numbers,
                   asked=numbers, size=arm.size, readers=used[-1]["readers"], stretch=used[-1]["stretch"],
                   plan=[list(p) for p in plan], stages=used, symbols=dw.V, log=log, seconds=round(seconds, 1),
                   device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", marks=MARKS)
        if dev == "cuda":
            res["card_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        if tag:
            fname = f"{tag}{name}_s{seed}_lr{(own if own else lr0):g}"
            res["s_per_update"] = round(seconds / min(stop or total, total), 4)
            (out / f"{fname}.json").write_text(json.dumps(res, indent=1))
            print(f"[{set_} {fname}] practice bits, updates {len(log) * 100 - 99}-{len(log) * 100}: "
                  f"{log[-1]['bits'] if log else None}; {res['s_per_update']:.3f} s/update"
                  + (f"; {res['card_gb']} GB of the card at most" if dev == "cuda" else ""), flush=True)
            return
        if len(log) * 100 < total:
            print(f"[{set_} {name}_s{seed}] stopped at update {len(log) * 100:,} of {total:,}; its place is saved", flush=True)
            return
        st_all = st if used[-1]["readers"] == cl.TEST_B else tile(st, cl.TEST_B)
        res["fresh"], res["long"] = v1.bench(arm, dw.PRACTICE_TURNS), v1.bench(arm, dw.LONG_TURNS)
        res["fresh_on"], res["long_on"] = v1.bench(arm, dw.PRACTICE_TURNS, st_all), v1.bench(arm, dw.LONG_TURNS, st_all)
        res["sample"] = cl.say(arm, v1.SAMPLE)
        res["reopened"] = reopened(arm, name, seed, numbers)
        if name in BANKED:                                   # is it the links: wiped at every line end, and cut
            tests = [("fresh_wiped", arm.net, "wipe"), ("fresh_cut", arm.net, "cut_links")]
            if name in c7.ARMS:                              # is it the loop, is it the reset line
                loop, reset = c7.PARTS[name]
                tests += [("fresh_noloop", arm.net.links, "cut_loop")] * loop + [("fresh_noreset", arm.net.links, "no_reset")] * reset
            for key, where, flag in tests:
                setattr(where, flag, True)
                try:
                    res[key] = v1.bench(arm, dw.PRACTICE_TURNS)
                finally:
                    setattr(where, flag, False)
            if name in c7.ARMS:
                res["look_end"] = c7.look(arm.net, torch.from_numpy(dw.readers(seed, 16, 2049)[:, :2048].astype(np.int64)).to(dev))
            else:
                res["look_end"] = c6.look(arm.net, torch.from_numpy(dw.readers(seed, 16, 513)[:, :512].astype(np.int64)).to(dev))
        c3.NETS.mkdir(parents=True, exist_ok=True)
        torch.save(arm.net.state_dict(), v1.net_path(set_, name, seed))
        torch.save(st, c3.NETS / f"v1_{set_}_{name}_s{seed}_state.pt")
        (out / f"{name}_s{seed}.json").write_text(json.dumps(res, indent=1))
        f, d = res["fresh"], res["fresh"]["draw"]
        print(f"[{set_} {name}_s{seed}] from rest: told {f['told']}% (11 turns or more: {f['gap']['11+']}%) not-told "
              f"{f['untold']}% long {res['long']['told']}% bits {f['bits']}; drawn from what was told {d['told']}% (after a "
              f"change {d['told_after_change']}%), asked outright {d['outright']}% (held-back pictures {d['outright_new']}%); "
              f"carried on: told {res['fresh_on']['told']}%; opened again: {res['reopened']['same']} of "
              f"{res['reopened']['lines']} replies the same"
              + (f"; links wiped at line ends: told {res['fresh_wiped']['told']}%, bank cut: told {res['fresh_cut']['told']}%"
                 if "fresh_wiped" in res else "")
              + (f"; loop cut: told {res['fresh_noloop']['told']}%" if "fresh_noloop" in res else "")
              + (f"; reset held shut: not-told {res['fresh_noreset']['untold']}%" if "fresh_noreset" in res else ""), flush=True)
    finally:
        v1.unpoint()


def peek(set_, name, seed, dev):
    """A run still practising, tested as it stands: its last saved place, on the fresh sessions from rest, with
    the drawings scored and the sample session typed. It reads the place and changes nothing of the run. The rate
    is still high in mid-practice, so this reads lower than the same network will at its end."""
    ck = torch.load(place_path(set_, name, seed), map_location=dev, weights_only=False)
    v1.point(ck["numbers"], 256)
    try:
        arm = make_arm(name, seed, dev, target=ck["numbers"])
        arm.net.load_state_dict(ck["net"])
        res = dict(set=set_, arm=name, seed=seed, update=ck["update"], total=sum(p[0] for p in ck["plan"]),
                   fresh=v1.bench(arm, dw.PRACTICE_TURNS), sample=cl.say(arm, v1.SAMPLE))
        (v1.OUT / set_ / f"peek_{name}_s{seed}_u{ck['update']}.json").write_text(json.dumps(res, indent=1))
        f, d = res["fresh"], res["fresh"]["draw"]
        print(f"[{set_} {name}_s{seed} at update {ck['update']:,} of {res['total']:,}] from rest: told {f['told']}% (11 turns "
              f"or more {f['gap']['11+']}%) not-told {f['untold']}% bits {f['bits']}; drawn from what was told {d['told']}% "
              f"(after a change {d['told_after_change']}%), asked outright {d['outright']}% (held-back pictures "
              f"{d['outright_new']}%); sample session {sum(a == b for a, b in zip(res['sample'], v1.SAMPLE_WANT))} of "
              f"{len(v1.SAMPLE)} right", flush=True)
        return res
    finally:
        v1.unpoint()


# ------------------------------------------------------------------------------------ several runs side by side
def launch(jobs, set_):
    """jobs: (log name, the arguments after the script's name). All are started at once and waited for."""
    logs = v1.OUT / set_ / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    live, bad = [], 0
    print(f"{time.strftime('%H:%M:%S')} {len(jobs)} runs side by side", flush=True)
    for name, args in jobs:
        log = open(logs / f"{name}.log", "a")
        cmd = [sys.executable, "-I", "-B", "-u", str(HERE / "circuit_v1_long.py")] + args
        live.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log, name))
    while live:
        time.sleep(5)
        for item in list(live):
            p, log, name = item
            if p.poll() is not None:
                log.close()
                live.remove(item)
                bad += p.returncode != 0
                print(f"{time.strftime('%H:%M:%S')} ended rc={p.returncode} {name}; {len(live)} running", flush=True)
    print(f"{time.strftime('%H:%M:%S')} all ended; {bad} with a non-zero return code", flush=True)
    return bad


# ------------------------------------------------------------------------------------ digest
def digest(set_):
    v1.digest(set_)
    out = v1.OUT / set_
    got = {(r["arm"], r["seed"]): r for r in (json.loads(p.read_text()) for p in sorted(out.glob("*_s?.json")))
           if "fresh" in r and "stages" in r}
    L = ["", f"THE STAGES AND THE BAR (circuit_v1_long.py; {MARKS})"]
    for (a, s), r in sorted(got.items()):
        L.append(f"  {a} s{s}: " + "; ".join(f"from update {g['first_update']:,} {g['readers']} readers x {g['stretch']} "
                                           f"characters ({g['by']})" for g in r["stages"])
                 + f"; {r['seconds'] / 3600:.2f} hours" + (f", {r['card_gb']} GB of the card at most" if "card_gb" in r else ""))
    for a in sorted({a for a, _ in got}):
        rs = [r for (b, _), r in sorted(got.items()) if b == a]
        seeds = [r["seed"] for r in rs]
        rows = (("V0", "from rest and carried on agree within 10 points (questions about things told)",
                 [(r["fresh"]["told"], r["fresh_on"]["told"]) for r in rs],
                 lambda v: abs(v[0] - v[1]) <= BAR["v0"]),
                ("B1", f"questions about things told, sessions of 6-20 turns: {BAR['told']:g}% or more",
                 [r["fresh"]["told"] for r in rs], lambda v: v >= BAR["told"]),
                ("B2", f"the same, 11 turns or more after the thing was told or changed: {BAR['late']:g}% or more",
                 [r["fresh"]["gap"]["11+"] for r in rs], lambda v: v is not None and v >= BAR["late"]),
                ("B3", f"\"I don't know.\" about things not told: {BAR['untold']:g}% or more",
                 [r["fresh"]["untold"] for r in rs], lambda v: v >= BAR["untold"]),
                ("B4", f"sessions of 30-48 turns, never practised: {BAR['long']:g}% or more",
                 [r["long"]["told"] for r in rs], lambda v: v >= BAR["long"]),
                ("B5", f"draws the picture named in the request: {BAR['drawn']:g}% or more",
                 [r["fresh"]["draw"]["outright"] for r in rs], lambda v: v is not None and v >= BAR["drawn"]),
                ("B6", f"draws its picture again after a correction: {BAR['redrawn']:g}% or more",
                 [r["fresh"]["draw"]["told_after_change"] for r in rs], lambda v: v is not None and v >= BAR["redrawn"]),
                ("B8", "closed and opened again: the same replies and strokes",
                 [(r["reopened"]["same"], r["reopened"]["lines"]) for r in rs], lambda v: v[0] == v[1]))
        L.append(f"  arm {a}, seeds {seeds} (each line must hold on every seed; fresh sessions from rest unless said)")
        verdicts = {}
        for key, what, vals, good in rows:
            verdicts[key] = all(good(v) for v in vals)
            L.append(f"    {key}  {what}: {vals}: {'PASS' if verdicts[key] else 'FAIL'}")
        b7 = all(verdicts[k] for k in ("B1", "B2", "B3", "B4", "B5", "B6"))
        L.append(f"    B7  every line B1 to B6 by one and the same network on every seed: {'PASS' if b7 else 'FAIL'}")
        L.append("    beside the bar: drawn from what was told " + str([r["fresh"]["draw"]["told"] for r in rs])
                 + "; held-back pictures asked outright " + str([r["fresh"]["draw"]["outright_new"] for r in rs])
                 + "; the picture asked in words " + str([r["fresh"]["thread"]["picture"] for r in rs])
                 + "; bits a character " + str([r["fresh"]["bits"] for r in rs]))
        if all("fresh_wiped" in r for r in rs):
            L.append("    the links: questions about things told with every link wiped at every line end "
                     + str([r["fresh_wiped"]["told"] for r in rs]) + ", with the bank cut "
                     + str([r["fresh_cut"]["told"] for r in rs]) + "; drawn from what was told, wiped "
                     + str([r["fresh_wiped"]["draw"]["told"] for r in rs]) + "; the bank's own rate "
                     + str([r["own_lr"] for r in rs]))
        if all("fresh_noloop" in r for r in rs):
            L.append("    the loop: with the loop cut, questions about things told " + str([r["fresh_noloop"]["told"] for r in rs])
                     + "; drawn from what was told " + str([r["fresh_noloop"]["draw"]["told"] for r in rs]))
        if all("fresh_noreset" in r for r in rs):
            L.append("    the reset line: held shut, \"I don't know.\" " + str([r["fresh_noreset"]["untold"] for r in rs])
                     + "; its mean pull on an empty line and on other line ends "
                     + str([(r["look_end"].get("reset_at_empty_line"), r["look_end"].get("reset_at_other_line_ends")) for r in rs]))
        if len(rs) < 3:
            L.append(f"    only {len(rs)} of three seeds are in: no line above is a verdict yet")
    text = "\n".join(L) + "\n"
    with open(out / "digest.txt", "a") as fh:
        fh.write(text)
    print(text)


# ------------------------------------------------------------------------------------ selftest
def check():
    ok_all = True

    def tell(label, good, note=""):
        nonlocal ok_all
        ok_all &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {label}{(': ' + note) if note else ''}", flush=True)

    s = Stream(3, 0, 4, 64)
    seen, rests, shift = [], [], True
    for u in range(60):
        if u == 25:
            kept = json.loads(json.dumps(s.state()))
        x, y, rest = s.next()
        seen.append(x.copy())
        rests.append(rest.copy())
        shift &= bool((x[:, 1:] == y[:, :-1]).all())
    heads = all(dw.decode(seen[u][b, :3].astype(np.uint8)) == "Q: " for u in range(60) for b in range(4) if rests[u][b])
    whole = "".join(dw.decode(np.concatenate([seen[u][b] for u in range(60)]).astype(np.uint8)) for b in range(4))
    t = Stream.from_state(3, kept)
    carried = all((t.next()[0] == seen[u]).all() for u in range(25, 60))
    other = Stream(3, 1, 4, 64).next()[0]
    n_rest = int(np.sum(rests))
    tell("1. the text written as it is read: y is x one character on, a reader put to rest starts a session, no "
         "held-back picture is in it, a saved place carries on with the same text, another stage reads other text",
         shift and heads and bool(rests[0].all()) and not any(dw.words(p) in whole for p in dw.HELD) and carried
         and not (other == seen[0]).all() and int(max(v.max() for v in seen)) < dw.V - 1,
         f"{n_rest} starts in 60 updates of 4 readers x 64 characters (chance {s.p:.4f} an update)")
    big = Stream(5, 2, 16, 1024)
    tell("2. a stretch four times as long ends a piece four times as often, and a plan is read as written",
         abs(big.p - 4 * Stream(5, 0, 64, 256).p) < 1e-12 and parse_plan("200x64x256,100x16x1024") == [(200, 64, 256), (100, 16, 1024)]
         and tile(dict(a=torch.arange(8.0).view(4, 2)), 6)["a"].shape == (6, 2) and tile(torch.zeros(1, 4, 3), 6).shape == (1, 6, 3))
    keep = (v1.OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS)
    good3 = good4 = good5 = good6 = good7 = False
    note3 = note4 = note6 = note7 = ""
    with tempfile.TemporaryDirectory() as tmp:
        v1.OUT, c3.NETS = Path(tmp) / "res", Path(tmp) / "nets"
        cl.TEST_B, cl.TEST_CHARS = 8, 3000
        try:
            plan = parse_plan("100x8x64,100x2x256")
            (v1.OUT / "toyB").mkdir(parents=True)
            (v1.OUT / "toyB" / "next_stage.txt").write_text("8x64\n")
            torch.manual_seed(0)
            run("toyA", "CH", 1, "cpu", 0.125, 60_000, plan)
            ra = json.loads((v1.OUT / "toyA" / "CH_s1.json").read_text())
            run("toyB", "CH", 1, "cpu", 0.125, 60_000, plan)
            rb = json.loads((v1.OUT / "toyB" / "CH_s1.json").read_text())
            digest("toyA")
            pk = peek("toyA", "CH", 1, "cpu")
            arm = v1.load("toyA", "CH", 1)
            said = cl.say(arm, v1.SAMPLE[:3])
            v1.unpoint()
            dg = (v1.OUT / "toyA" / "digest.txt").read_text()
            good3 = [(g["readers"], g["stretch"], g["by"]) for g in ra["stages"]] == [(8, 64, "the plan"), (2, 256, "the plan")] \
                and [(g["readers"], g["stretch"], g["by"]) for g in rb["stages"]] == [(8, 64, "the plan"), (8, 64, "next_stage.txt")] \
                and ra["updates"] == 200 and ra["stretch"] == 256 and len(ra["sample"]) == len(v1.SAMPLE) \
                and ra["fresh"]["draw"]["n_outright"] > 0 and said == ra["sample"][:3] and "B8" in dg and "THE STAGES" in dg \
                and ra["log"][99 // 100]["update"] == 100 and ra["log"] != rb["log"] and ra["log"][0] == rb["log"][0] \
                and pk["update"] == 200 and pk["fresh"]["told"] == ra["fresh"]["told"] and pk["sample"] == ra["sample"]
            note3 = f"practice bits at updates 100 and 200: {ra['log'][0]['bits']}, {ra['log'][1]['bits']}"
            good5 = ra["reopened"]["same"] == ra["reopened"]["lines"] == len(v1.SAMPLE) - HALF \
                and ra["reopened"]["straight"] == ra["sample"]
            # a run stopped and carried on from its saved place ends with the same numbers as one never stopped
            a1 = practise("toyC", "CH", 2, "cpu", 0.125, 60_000, plan, quiet=True, save_every=50)[0]
            v1.unpoint()
            practise("toyD", "CH", 2, "cpu", 0.125, 60_000, plan, quiet=True, stop=150, save_every=50)
            v1.unpoint()
            ck = torch.load(place_path("toyD", "CH", 2), weights_only=False)
            a2, log2, _, _, used2 = practise("toyD", "CH", 2, "cpu", 0.125, 60_000, plan, quiet=True, save_every=50)
            v1.unpoint()
            sa, sb = a1.net.state_dict(), a2.net.state_dict()
            good4 = ck["update"] == 150 and all(torch.equal(sa[k], sb[k]) for k in sa) and len(log2) == 2 \
                and [g["first_update"] for g in used2] == [1, 101]
            note4 = f"{len(sa)} tensors compared"
            threads = torch.get_num_threads()                # with more than one thread two identical runs of an arm
            torch.set_num_threads(1)                         # with links already differ in their last digits
            run("toyF", "CFH", 1, "cpu", 0.125, 120_000, plan, own=0.005)
            rf = json.loads((v1.OUT / "toyF" / "CFH_s1.json").read_text())
            digest("toyF")
            armf = load("toyF", "CFH", 1)
            saidf = cl.say(armf, v1.SAMPLE[:3])
            v1.unpoint()
            f1 = practise("toyG", "CFH", 2, "cpu", 0.125, 120_000, plan, quiet=True, save_every=50, own=0.005)[0]
            v1.unpoint()
            practise("toyH", "CFH", 2, "cpu", 0.125, 120_000, plan, quiet=True, stop=150, save_every=50, own=0.005)
            v1.unpoint()
            ckf = torch.load(place_path("toyH", "CFH", 2), weights_only=False)
            f2 = practise("toyH", "CFH", 2, "cpu", 0.125, 120_000, plan, quiet=True, save_every=50, own=0.005)[0]
            v1.unpoint()
            fa, fb = f1.net.state_dict(), f2.net.state_dict()
            good6 = "fresh_wiped" in rf and "fresh_cut" in rf and rf["own_lr"] == 0.005 and saidf == rf["sample"][:3] \
                and rf["reopened"]["same"] == rf["reopened"]["lines"] and "links" in ckf["st"] and ckf["own"] == 0.005 \
                and all(torch.equal(fa[k], fb[k]) for k in fa) and "the links:" in (v1.OUT / "toyF" / "digest.txt").read_text()
            note6 = f"{rf['numbers']:,} numbers; {len(fa)} tensors compared, on one processor thread"
            run("toyK", "CFB", 1, "cpu", 0.125, 120_000, plan, own=0.005)
            rk = json.loads((v1.OUT / "toyK" / "CFB_s1.json").read_text())
            v1.unpoint()
            digest("toyK")
            armk = load("toyK", "CFB", 1)
            saidk = cl.say(armk, v1.SAMPLE[:3])
            v1.unpoint()
            k1 = practise("toyL", "CFB", 2, "cpu", 0.125, 120_000, plan, quiet=True, save_every=50, own=0.005)[0]
            v1.unpoint()
            practise("toyM", "CFB", 2, "cpu", 0.125, 120_000, plan, quiet=True, stop=150, save_every=50, own=0.005)
            v1.unpoint()
            ckk = torch.load(place_path("toyM", "CFB", 2), weights_only=False)
            k2 = practise("toyM", "CFB", 2, "cpu", 0.125, 120_000, plan, quiet=True, save_every=50, own=0.005)[0]
            v1.unpoint()
            ka, kb = k1.net.state_dict(), k2.net.state_dict()
            dgk = (v1.OUT / "toyK" / "digest.txt").read_text()
            good7 = "fresh_noloop" in rk and "fresh_noreset" in rk and "reset_at_empty_line" in rk["look_end"] \
                and saidk == rk["sample"][:3] and rk["reopened"]["same"] == rk["reopened"]["lines"] and "lread" in ckk["st"] \
                and all(torch.equal(ka[k], kb[k]) for k in ka) and "the loop:" in dgk and "the reset line:" in dgk
            note7 = f"{rk['numbers']:,} numbers; {len(ka)} tensors compared, on one processor thread"
            torch.set_num_threads(threads)
        finally:
            v1.OUT, c3.NETS, cl.TEST_B, cl.TEST_CHARS = keep
            v1.unpoint()
    tell("3. toy runs go end to end in two stages: the plan's stages, or next_stage.txt's for the second; the tests, the "
         "files, the digest with the bar, circuit_v1.load opens the result, and a peek at the saved place reads what the "
         "run's own test reads", good3, note3)
    tell("4. a run stopped at update 150 and started again ends with the same numbers, to the bit, as one never stopped",
         good4, note4)
    tell("5. closed and opened again from files, a toy network gives the same replies as when typed straight on", good5)
    tell("6. an arm with links that remember (CFH) goes the same way: end to end with the wiped and cut tests, opened "
         "again the same, and (on one processor thread) a run stopped and started again ends with the same numbers to the "
         "bit, links and all",
         good6, note6)
    tell("7. an arm with links that loop (CFB) goes the same way: end to end with the loop cut and the reset held shut, "
         "opened again the same, the bank's last outputs in its saved place, and a run stopped and started again ends "
         "with the same numbers to the bit", good7, note7)
    print("selftest " + ("passed" if ok_all else "FAILED"), flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "run", "rates", "all", "digest", "say", "peek"])
    ap.add_argument("lines", nargs="*")
    ap.add_argument("--set", default="run1")
    ap.add_argument("--arm", choices=ARMS, default="CH")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--lr", type=float, default=None, help="the circuit's starting rate")
    ap.add_argument("--own", type=float, default=None, help="arms CF and CFH: the starting rate of the bank's own numbers")
    ap.add_argument("--lrs", default="0.05,0.125,0.3125", help="rates: the rates to try (the bank's own, for CF and CFH)")
    ap.add_argument("--numbers", type=int, default=5_000_000)
    ap.add_argument("--plan", default="6000x64x256")
    ap.add_argument("--tag", default="")
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--place", action="store_true", help="say: type to the run's saved place, not its finished network")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    plan = parse_plan(a.plan)
    common = ["--set", a.set, "--arm", a.arm, "--numbers", str(a.numbers), "--plan", a.plan] + (["--cpu"] if a.cpu else [])
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "run":
        print(f"{time.strftime('%H:%M:%S')} v1 set {a.set}: arm {a.arm}, seed {a.seed}, {a.numbers:,} numbers asked, plan "
              f"{a.plan}, lr {a.lr}", flush=True)
        run(a.set, a.arm, a.seed, dev, a.lr, a.numbers, plan, a.tag, a.stop, a.own)
    elif a.cmd == "rates":
        banked = a.arm in BANKED                             # for an arm with links the rates tried are the bank's own
        launch([(f"rate{a.arm}_s{PILOT_SEED}_lr{float(lr):g}",
                 ["run", "--seed", str(PILOT_SEED), "--tag", "rate", "--stop", str(a.stop or PILOT_STOP)]
                 + (["--lr", str(a.lr), "--own", lr] if banked else ["--lr", lr]) + common)
                for lr in a.lrs.split(",")], a.set)
        v1.digest(a.set)
    elif a.cmd == "all":
        bad = launch([(f"{a.arm}_s{s}", ["run", "--seed", s, "--lr", str(a.lr)] + (["--own", str(a.own)] if a.own else [])
                       + common) for s in a.seeds.split(",")], a.set)
        digest(a.set)
        sys.exit(1 if bad else 0)
    elif a.cmd == "digest":
        digest(a.set)
    elif a.cmd == "peek":
        for s_ in a.seeds.split(","):
            if place_path(a.set, a.arm, int(s_)).exists():
                peek(a.set, a.arm, int(s_), dev)
    else:
        if a.place:
            ck = torch.load(place_path(a.set, a.arm, a.seed), map_location="cpu", weights_only=False)
            v1.point(ck["numbers"], 256)
            arm = make_arm(a.arm, a.seed, "cpu", target=ck["numbers"])
            arm.net.load_state_dict(ck["net"])
            print(f"(the place saved at update {ck['update']:,} of {sum(p[0] for p in ck['plan']):,})")
        else:
            arm = load(a.set, a.arm, a.seed)
        for q, said in zip(a.lines, cl.say(arm, a.lines)):
            print(f"you:     {q}\ncircuit: {said}")
            if said and set(said) <= set(dw.STEPS):
                print("\n".join("           " + row for row in dw.sketch(said)))


if __name__ == "__main__":
    main()
