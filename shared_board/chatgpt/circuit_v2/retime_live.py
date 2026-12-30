"""RETIME B. Guarded CPU-only direct language pilot. Never writes a receipt or model."""
from pathlib import Path
from contextlib import nullcontext
from hashlib import sha256
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retime_probe as probe
from retime_counts import local_file, rows
from retime_cases import pin, WORD, deck, free

ENGINE = "2.14.1+cpu"
MINIMUM = 17 * 2**30
LIMIT = 1800
PEAK = 1536 * 2**20
ARCHIVE = "v2pilothouse29"
REFERENCE = {1: 19, 2: 8}
FIELDS = ("query", "order", "site", "rank", "prob", "depth", "logical",
          "actual", "quality", "internal", "margin", "quiet", "route", "signals", "bank")


def memory():
    if os.name == "nt":
        from ctypes import windll, c_size_t, sizeof, byref
        info = (c_size_t*10)()
        info[0] = sizeof(info)
        if not windll.psapi.GetProcessMemoryInfo(c_size_t(-1), byref(info), sizeof(info)):
            raise RuntimeError("Could not establish process peak")
        return int(info[1])
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def enforce(free_bytes, seconds, peak):
    if free_bytes <= MINIMUM:
        raise RuntimeError("Below the study storage reserve. No further model work.")
    if seconds >= LIMIT or peak >= PEAK:
        raise RuntimeError("RETIME process limit reached")


def protect(event, args):
    # No writes, subprocesses or network in this study. Also start with -I -B.
    if event == "open":
        name, mode, flags = args
        if isinstance(name, (str, bytes)):
            path = os.fsdecode(name)
            drive = os.path.splitdrive(path)[0]
            if os.name == "nt" and drive and drive.upper() != "C:":
                raise PermissionError("Nonlocal data")
        if flags & (os.O_CREAT | os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_APPEND):
            raise PermissionError("Read-only trial")
    if event in ("os.remove", "os.mkdir", "os.rmdir", "os.rename", "subprocess.Popen",
                 "os.system", "socket.connect", "socket.getaddrinfo"):
        raise PermissionError("Read-only offline trial")


def load(home, seed, tokenizer_site, watch):
    watch()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.addaudithook(protect)
    from importlib.metadata import version
    if version("torch") != ENGINE:
        raise RuntimeError("Use the CPU archive interpreter")
    if tokenizer_site is not None:
        local_file(tokenizer_site, "tokenizers", "__init__.py")
        sys.path.append(str(tokenizer_site))
    from tokenizers import Tokenizer
    import torch
    import pilothouse_pack as pack
    import pilothouse_run as runner
    from bookcloth_cell import empty
    # Eager CPU only. In this release use_deterministic_algorithms also
    # initializes a compiler cache, which tries to write a temporary file.
    # Use the equivalent deterministic error mode for eager kernels.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_deterministic_debug_mode("error")
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert str(torch.__version__) == ENGINE and torch.version.cuda is None
    assert pack.c.speech.FEATURE == probe.FEATURE + 1
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    model, = (r for r in rows("models", "pilothouse") if r["seed"] == seed)
    folder = ARCHIVE, str(seed)
    path = local_file(home, *folder, "desk.pt")
    seal = json.loads(local_file(home, *folder, "sealed.json").read_bytes())
    cfg = seal["cfg"]
    assert model["n"] == cfg["n"] == pack.TOTAL == 52775357
    assert cfg["seed"] == seed and cfg["engine"] == ENGINE
    assert cfg["deck"] == model["deck"] == pack.cases.seal(seed)
    assert model["code"] == pin(runner.code()) and cfg["code"] == pack.code()
    assert path.stat().st_size == model["size"] == seal["size"] < 256 * 2**20
    with path.open("rb") as source:
        digest = sha256()
        for block in iter(lambda: source.read(2**20), b""):
            digest.update(block)
    assert digest.hexdigest() == model["pack"] == seal["sha"]
    watch()
    doc = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert set(doc) == {"cfg", "earlier", "extra"} and doc["cfg"] == cfg
    assert pack.fingerprint(doc["extra"]) == model["program"] == cfg["added"]
    actor = pack.unpack(doc["earlier"])
    assert pack.fingerprint(actor.author.net.state_dict()) == model["start"] == cfg["writer"]
    actor = pack.c.connect(actor, doc["extra"], "joint")
    assert pack.fingerprint(actor.author.net.floor.state_dict()) == model["memory"] == cfg["adjusted"]
    assert pack.fingerprint(actor.author.net.switchplate.state_dict()) == model["switch"] == cfg["switch"]
    assert pack.fingerprint(actor.author.command.state_dict()) == model["command"] == cfg["observer"]
    assert actor.author.variant == "joint"
    assert not any(v.requires_grad or v.device.type != "cpu" for v in actor.author.net.parameters())
    watch()
    return actor, runner, pack, empty


class Study:
    def __init__(self, home, seed, tokenizer_site, reverse):
        self.home, self.seed, self.reverse = home, seed, reverse
        self.begin = time.perf_counter()
        self.actor, self.runner, self.pack, self.empty = load(home, seed, tokenizer_site, self.watch)
        self.author = self.actor.author
        self.mark = self.pack.identity(self.actor)
        self.fp = self.pack.fingerprint

    def watch(self):
        enforce(shutil.disk_usage(self.home).free, time.perf_counter() - self.begin, memory())

    def order(self, items):
        seq = tuple(items)
        return seq[::-1] if self.reverse else seq

    def contact(self, text, previous):
        # Exactly the stored relation and subject path without a writer rollout.
        # The placeholder body is empty and never used as a writer state.
        torch = self.pack.torch
        net = self.author.net
        seen = self.author.surface.lines([text])
        if previous is None:
            bank = net.floor.initial(1)
            subject = self.empty(bank)
        else:
            _, bank, subject = previous
        result = self.author.signals(net, net.threader, bank, seen, subject)
        after, (sig, _), _, kept = result[:4]
        order, rank, site, tape, quality, hops, cost, raw, a, b = self.author.sample
        scores = net.floor.spell(raw[:, 64:].reshape(6, 32))
        values, indices = scores.topk(2, 1)
        top = (sig @ net.relay.book.t()).topk(2, dim=-1)
        lexical = torch.where(top.values[:, :, 0] > top.values[:, :, 1], top.indices[:, :, 0], -1)
        z = dict(query=pin(text), order=order.argmax(1).item(), prob=order.exp()[0].tolist(),
                 site=site.argmax().item(), rank=rank.argmax().item(), depth=hops.item(),
                 logical=cost.item(), actual=tape.size(1), quality=quality[0].tolist(),
                 internal=indices[:, 0].tolist(), margin=(values[:, 0]-values[:, 1]).tolist(),
                 quiet=a.item(), route=b.item(), signals=lexical[0].tolist(), bank=self.fp(after))
        return z, (torch.empty(0), after, kept), scores

    def receipt(self, n):
        root = (ARCHIVE, str(self.seed))
        items = []
        for phase in ("exam", "repeat"):
            p = local_file(self.home, *root, f"joint_route_{n}_{phase}.json")
            assert p.stat().st_size < 2**20
            doc = json.loads(p.read_bytes())
            proof = doc["proof"]
            assert doc["digest"] == pin(proof)
            assert (proof["arm"], proof["kind"], proof["n"]) == ("joint", "route", n)
            items.append(proof)
        assert items[0] == items[1]
        return items[0]["data"]

    def run(self, text, state, speech, arm):
        self.watch()
        start = self.fp(state) if state is not None else None
        context = nullcontext() if arm == "cold" else probe.route(self.author, arm)
        with context as observer:
            if speech:
                z, nxt, scores = self.runner.runline(self.author, text, state)
            else:
                z, nxt, scores = self.contact(text, state)
        if start is not None:
            assert self.fp(state) == start
        assert z["query"] == pin(text) and z["bank"] == self.fp(nxt[1])
        assert all(x.isfinite().all() for x in nxt) and nxt[1].shape == (1, 64, 320)
        return z, nxt, scores, (observer.measures if observer else None)

    def reproduce(self, n, speech, arm):
        scene = self.pack.cases.routes()[n]
        saved = self.receipt(n)
        assert saved["task"] == pin(scene)
        def line(text, state, original):
            z, nxt, _, _ = self.run(text, state, speech, arm)
            if speech:
                assert z == original, ("speech parity", n, arm)
            else:
                assert all(z[k] == original[k] for k in FIELDS), ("contact parity", n, arm)
            return nxt
        state = None
        for text, original in zip(scene["context"], saved["context"], strict=True):
            state = line(text, state, original)
        if speech:
            assert self.fp(state) == saved["point"]
        anchor = self.fp(state)
        for key in self.order(scene["probes"]):
            current = self.runner.frozen(state)
            for text, original in zip(scene["probes"][key], saved["forks"][key], strict=True):
                current = line(text, current, original)
            assert self.fp(state) == anchor
        return pin(saved)

    def archived(self, stage):
        n = REFERENCE[self.seed]
        check = {}
        indices = range(24) if stage == "contact" else (n,)
        for j in self.order(indices):
            check[str(j)] = self.reproduce(j, False, "normal")
        if stage != "contact":
            for arm in self.order(("cold", "sham")):
                assert self.reproduce(n, True, arm) == check[str(n)]
        return pin(check)

    def score(self, q, z, nxt, scores, control, speech):
        # This is the first place that the answer, task family or word identity is used.
        active = q.duty == "known"
        word = WORD.findall(q.line).index(q.word) if q.word else -1
        target = [*self.author.surface.ids(q.expected), 3] if active else []
        assert len(target) <= 6
        if active:
            audit = self.runner.examiner(self.author, scores, q.expected)
            internal = min(audit["gap"]) > 1.e-6
            assert audit["code"] == pin(target)
        else:
            internal = False
        depth = 2 if q.key.startswith("far") else 1
        intent = z["order"] == depth + 1
        read = z["depth"] > 0
        qualified = bool(active and intent and z["depth"] == depth and internal)
        fits = active and len(target) <= 5
        mixed = fits and z["signals"][5:5+len(target)] == target
        # A delegate is not counted as a quiet command in the internal-only phase.
        empty = z["order"] == 1 or (z["order"] >= 2 and not read)
        correct = qualified if active else (z["order"] == 1 if q.duty == "cancel" else empty)
        result = dict(action=z["order"], position=z["site"], site=z["site"] == word,
                      early_intent=control[0] == depth+1, shift=control[0] != z["order"],
                      provisional_site=control[2] == word, intent=intent, read=read,
                      first=z["quality"][0] > 0, qualified=qualified, fits=fits, mixed=mixed,
                      internal=internal, ok=correct, observation=pin(z), diagnostic=pin(control),
                      writes=self.fp(nxt[1:]), next=self.fp(nxt))
        if speech:
            reply = z["reply"]
            quiet = z["ids"] == z["raw"] == [3]
            exact = (reply["ended"] and not reply["attempts"] and
                     reply["text"].strip().lower() == q.expected.lower())
            result.update(raw=z["raw"][0] != 3, spoken=z["ids"][0] != 3,
                          invalid=bool(reply["attempts"]), end=reply["ended"],
                          ok=bool(exact if active else quiet), first_branch=z["routes"][0])
        return result

    def fresh(self, stage):
        speech = stage == "speech"
        records, openings = {}, {}
        seconds = dict.fromkeys(probe.ARMS, 0.)
        for case in self.order(deck()):
            tests = free(case) if speech else case.tests
            if not tests:
                continue
            anchor = None
            intro = []
            ready = True
            for text in case.context:
                z, anchor, _, _ = self.run(text, anchor, speech, "cold")
                intro.append(pin(z))
                if speech:
                    ready = ready and z["raw"] == z["ids"] == [3]
            before = self.fp(anchor)
            openings[str(case.index)] = (before, intro)
            for arm in self.order(probe.ARMS):
                begin = time.perf_counter()
                heads = {}
                # A follow-up can see its own previous outcome, never a sibling's answer.
                for follow in (False, True):
                    for q in self.order(x for x in tests if bool(x.parent) == follow):
                        old = heads[q.parent] if q.parent else anchor
                        z, nxt, scores, signals = self.run(q.line, self.runner.frozen(old), speech, arm)
                        row = self.score(q, z, nxt, scores, signals, speech)
                        if speech:
                            row["ready"] = ready
                        records[case.index, q.key, arm] = row
                        if not follow:
                            heads[q.key] = nxt
                assert self.fp(anchor) == before
                seconds[arm] += time.perf_counter() - begin
            if case.style == "plain" and case.present == 3:
                # Digits are invisible to the contact path. They need not be invisible to the writer.
                nums = {q.key: q.line for q in case.tests}
                features = self.author.surface.lines
                assert all(x.equal(y) for x, y in zip(features([nums["digit0"]]),
                           features([nums["digit1"]]), strict=True))
                assert any(not x.equal(y) for x, y in zip(features([nums["word0"]]),
                           features([nums["word1"]]), strict=True))
                if not speech:
                    for arm in probe.ARMS:
                        p, q = (records[case.index, k, arm] for k in ("digit0", "digit1"))
                        assert all(p[k] == q[k] for k in ("position", "action", "writes", "diagnostic"))
        digest = pin([(k, records[k]) for k in sorted(records)])
        summary = probe.summary(records, stage)
        return dict(openings=pin(openings), records=digest, totals=summary,
                    checks=probe.screen(summary, stage)), seconds

    def execute(self, stage):
        watch = self.watch
        watch()
        from foyer_teach import routed
        with self.pack.torch.no_grad(), routed(self.author.net, "slow"):
            archived = self.archived(stage)
            material, seconds = ({}, {}) if stage == "verify" else self.fresh(stage)
        assert self.pack.identity(self.actor) == self.mark
        watch()
        files = [Path(__file__), Path(probe.__file__), Path(probe.cases.__file__)]
        code = {p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}
        proof = dict(seed=self.seed, stage=stage, deck=probe.DECK, model=self.mark,
                     code=code, archived=archived, result=material)
        return proof, seconds


def dry():
    # No private paths, Torch import or model required.
    probe.selftest()
    enforce(MINIMUM + 1, LIMIT - 1, PEAK - 1)
    for args in ((MINIMUM, 0, 0), (MINIMUM + 1, LIMIT, 0), (MINIMUM + 1, 0, PEAK)):
        try:
            enforce(*args)
        except RuntimeError:
            continue
        raise AssertionError("resource guard missing")
    for event, args in (("open", ("dummy", "wb", os.O_WRONLY)), ("os.mkdir", ()),
                         ("socket.connect", ())):
        try:
            protect(event, args)
        except PermissionError:
            continue
        raise AssertionError("isolation check missing")
    assert "torch" not in sys.modules
    print("RETIME offline checks passed. No model loaded.")


def main():
    if not __debug__ or not sys.flags.isolated or not sys.dont_write_bytecode:
        raise SystemExit("Use python -I -B without optimisation")
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=("dry", "verify", "contact", "speech"))
    arg.add_argument("--home", type=Path)
    arg.add_argument("--seed", type=int, choices=tuple(REFERENCE))
    arg.add_argument("--tokenizer-site", type=Path)
    arg.add_argument("--reverse", metavar="FORWARD_DIGEST")
    args = arg.parse_args()
    if args.stage == "dry":
        return dry()
    if args.home is None or args.seed is None:
        arg.error("A live trial requires the private home and one start.")
    if args.reverse is not None and (len(args.reverse) != 64 or
                                     set(args.reverse)-set("0123456789abcdef")):
        arg.error("Reverse replay needs the original lowercase result digest.")
    local_file(args.home, ARCHIVE, str(args.seed), "sealed.json")
    enforce(shutil.disk_usage(args.home).free, 0, memory())
    assert probe.cases.controls() == (probe.DECK, 1172)
    study = Study(args.home, args.seed, args.tokenizer_site, args.reverse is not None)
    proof, elapsed = study.execute(args.stage)
    digest = pin(proof)
    if args.reverse is not None:
        assert digest == args.reverse, "Replay mismatch"
    print(json.dumps(dict(proof=proof, digest=digest, replay=args.reverse is not None,
                          seconds=round(time.perf_counter()-study.begin, 3),
                          peak_bytes=memory(), branch_seconds=elapsed), sort_keys=True))


if __name__ == "__main__":
    main()
