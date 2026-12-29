"""Aggregate local, synthetic TUTORBENCH proofs. Export scores and hashes without raw text."""
from pathlib import Path
from hashlib import sha256
import csv
import io
import itertools
import json
import sys

sys.path.insert(0, str(Path(__file__).absolute().parent))
from tutorbench_train import course, summarize, teach
from tutorbench_run import STUDENT, ORIGINAL, RESTORE, safe, score, c
import tutorbench_teacher as lesson


def emit(name, rows):
    assert rows
    directory = safe.safe(Path(__file__).absolute().parent/"metrics")
    path = safe.safe(directory/f"tutorbench_{name}_001.csv")
    buf = io.StringIO(newline="")
    columns = tuple(rows[0])
    out = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    out.writeheader()
    for rec in rows:
        assert tuple(rec) == columns
        assert all(isinstance(v, (int, str, float)) for v in rec.values())
        out.writerow(rec)
    data = buf.getvalue().encode()
    assert len(data) < 1024**2
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    assert path.read_bytes() == data
    print(name, len(rows), sha256(data).hexdigest())


def overlap(teacher, donors, frozen):
    """The surface forms can be new while their word-id arrays repeat verbatim."""
    text = lesson.Text(lesson.alphabet())
    raw, encoded = set(), {}
    n = teacher["steps"]*teacher["batch"]
    for line, reply, label in itertools.islice(c.lesson_stream(), n):
        raw.add((line, reply))
        key = tuple(text.prefix(line, reply))
        encoded.setdefault(key, set()).add(label)
    rows = []
    for group in ("audit", "live", "yoked"):
        if group == "audit":
            cases = [(q.prompt(), a, z[3] == hint)
                     for (q, a, hint), z in zip(c.audit(), teacher["quality"]["log"], strict=True)]
        else:
            cases = []
            for q, r, donor in zip(c.deck("practice"), frozen["rows"], donors["rows"], strict=True):
                any_reply = r["first"] if group == "live" else donor
                branch = r["branches"][group]
                cases.append((q.prompt(), any_reply["text"], branch["raw_hint"] == branch["desired"]))
        sequences = [tuple(text.prefix(line, reply)) for line, reply, _ in cases]
        matched = [x in encoded for x in sequences]
        rows.append(dict(group=group, examples=n, unique_text=len(raw), unique_ids=len(encoded),
             conflicts=sum(len(options) > 1 for options in encoded.values()), probes=len(cases),
             probes_unique=len(set(sequences)), seen_text=sum((line, reply) in raw for line, reply, _ in cases),
             seen_ids=sum(matched), exact_seen=sum(int(s and z[2]) for s, z in zip(matched, cases)),
             exact_unseen=sum(int(not s and z[2]) for s, z in zip(matched, cases))))
    return rows


def item(label, row, correct):
    return {label+"_"+key:v for key, v in dict(ok=int(correct), active=int(row["ids"][0] != 3),
            raw_active=int(row["attempt"][0] != 3), ended=int(row["ended"]), bad=row["bad"],
            pieces=len(row["ids"]), query=row["query"], answer=c.digest(row["ids"]),
            state=row["after"]).items()}


def fixed(proof, donors):
    rows = []
    for q, changed, row, donor in zip(c.deck("practice"), c.deck("transfer"), proof["rows"], donors["rows"], strict=True):
        assert q.j == row["j"] and row["first"]["query"] == donor["query"]
        for arm in c.ARMS:
            z = row["branches"][arm]
            assert z["hint"] == c.NEUTRAL or q.compatible(z["hint"])
            assert z["retry"]["before"] == row["first"]["after"]
            assert z["pause"]["before"] == z["retry"]["after"]
            assert z["delayed"]["before"] == z["pause"]["after"]
            assert z["changed"]["before"] == z["delayed"]["after"]
            if arm in ("live", "yoked"):
                message = row["first"] if arm == "live" else donor
                assert q.example_hint(message["text"]) == z["desired"]
            values = dict(seed=1, j=q.j, kind=q.kind, pair=q.pair, reverse=q.reverse, arm=arm,
                hint=c.digest(z["hint"]), raw_hint=c.digest(z["raw_hint"]),
                rejected=int(z["raw_hint"] != z["hint"]), hint_match=int(z["desired"] == z["raw_hint"]),
                retry_prompt_tokens=z["tokens"], restored=int(q.j in RESTORE))
            for tag, record, case in (("donor", donor, q), ("first", row["first"], q),
                                     ("retry", z["retry"], q), ("pause", z["pause"], None),
                                     ("delayed", z["delayed"], q), ("changed", z["changed"], changed),
                                     ("fresh", row["fresh"], changed)):
                ok = score.pass_one(record, case) if case else score.silent(record)
                values.update(item(tag, record, ok))
            rows.append(values)
    return rows


def lessons(records):
    rows = []
    for arm, proof in records.items():
        for q, row in zip(c.deck("transfer"), proof["rows"], strict=True):
            assert q.j == row["j"] and row["fresh"]["before"] is None
            values = dict(seed=1, j=q.j, kind=q.kind, pair=q.pair, reverse=q.reverse, arm=arm,
                          restored=int(q.j in RESTORE))
            for name in ("fresh", "pause", "delayed"):
                ok = score.silent(row[name]) if name == "pause" else score.pass_one(row[name], q)
                values.update(item(name, row[name], ok))
            rows.append(values)
    return rows


def screen(records):
    return [dict(seed=1, arm=arm, j=j, kind=k, **item("prior", r, score.prior_ok(k, target, r)))
            for arm, row in records.items()
            for j, ((k, _, target), r) in enumerate(zip(c.PRIOR, row["prior"], strict=True))]


def summary(records):
    rows = []
    for (stage, arm), (replies, paused, baseline, live, split) in records.items():
        paired = score.delta(replies, live, split)
        rows.append(dict(seed=1, stage=stage, arm=arm, n=len(replies),
            **score.summary(replies, split), **score.delta(baseline, replies, split),
            live_repairs=paired["repairs"], live_spoils=paired["spoils"], live_same=paired["unchanged"],
            pause_n=len(paused), unwanted=sum(1-score.silent(r) for r in paused)))
    return rows


def contingency(proof):
    """Retrospective checks. Sharing fixed text is distinct from sharing a win."""
    data = proof["rows"]
    out = []
    for arm in c.ARMS[:-1]:
        for subset in ("all", "different"):
            rows = [(q, t, r) for q, t, r in zip(c.deck("practice"), c.deck("transfer"), data)
                    if subset == "all" or r["branches"][arm]["hint"] != r["branches"]["live"]["hint"]]
            for phase in ("retry", "delayed", "changed"):
                wins = [0]*4
                same_hint, same_reply, preserved = 0, 0, 0
                for q, t, r in rows:
                    control, live = (r["branches"][a] for a in (arm, "live"))
                    equal = control["hint"] == live["hint"]
                    if equal:
                        assert control[phase] == live[phase]
                    same_hint += int(equal)
                    same_reply += int(control[phase]["ids"] == live[phase]["ids"])
                    task = t if phase == "changed" else q
                    a, b = (score.pass_one(s[phase], task) for s in (control, live))
                    wins[2*a+b] += 1
                    preserved += int(b and score.pass_one(r["first"], q))
                out.append(dict(seed=1, control=arm, subset=subset, phase=phase, n=len(rows),
                                same_hint=same_hint, same_reply=same_reply, neither=wins[0],
                                live_only=wins[1], control_only=wins[2], both=wins[3],
                                live_and_initial=preserved))
    return out


def complete(proof, updated):
    out = []
    for arm in c.ARMS:
        strict = []
        revised = []
        for q, t, r in zip(c.deck("practice"), c.deck("transfer"), proof["rows"]):
            z = r["branches"][arm]
            strict.append(int(score.pass_one(z["retry"], q) and score.silent(z["pause"])
                            and score.pass_one(z["delayed"], q) and score.pass_one(z["changed"], t)))
            if updated:
                z = updated[arm]["rows"][q.j]
                revised.append(int(score.pass_one(z["fresh"], t) and score.silent(z["pause"])
                                 and score.pass_one(z["delayed"], t)))
        for stage, bits in (("retry_hold_delayed_changed", strict), ("fresh_hold_delayed", revised)):
            if bits:
                pairs = [x*y for x, y in zip(bits[::2], bits[1::2])]
                out.append(dict(seed=1, stage=stage, arm=arm, n=len(bits), complete=sum(bits),
                    opposed=sum(pairs[:8]), imagined=sum(pairs[8:12]), roles=sum(pairs[12:14]),
                    colour_and_clarify=sum(pairs[14:])))
    return out


def matched_worlds(groups):
    """Retrospective contrasts. The correction and plain event have the same outcome."""
    output = []
    for (stage, arm), (responses, _, _, _, split) in groups.items():
        cases = c.deck(split)
        for n in range(8):
            idx = (n, n+8, n+16)
            a, b, z = (responses[k]["ids"] for k in idx)
            expected = [cases[k].target() for k in idx]
            assert expected[0] == expected[1] and expected[0] != expected[2]
            hits = [score.pass_one(responses[k], cases[k]) for k in idx]
            output.append(dict(seed=1, stage=stage, arm=arm, j=n, reverse=n%2,
                 same_corrected=int(a == b), same_imagined=int(a == z), all_same=int(a == b == z),
                 right_regular=hits[0], right_corrected=hits[1], right_imagined=hits[2],
                 all_correct=int(all(hits))))
    return output


def additional(d, updates):
    import tutorbench_reserve as hold
    registered = safe.read(d, "reserve_seal")
    assert registered["source"] == sha256(Path(hold.__file__).read_bytes()).hexdigest()
    assert registered["deck"] == hold.seal()
    data, totals, details = {}, {}, []
    for arm in ("parent", *c.ARMS):
        run, check = (safe.read(d, label+arm) for label in ("reserve_","replay_reserve_"))
        assert run["deck"] == check["deck"] == registered["deck"]
        assert run["model"] == check["model"] == (STUDENT if arm == "parent" else updates[arm]["model"])
        assert check["rows"] == [run["rows"][j] for j in reversed(RESTORE)]
        assert run["score"] == hold.totals(run["rows"])
        data[arm] = []
        totals[arm] = run["score"]
        for q, record in zip(hold.deck(), run["rows"], strict=True):
            r = record["reply"]
            assert r["before"] is None and record["j"] == q.j
            ok = score.pass_one(r, q)
            data[arm].append(ok)
            details.append(dict(seed=1, arm=arm, j=q.j, kind=q.kind, reverse=q.reverse,
                                restored=int(q.j in RESTORE), **item("fresh", r, ok)))
    comparisons = []
    for arm, z in totals.items():
        new = totals["live"]
        requested = new["right"]-z["right"] >= 3 and new["opposed"]-z["opposed"] >= 1
        safe_answers = new["invalid"] <= z["invalid"] and new["started"] >= z["started"]
        comparisons.append(dict(seed=1, arm=arm, deck=registered["deck"], **z,
            live_repairs=sum(int(b > a) for a,b in zip(data[arm], data["live"])),
            live_spoils=sum(int(b < a) for a,b in zip(data[arm], data["live"])),
            meets=int(requested and safe_answers)))
    return details, comparisons


def trial_pairs(before, updates, reserve):
    """Count identical emitted sequences separately from identical recurrent states."""
    earlier = {"parent":[r["fresh"] for r in before["rows"]]}
    earlier.update({a:[r["fresh"] for r in u["rows"]] for a,u in updates.items()})
    later = {a:[r["delayed"] for r in u["rows"]] for a,u in updates.items()}
    out = []
    for phase, all_arms in (("first", earlier), ("delayed",later), ("reserve",reserve)):
        for x, y in itertools.combinations(all_arms, 2):
            same_text, same_ids, same_trial, same_state = 0, 0, 0, 0
            assert len(all_arms[x]) == len(all_arms[y]) == 32
            for a,b in zip(all_arms[x], all_arms[y], strict=True):
                assert a["query"] == b["query"]
                same_text += int(a["text"] == b["text"])
                same_ids += int(a["ids"] == b["ids"])
                same_trial += int(a["attempt"] == b["attempt"])
                same_state += int(a["after"] == b["after"])
            out.append(dict(stage=phase, seed=1, a=x, b=y, n=32, same_text=same_text,
                            same_tokens=same_ids, same_raw=same_trial, same_state=same_state))
    return out


def visit_groups(frozen, updates):
    rows = frozen["rows"]
    fresh, initial = ([r[tag] for r in rows] for tag in ("fresh","first"))
    records = {("first","parent"):(initial, [], initial, initial, "practice"),
               ("fresh","parent"):(fresh, [], fresh, fresh, "transfer")}
    for tag in ("retry", "delayed", "changed"):
        split = "transfer" if tag == "changed" else "practice"
        base = initial if split == "practice" else fresh
        live = [r["branches"]["live"][tag] for r in rows]
        for arm in c.ARMS:
            replies = [r["branches"][arm][tag] for r in rows]
            pause = [r["branches"][arm]["pause"] for r in rows] if tag == "delayed" else []
            records[(tag,arm)] = replies, pause, base, live, split
    if updates:
        for tag in ("fresh", "delayed"):
            live = [r[tag] for r in updates["live"]["rows"]]
            for arm in c.ARMS:
                data = updates[arm]["rows"]
                replies = [r[tag] for r in data]
                pause = [r["pause"] for r in data] if tag == "delayed" else []
                records[("updated_"+tag,arm)] = replies, pause, fresh, live, "transfer"
    return records


def decision(frozen, updates):
    check = frozen["score"]
    live = check["live"]
    comparison = []
    for a in c.ARMS[:-1]:
        ctrl = check[a]
        improvement = live["retry"]["right"]-ctrl["retry"]["right"]
        late = live["delayed"]["right"]-ctrl["delayed"]["right"]
        opposite = live["changed"]["opposed"]-ctrl["changed"]["opposed"]
        no_harm = all(live[k]["invalid"] <= ctrl[k]["invalid"] for k in ("retry","delayed","changed"))
        no_harm &= live["unwanted"] <= ctrl["unwanted"] and live["retry"]["spoils"] <= ctrl["retry"]["spoils"]
        eligible = check["distinct"] >= 8 and improvement > 0 and late >= 2 and opposite >= 1 and no_harm
        comparison.append(dict(seed=1, stage="frozen", control=a, distinct=check["distinct"],
                 gain=improvement, delayed=late, opposing=opposite, protected=int(no_harm), meets=int(eligible)))
    if updates:
        active = updates["live"]["score"]
        old = score.old(frozen["prior"])
        valid = sum(x and not y for x, y in zip(old["bits"], active["prior"]["bits"])) < 2
        valid &= all(active["prior"][k] >= old[k] for k in old if k != "bits")
        valid &= active["first"]["started"] >= check["fresh"]["started"]
        valid &= active["first"]["invalid"] <= check["fresh"]["invalid"]
        for a in c.ARMS[:-1]:
            another = updates[a]["score"]
            gain = active["first"]["right"]-another["first"]["right"]
            delayed = active["delayed"]["right"]-another["delayed"]["right"]
            pair = active["first"]["opposed"]-another["first"]["opposed"]
            protected = valid and active["unwanted"] <= another["unwanted"]
            protected &= all(active[k]["invalid"] <= another[k]["invalid"] and
                             active[k]["started"] >= another[k]["started"] for k in ("first", "delayed"))
            eligible = gain >= 3 and pair >= 1 and delayed > 0 and protected and check["distinct"] >= 8
            comparison.append(dict(seed=1, stage="updated", control=a, distinct=check["distinct"],
                        gain=gain, delayed=delayed, opposing=pair, protected=int(protected), meets=int(eligible)))
    return comparison


def load(d, fitted):
    teacher = safe.read(d, "teacher")
    own = Path(__file__).absolute().parent
    protocol = (own/"TUTORBENCH.md").read_text(encoding="utf-8").split("### Implementation notes")[0].rstrip()+"\n"
    assert sha256(protocol.encode()).hexdigest() == teacher["code"]["TUTORBENCH.md"]
    assert teacher["quality"]["passed"]
    donors, frozen = safe.read(d, "donor"), safe.read(d, "frozen")
    assert donors["student"]["model"] == ORIGINAL and frozen["student"]["model"] == STUDENT
    assert frozen["tutor"] == teacher["model"] and frozen["yoke"] == c.digest(donors)
    assert frozen["deck"] == donors["deck"] == c.inventory()
    assert frozen["score"] == score.frozen(frozen["rows"])
    for file, ref in {**teacher["code"], **frozen["code"]}.items():
        if file != "TUTORBENCH.md":
            assert sha256((own/file).read_bytes()).hexdigest() == ref
    for row in frozen["rows"]:
        record = safe.read(d, "frozen_"+format(row["j"], "02"))
        assert record["row"] == row
        for tag, expected in (("student",frozen["student"]), ("tutor",frozen["tutor"]), ("yoke",frozen["yoke"])):
            assert record[tag] == expected
    old = safe.read(d, "replay")
    assert old["frozen"] == c.digest(frozen) and old["matched"] == len(RESTORE)*4
    updates, fits = {}, {}
    if fitted:
        training = c.digest(course(frozen))
        sets = set()
        for arm in c.ARMS:
            fit = safe.read(d, "fit_"+arm)
            assert fit["practice"] == training and fit["parent"] == STUDENT and fit["arm"] == arm
            assert len(fit["steps"]) == teach.STEPS and fit["adjusted"] == teach.SIZE
            sets.add(c.digest([[v[k] for k in ("target_hash","ticks","targets","anchors","ignored")]
                                for v in fit["steps"]]))
            exam, replay = (safe.read(d, name+arm) for name in ("updated_", "repeat_"))
            assert exam["fit"] == replay["fit"] == c.digest(fit)
            assert exam["model"] == replay["model"] == fit["model"]
            assert exam["score"] == summarize(exam, frozen)
            assert replay["rows"] == [exam["rows"][j] for j in reversed(RESTORE)]
            for row in exam["rows"]:
                case = safe.read(d, "visit_"+arm+"_"+str(row["j"]))
                assert case["row"] == row and case["fit"] == exam["fit"]
            updates[arm] = exam
            fits[arm] = fit
        assert len(sets) == 1
    return teacher, donors, frozen, updates, fits


def export(d, fitted, write, snapshot=False):
    teacher, donors, frozen, updates, fits = load(d, fitted)
    counts = summary(visit_groups(frozen, updates))
    for row in counts:
        print(row["stage"], row["arm"], *(row[k] for k in ("right","count","ordinary","corrected","imagined",
              "roles","colours","clarifications","opposed","same","started","caps","invalid",
              "repairs","spoils","live_repairs","live_spoils","unwanted")))
    for row in decision(frozen, updates):
        print(row)
    rows = fixed(frozen, donors)
    duplicates = overlap(teacher, donors, frozen)
    print("TUTORBENCH transformed-prefix audit", duplicates)
    x = frozen["score"]
    for arm in c.ARMS:
        print(arm, {k:x[arm][k] for k in ("exact","rejected","words","pieces")})
    print("old", {a:score.old(rec["prior"]) for a, rec in dict(parent=frozen, **updates).items()})
    if fitted:
        extra, reserve = additional(d, updates)
        reserve_views = {a:[r["reply"] for r in safe.read(d,"reserve_"+a)["rows"]]
                         for a in ("parent",*c.ARMS)}
        paired = trial_pairs(frozen, updates, reserve_views)
        for row in reserve:
            print("TUTORBENCH reserve", row)
    if not write:
        return
    prefixes = ["teacher", "donor", "frozen", "replay"]
    if fitted:
        prefixes.extend(head+arm for head in ("fit_", "updated_", "repeat_") for arm in c.ARMS)
        prefixes.extend(head+arm for head in ("reserve_", "replay_reserve_") for arm in ("parent", *c.ARMS))
        prefixes.append("reserve_seal")
    receipts = []
    for name in prefixes:
        doc = json.loads(safe.data(d, name+".json").read_bytes())
        receipts.append(dict(seed=1, stage=name, proof=doc["digest"], wall_seconds=doc["seconds"],
                             peak_mib=doc["memory"]["peak"]))
    audit = teacher["quality"]
    emit("teacher", [dict(seed=teacher["seed"], parameters=teacher["parameters"], steps=teacher["steps"],
        batch=teacher["batch"], supervised=teacher["pieces"], seconds=teacher["fit_seconds"],
        audit_seconds=teacher["generation_seconds"], cases=audit["n"], exact=audit["exact"],
        compatible=audit["compatible"], comparisons=audit["twins"], both=audit["both"],
        raw_invocation_seconds=frozen["teacher_seconds"], teacher=teacher["model"],
        parent=ORIGINAL, student=STUDENT, protocol=teacher["code"]["TUTORBENCH.md"], **frozen["deck"])])
    emit("frozen", rows)
    emit("overlap", duplicates)
    emit("contingency", contingency(frozen))
    if snapshot:
        return
    emit("receipts", receipts)
    emit("summary", counts)
    emit("complete", complete(frozen, updates))
    emit("worlds", matched_worlds(visit_groups(frozen, updates)))
    emit("prior", screen(dict(parent=frozen, **updates)))
    emit("decision", decision(frozen, updates))
    if fitted:
        emit("pairs", paired)
        emit("reserve", extra)
        emit("reserve_summary", reserve)
        emit("learned", lessons(updates))
        emit("updates", [dict(seed=1, arm=arm, step=j+1, parameters=rec["parameters"],
              adjusted=rec["adjusted"], model=rec["model"], fit_seconds=rec["seconds"],
              **{k:v for k, v in step.items() if k not in ("first","retry")})
             for arm, rec in fits.items() for j, step in enumerate(rec["steps"])])


if __name__ == "__main__":
    mode = sys.argv[2]
    assert mode in ("preview", "preview_all", "export", "frozen_only", "snapshot")
    d = safe.safe(Path(sys.argv[1])/safe.HOME)
    safe.guard(d)
    export(d, mode in ("preview_all", "export"), mode in ("export", "frozen_only", "snapshot"),
           mode == "snapshot")
