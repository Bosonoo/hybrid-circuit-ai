"""R3J. An examiner can grade the same single CPU transition called by the UI."""
from pathlib import Path
import io
import random
import sys
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from visual_circuit import Brain, Display, action
from gesture_train import OUT, save


@torch.inference_mode()
def check_one(r, net):
    display = Display(r.randrange(100_000_000))
    learner = Brain(net.tag, net.network)
    # Only the examiner retains this assignment. The application has no
    # object-to-word association and the learner only sees text and RGB.
    names = r.sample(display.options, 4)
    goals = display.hand[:]
    schedule = [("teach",), ("gesture", "utter"), ("utter", "gesture")]
    r.shuffle(schedule)
    for i, prompts in enumerate(schedule):
        for command in prompts:
            display.shuffle()
            action(learner, display, command, names[i], display.hand.index(goals[i]))
    before = tuple(v.clone() for v in learner.state)
    store = io.BytesIO()
    learner.dump(store)
    branch = Brain(net.tag, net.network)
    store.seek(0)
    branch.restore(store)
    equal = lambda: all(torch.equal(v, w) for v,w in zip(learner.state, branch.state, strict=True))
    assert equal() and all(torch.equal(v, w) for v,w in zip(before, branch.state, strict=True))
    results = {}

    def ask(command, i):
        display.shuffle()
        pos = 0 if i == 3 else display.hand.index(goals[i])
        line, rgb, result = action(learner, display, command, names[i], pos)
        other = branch.step(line, rgb)
        assert result == other and equal()
        return result, pos

    results["unknown"] = [ask("find", 3)[0][0] == 3]
    for op in ("find", "reverse", "draw"):
        ok = []
        for i in r.sample(range(3), 3):
            (point, word, pen), position = ask(op, i)
            expected = tuple(display.world.motifs[goals[i]].tolist())
            ok.append({"find": point == position, "reverse": word == names[i], "draw": pen == expected}[op])
        results[op] = ok
    i = r.randrange(3)
    p = display.hand.index(goals[i])
    display.replace(p)
    goals[i] = display.hand[p]
    ask("change", i)
    results["neighbor"] = []
    for j in r.sample(range(3), 3):
        answer, pos = ask("find", j)
        if j == i:
            results["correct"] = [answer[0] == pos]
        else:
            results["neighbor"].append(answer[0] == pos)
    results["complete"] = [all(all(v) for v in results.values())]
    return results


def test():
    torch.set_num_threads(1)
    for seed in "123":
        for family in "CG":
            tag = family+"PE"+seed
            net = Brain(tag)
            data = dict(model=tag, identity=net.identity, panels=[])
            for salt in (895001, 429653):
                r = random.Random(salt)
                rows = [check_one(r, net) for _ in range(32)]
                bits = {k: "".join(str(int(y)) for row in rows for y in row[k]) for k in rows[0]}
                pct = {k: round(100*v.count("1")/len(v), 5) for k,v in bits.items()}
                # Use the neighbour question as a retention check too.
                ok = all(v >= (70 if k=="complete" else 90) for k,v in pct.items())
                data["panels"].append(dict(salt=salt, restored=32, parity=True, passed=ok,
                                           percent=pct, cases=rows))
            save(OUT / "R3J" / (tag+".json"), data)
            print("saved", tag)


if __name__ == "__main__":
    test()
