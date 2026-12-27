"""Rebuild UNDERSTORY scores from the signed inputs and actual output pieces."""
from pathlib import Path
from collections import defaultdict
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from tokenizers import Tokenizer
import worldschool_balance as b
import understory as u
from test_understory_public import summary
from booklens import sha,stamp


def load(f):
    return json.loads(f.read_bytes())


def both(d):
    a,b=[load(d/(stage+".json"))for stage in ("exam","repeat")]
    assert a["proof"]==b["proof"]
    return a["proof"],a["seconds"]+b["seconds"],max(a["temperature"],b["temperature"])


def emit(home,out):
    ids=b.encoder(home)
    file=home/"v2books/edition1/alphabet.json"
    tok=Tokenizer.from_file(str(file))
    cases=u.c.examples()
    assert u.c.check(cases)==u.p.HISTORIES
    packets={k:u.c.make(cases[k],ids)for k in u.c.KINDS}
    assert u.c.s.digest(packets)==u.p.SIGNALS
    tables=defaultdict(list)
    for i in (1,2,3):
        dest=out/f"v2understory{i}"
        if not (dest/"repeat.json").exists():continue
        check,_,_=both(out/f"v2pilotlight{i}")
        q,t,hot=both(dest)
        assert check["ref"]==q["ref"] and q["ref"]["seed"]==i and q["ref"]["split"]=="whole"
        assert q["scripts"]==u.scripts()and check["scripts"]==u.p.code()
        assert stamp(check)==q["pilot"]and check["clock"]==q["clock"]and check["mask"]==q["mask"]
        assert check["inputs"]==q["signals"]==u.p.SIGNALS and check["source"]==u.p.HISTORIES
        tape=dest/"tapes.json"
        assert q["tapes"]==sha(tape)
        entries=u.measure(load(tape),packets,tok,check["decisions"])
        assert q["rows"]==entries
        tables["runs"].append(dict(seed=i,ticks=q["steps"],writer=q["ref"]["whole"],pilot=q["pilot"],
            scripts=stamp(q["scripts"]),alphabet=sha(file),tapes=q["tapes"],duration=t,heat=hot,
            exam=sha(dest/"exam.json"),repeat=sha(dest/"repeat.json")))
        tables["items"].extend(dict(seed=i,**v)for v in entries)
        for row in summary(entries):
            tables["panels"].append(dict(seed=i,**row))
            if row["panel"]in ("known","both"):
                print(i,*[row[k] for k in ("panel","mode","valid","name","tool","action","event",
                    "name_pairs","action_pairs","event_pairs","gap","local","credit")])
    assert tables["runs"]
    for part,entries in tables.items():
        for j in range(0,len(entries),480):
            report.output(f"understory_{part}_{j//480+1:03d}.csv",entries[j:j+480])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit(*map(Path,sys.argv[1:]))
