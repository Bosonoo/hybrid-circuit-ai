"""ORDERNOTE, hold the words fixed and move the two role statements.
Recreate the source and input digests with python -I -B ordernote_cases.py INPUTS.
"""
from pathlib import Path
import itertools,re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fieldkit_cases as c
import fieldkit_read as f

MODES=("blind","taught","early","late","early_plain","late_plain")
FIELDS=("person","device","verb","result","delay")
PIN="132c1f33e3ae3847db01fc183a2fac9f0b80e16bd39ccb015af20044ab4bbc3f"
SIGNALS="b46a5a7fdca0f5cc4f9b26cab213dfae269e647b61934d0992d9813fd15e2e04"


def filler(ids):
    # Pick by exact token count only. No relation to the names or the answers.
    options={}
    for a,b,d,e in itertools.product(
          ("","small ","small brown ","small round brown "),
          ("room","old room","old room in the house","old room in the house at the end of the road"),
          ("","soft ","soft yellow ","soft yellow wool "),
          ("chair","wooden chair","tall wooden chair","tall wooden chair beside the window","tall wooden chair beside the window in the corner")):
        text=f"There was a {a}table in the middle of the {b}. A {d}rug lay under a {e}."
        options.setdefault(len(ids(" "+text)),text)
    return options


def separate(row,short):
    prefix=c.WORLDS[row["j"]][0]+"."
    assert row["account"].startswith(prefix+" ") and short["account"].startswith(prefix+" ")
    role=short["account"][len(prefix):]
    whole=row["account"][len(prefix):]
    assert whole.count(role)==1 and (whole.startswith(role)or whole.endswith(role))
    more=whole.replace(role,"")
    return prefix,role,more


def make(ids):
    known=c.cases()
    assert c.check(known)==f.FIXED
    initial=c.stimuli(known,ids)
    assert c.stamp(initial)==f.INPUTS
    options=filler(ids)
    cases={k:{g:[]for g in c.GROUPS}for k in MODES}
    lengths={}
    for key in c.GROUPS:
        for j,row in enumerate(known["taught"][key]):
            short=known["blind"][key][j]
            start,names,how=separate(row,short)
            n=len(ids(row["account"]))-len(ids(short["account"]))
            assert lengths.setdefault(j,n)==n
            plain=" "+options[n]
            lex={row[x].lower() for x in ("person","other","device","bad","verb","contrary","result","reverse")}
            assert not lex.intersection(re.findall("[a-z]+",plain.lower()))
            content=dict(blind=names,taught=row["account"][len(start):],early=names+how,
                         late=how+names,early_plain=names+plain,late_plain=plain+names)
            for mode,text in content.items():
                cases[mode][key].append(dict(row,mode=mode,account=start+text))
    views={}
    for mode,batches in cases.items():
        views[mode]={}
        for key,group in batches.items():
            x=c.packet([dict(account=q["account"])for q in group],ids)
            if mode in c.MODES:assert x==initial[mode][key]
            views[mode][key]=dict(context=x["context"],branches={k:x["branches"][k]for k in FIELDS})
    for key in c.GROUPS:
        group={mode:v[key]for mode,v in views.items()}
        assert len({c.stamp(x["branches"])for x in group.values()})==1
        for j in range(12):
            inp={k:x["context"][j]for k,x in group.items()}
            assert sorted(inp["early"])==sorted(inp["late"])==sorted(inp["taught"])
            assert sorted(inp["early_plain"])==sorted(inp["late_plain"])
            assert inp["taught"]==inp["early" if (j//4)%2 else "late"]
            assert len(inp["early_plain"])==len(inp["taught"])==len(inp["blind"])+lengths[j]
            keep=len(inp["blind"])
            assert inp["blind"]==inp["early"][:keep]==inp["early_plain"][:keep]
            prefix=len(ids(c.WORLDS[j][0]+"."))+2
            assert inp["blind"][prefix:]==inp["late"][prefix+lengths[j]:]==inp["late_plain"][prefix+lengths[j]:]
        for m in ("blind","early_plain","late_plain"):
            assert group[m]==views[m][key[:2]+"0"]
    return cases,views


if __name__=="__main__":
    import worldschool_balance as w
    assert sys.flags.isolated and not sys.flags.optimize
    ids=w.encoder(Path(sys.argv[1]))
    cases,x=make(ids)
    print(c.stamp(cases),c.stamp(x))
    assert c.stamp(cases)==PIN and c.stamp(x)==SIGNALS
