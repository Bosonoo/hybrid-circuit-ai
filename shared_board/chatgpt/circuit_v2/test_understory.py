"""Local boundary tests. Rebuild the locked inputs with the original vocabulary."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import understory as u
import worldschool_balance as b
from tokenizers import Tokenizer


def main(src):
    ids=b.encoder(src)
    tok=Tokenizer.from_file(str(src/"v2books/edition1/alphabet.json"))
    data=u.c.examples()
    group={k:u.c.make(data[k],ids)for k in data}
    assert u.c.s.digest(group)==u.p.SIGNALS
    assert u.c.check(data)==u.p.HISTORIES
    decoder=lambda v:u.decode(tok,v)
    for k,slots in group.items():
        originals=[x["prompt"]["long"]for x in slots]
        for z in (0,1):
            batches=u.openings(slots,z,originals,decoder)
            for mode,v in batches.items():
                assert mode!="free"and v==originals[z]
        fake=[[[],*v[1:]]for v in originals]
        x=u.openings(slots,0,fake,decoder)
        assert x["given"][0]and not any(x[k][0]for k in ("self","third","first","twin"))
    assert u.cuts(["A\n","\nB\n\n","C","\n\n","D"],"".join)==[2,4]
    assert u.cuts(["A\n\nB\n\nC\n\nD"],"".join)==[0,0]
    assert u.cuts(["A\n\n","B\n\n","C\n\n"],"".join,2)==[2,0]
    a=u.c.s.short("known",0)[0]
    def story(who,tail=""):
        return list(ids(who+" used the "+a["tool"]+". "+a["effect"]+tail))
    yes=story(a["worker"],".")
    v=u.describe(a,[],yes+[3],tok)
    assert v["name"]and v["right"]and not v["wrong"]and v["event"]
    assert not u.describe(a,[],story(a["worker"]),tok)["event"]
    assert u.describe(a,[],story(a["other"],".")+[3],tok)["wrong"]
    assert u.describe(a,[],[3,-1],tok)["length"]==0
    print("UNDERSTORY 96 exact opening alignments, partial, earlier ending and reversed worker checked")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(Path(sys.argv[1]))
