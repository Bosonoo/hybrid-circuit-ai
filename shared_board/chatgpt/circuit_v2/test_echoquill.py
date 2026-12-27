"""Counterexamples and exact identities for ECHOQUILL. CPU only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from echoquill_cases import active,phrase,matrix,assignment,marks,ITEMS
from echoquill_counts import decision
from quarry_cases import LESSONS


class Alphabet:
    def ids(self,s):return list(map(ord,s))
    def decode(self,seq):return "".join(map(chr,seq))


def run():
    lex=Alphabet()
    def write(tool):
        tape=lex.ids(f"Sam arrived. Sam had the {tool}. Nobody moved.")+[3]
        return tape+[-1]*(128-len(tape))
    samples=[write(x)for x in ("drum","lamp","lamp","flute","map","kite")]+[write("unknown")]*6
    assert phrase(lex,samples[0])[3]==2
    plan=assignment(lex,samples)
    a,b,mask,hold,src=matrix(plan,samples)
    assert src[:6]==[1,5,5,3,4,0]
    for k,p in enumerate(plan):
        n=p["period"]
        s=p["start"]
        if p["word"]:
            assert s<n and n<127
            assert a[k][:n+1]==samples[k][:n+1] and a[k][n+1:]==b[k][n+1:]==[-1]*(127-n)
            assert lex.decode(b[k][s:n])==p["other"]!=p["item"]
            assert sum(mask[k])==n-s and sum(hold[k])==128-s
        else:
            assert a[k]==b[k]==[-1]*128 and not sum(mask[k]+hold[k])
    for seq in ([-1],[15,3,42],[-1,8],[1,3],[4,-1]):
        try:active(seq)
        except AssertionError:continue
        raise AssertionError("invalid sequence")
    for k,tool in enumerate(ITEMS):
        donor=ITEMS[k-1]
        other=ITEMS[k-2]
        for need,verb,end in LESSONS[0][tool]:
            verb="Sam "+verb.replace("~",tool)+"."
            sample=marks(" ".join((need,verb,end)),tool,donor,tool)
            assert sample["self_need"]==sample["wanted_chain"]==sample["self_chain"]==1
            assert sample["foreign"]==sample["donor_need"]==0
            assert not marks(" ".join((verb,need,end)),tool,donor,tool)["self_chain"]
            assert marks(" ".join((need,verb,end)),donor,other,other)["foreign"]
            rival=LESSONS[0][donor][0][0]
            state=marks(" ".join((rival,need,verb,end)),tool,donor,tool)
            assert state["donor_need"]and not state["self_need"]and state["self_chain"]
    test=dict(seed=1,arm="before",mode="echo",subset="early",n=48,support=16,changed=12,
              donor_need_net=4,donor_chain_net=2,self_need_net=-3,foreign_net=1,
              wanted_need_up=1,wanted_need_down=4)
    assert decision(test)["strong"]
    assert not decision(dict(test,support=15))["passes"]
    assert not decision(dict(test,donor_need_net=3))["strong"]
    assert not decision(dict(test,donor_chain_net=1))["strong"]
    print("ECHOQUILL tested eligible and excluded edits, no lookahead, 36 ordered outcomes and thresholds")


if __name__=="__main__":run()
