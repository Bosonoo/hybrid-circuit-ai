"""Continuations, causal interventions and blind comparison of the prior path."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from wholeword_run import (prefix,open_body,group_by_turns,collect,definitions,parent_receipt,
    VARIANTS,Region,read,listen,fold,batches,encode_snapshot,decode_snapshot,code,
    resume_path,check_history,MODELS,VIEWS,CAP,select,cat)
from wholeword_cell import hear
from wholeword_course import currents

ROOT=Path(os.environ["CIRCUIT_V2_HOME"])


class WholeCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tests,_,_=definitions(ROOT)

    def test_all_exposures(self):
        for key,records in self.tests.items():
            groups=list(group_by_turns([r["turns"] for r in records]))
            assert sorted(q for g in groups for q in g)==list(range(len(records)))
            assert all(len(g)<=12 for g in groups)

    @torch.inference_mode()
    def test_buckets(self):
        reader,port,weights=open_body(ROOT,"barebriefbase",1)
        nets={"local":Region("local")}
        fields=self.tests["change"][:12]
        previous=prefix(reader.net,port,nets,[t["turns"][:-1] for t in fields])
        s=previous["local"]
        lines=[x["turns"][-1] for x in fields]
        # Use different length requests even for opposite answers. A bank
        # exchange within a length bucket would incorrectly exchange tasks.
        assert len(set(len(reader.tokens(x)) for x in lines))>=2
        h,met=listen(reader.net,port,nets,batches(lines),previous,True,VIEWS)
        assert code(met["local","live"])==code(met["local","sham"])
        check=met["local","swap"]
        for j,v in enumerate(lines):
            here=fold(s,lambda y:y[j:j+1])
            prior=here._replace(bank=s.bank[[j^1]])
            scores,one=hear(reader.net,nets["local"],port,[currents(v)],prior,True)
            torch.testing.assert_close(scores,h[j:j+1],atol=.0001,rtol=.0001)
            torch.testing.assert_close(one.bank[0],check.bank[j],atol=.0001,rtol=.0001)
        ids=torch.arange(12)
        halves=[fold(s,lambda y:y[g]) for g in (ids[:6],ids[6:])]
        assert code(cat(halves))==code(s)
        take=select(ids<6,s,check)
        assert torch.equal(take.bank[:6],s.bank[:6]) and torch.equal(take.bank[6:],check.bank[6:])

    @torch.inference_mode()
    def test_stop_and_parent(self):
        key="fresh_name_delay"
        items=self.tests[key]
        for a in MODELS:
            reader,port,identity=open_body(ROOT,a,1)
            reference,sig=parent_receipt(ROOT,a,1,identity)
            nets={m:Region(m) for m in VARIANTS}
            turns=[r["turns"] for r in items[:12]]
            lines=[r[-1] for r in turns]
            prior=prefix(reader.net,port,nets,[r[:-1] for r in turns])
            saved={k:code(x) for k,x in prior.items()}
            out,proofs=collect(reader,port,nets,prior,VIEWS,lines,CAP,True)
            assert all(r[m]==r[m+"_sham"] for r in out for m in nets)
            assert check_history(key,out,read(reference))==12
            assert saved=={k:code(x) for k,x in prior.items()}
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/"s.pt"
                identity=encode_snapshot(path,prior)
                with self.assertRaises(AssertionError):
                    decode_snapshot(path,"0"*64)
                after=decode_snapshot(path,identity)
                assert resume_path(reader,port,nets,after,lines)==proofs
            out[3]["parent"]["ids"]=[0]
            with self.assertRaises(AssertionError):
                check_history(key,out,read(reference))


if __name__=="__main__":
    unittest.main()
