"""The high-bit flags must never affect what the policy perceives."""
from pathlib import Path
import sys
import tempfile
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import refrain_train as fit
from book_train import weights
from refrain_pack import target,excluded
from refrain_cases import cases,CASES


class Example:
    def encode(self,x):
        class Row:
            ids=list(map(ord,x))
            offsets=[(i,i+1) for i in range(len(x))]
        return Row

    def decode(self,ids):
        return "".join(map(chr,ids))


class Training(unittest.TestCase):
    def test_shift_and_cost(self):
        torch.manual_seed(1)
        raw=torch.randint(8,4096,(fit.BATCH,513),dtype=torch.int32)
        flags=torch.randint(0,16,raw.shape,dtype=raw.dtype)<<12
        x,y=fit.piece(raw,1)
        p,q=fit.piece(raw|flags,1)
        self.assertTrue(torch.equal(x,p))
        self.assertTrue(torch.equal(y,q&fit.CODE))
        v,w=fit.piece(raw,2)
        self.assertTrue(torch.equal(y[:,-1],v[:,0]))
        z=torch.zeros(fit.BATCH,256,4096,requires_grad=True)
        loss,counts=fit.purpose(z,q)
        self.assertEqual(len(counts),8)
        self.assertAlmostEqual(float(loss.detach()),fit.math.log(4096.),places=5)
        loss.backward()
        self.assertTrue(z.grad.isfinite().all())

    def test_label_side_only(self):
        q="Say blue."
        a="Blue bluer a blue."
        raw=target(Example(),q,a,("blue",),False)
        self.assertEqual([i&4095 for i in raw],[1,*[ord(k)+8 for k in q],3,2,*[ord(k)+8 for k in a],3])
        self.assertFalse(any(i>4095 for i in raw[:len(q)+3]))
        self.assertEqual(sum(bool(i&fit.GOLD) for i in raw),8)
        self.assertEqual(sum(bool(i&fit.EDGE) for i in raw),7)
        self.assertEqual(sum(bool(i&fit.ANSWER) for i in raw),len(a)+1)
        self.assertFalse(any(i&fit.FACT for i in raw))
        self.assertTrue(all(r[c] in excluded() for r in cases() for c in CASES))

    def test_parent_guard(self):
        fit.setup("cpu",1)
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"fixture.f32"
            net=fit.make("rail","small",False)
            sha=weights(file,net)
            loaded,_=fit.parent("briefbase",2,file,sha,"bare",False)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(net.parameters(),loaded.parameters(),strict=True)))
            with self.assertRaises(ValueError):
                fit.parent("briefbase",2,file,"0"*64,"bare",False)
            with self.assertRaises(ValueError):
                fit.parent("briefbase",2,file,sha,"four",False)


if __name__=="__main__":
    unittest.main()
