import unittest
import torch
import assembly
import doubt as d


class DoubtTest(unittest.TestCase):
    def test_evidence(self):
        self.assertIs(assembly.architecture("rehearse_doubt"),d.Doubt)
        layer=d.Evidence()
        self.assertEqual(sum(p.numel() for p in layer.parameters()),d.DIM)
        trace=torch.zeros(3,d.p.z.FEATURES)
        bank=torch.zeros(3,d.K,2,65)
        bank[0,2,0,20]=1.
        bank[1,5,0,20]=1.
        bank[2,2,1,20]=1.
        with torch.no_grad():
            layer.topic.bias.zero_()
            layer.topic.weight.zero_()
            layer.topic.bias[2]=40.
            self.assertEqual(layer(trace,bank).flatten().tolist(),[0.,1.,1.])
            self.assertEqual(layer(trace,bank,True).flatten().tolist(),[1.,0.,0.])
            layer.topic.bias.zero_()
            layer.topic.bias[d.K+2]=40.
            self.assertEqual(layer(trace,bank).flatten().tolist(),[1.,1.,1.])
            layer.topic.bias.zero_()
            layer.topic.bias[-1]=40.
            self.assertFalse(layer(trace,bank).any())

    def test_one_letter_at_allowed_boundary(self):
        held=torch.tensor([0.,1.,1.,1.,1.,0.])[:,None]
        signal=torch.ones_like(held)
        opener=torch.tensor([1.,1.,0.,1.,0.,0.])[:,None]
        live=torch.tensor([True,True,True,False,True,True])
        now=torch.zeros(6,65)
        now[:,0]=torch.tensor([0.,0.,0.,1.,1.,1.])
        extra=torch.randn(6,d.K+7)
        before=extra.clone()
        drive=torch.zeros_like(now)
        first=torch.zeros(65)
        first[40]=1.
        drive[:,2]=1.
        new,words,power=d.combine(held,signal,first,opener,now,live,extra,drive,signal)
        self.assertTrue(torch.equal(extra,before))
        self.assertEqual(words.argmax(1).tolist(),[2,40,2,2,2,2])
        self.assertTrue(torch.equal(power,signal))
        self.assertTrue(torch.equal(new[:,:7],extra[:,:7]))
        self.assertTrue(torch.equal(new[3,:-1],extra[3]))
        self.assertFalse(new[1,7:].any())
        self.assertEqual(new[:,-1].tolist(),[0.,0.,1.,1.,1.,1.])

    def test_more(self):
        import fit_doubt as f
        from collections import Counter
        extra=f.more_properties()
        self.assertEqual(Counter(map(len,extra)),{i:16 for i in range(3,10)})
        self.assertEqual(len(set(extra)),112)
        self.assertFalse({"name","height","size","colour","job","age","weight","birthday"}&set(extra))
        new=set(f.curriculum(True))
        old=set(f.curriculum())
        self.assertLess(old,new)
        self.assertEqual(len(new),1739+112*4*d.K)
        self.assertEqual(Counter(k for _,k in new-old),{j+d.K:448 for j in range(d.K)})
        self.assertTrue(all(s[:-1].split()[-1] in extra for s,_ in new-old))

    def test_training_partition(self):
        import fit_doubt as f
        rows=f.curriculum()
        self.assertEqual(len(rows),len(dict(rows)))
        self.assertEqual(set(k for _,k in rows),set(range(d.CLASSES)))
        for text,k in rows:
            self.assertFalse(any(a in text.lower() for a in ("'s age","'s birthday","'s weight","remind me")))
        self.assertTrue(all(k==2*d.K for s,k in rows if s.startswith("A: ")))
