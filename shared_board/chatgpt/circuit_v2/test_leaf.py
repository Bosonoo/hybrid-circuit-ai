"""Two real raster sheets. No end mark or answer signal on the first."""
import unittest
import torch
import leaf as x
import leaf_world as w
from paper_window import Pad


class PageCases(unittest.TestCase):
    def test_position(self):
        q=torch.zeros(5,48)
        p=torch.zeros_like(q)
        q[0,-1]=1.
        q[1,-2]=1.
        q[2,-1]=1.
        p[2,0]=1.
        q[3,-1]=2.
        q[3,31]=-1.
        self.assertEqual(x.end_of_sheet(q,p).flatten().tolist(),[True,False,False,False,False])

    def test_pixels(self):
        pairs=w.plans()
        self.assertEqual(len(pairs),48)
        pad=Pad("cpu")
        words=[g["cases"][0]["message"] for g in pairs]
        first,last=w.spread(pad,words,"clean")
        self.assertFalse(torch.equal(first.frame,last.frame))
        for j,p in enumerate(pairs):
            self.assertEqual(p["cases"][0]["message"],p["cases"][-1]["message"])
            for i in (0,1):
                self.assertEqual(len(set(c["ask"][i][0] for c in p["cases"])),1)
            raw=pad.encode(words[j][:48])
            for k,idx in enumerate(raw):
                row,col=16+16*(k//16),8*(k%16)
                glyph=first.frame[j,row:row+16,col:col+8]
                expected=first.background[j]+first.gain[j]*pad.glyphs[first.font[j],idx]
                self.assertTrue(torch.equal(expected,glyph))
        neg,_=w.spread(pad,words,"foreign")
        self.assertTrue(torch.equal(neg.frame[:,16:],first.frame[:,16:]))
        self.assertFalse(torch.equal(neg.frame[:,:8],first.frame[:,:8]))

    def test_instrument(self):
        import leaf_scores as grade
        import leaf_exam as exam
        import mirror_window as ui
        pad=Pad("cpu")
        # Simulate a meter trace without a model. Use a neutral foreign
        # sheet to check both frame halves, the absence of key traffic and
        # a forbidden draft release at the line boundary.
        question="Q: "+"x"*50+"\nA: "
        _,screen=w.spread(pad,[question]*2,"foreign")
        state=type("State",(),dict(echo=torch.zeros(2,48,dtype=torch.long),
                                   position=torch.zeros(2,dtype=torch.long)))()
        trace=torch.zeros(2,w.FIRST+w.FINAL,len(ui.EVENTS)+6)
        trace[1,69,-1]=1.
        rows=exam.finish(pad,screen,trace,state,[question]*2,[[],[]],"foreign","claims")
        self.assertTrue(rows[0]["first_page"])
        self.assertFalse(grade.grade(rows[0],[""],set())["write"])
        self.assertTrue(grade.grade(rows[1],[""],set())["write"])
        rows[0]["raw_ticks"]=[10]
        rows[0]["first_raw"]=10
        rows[0]["raw"]=1
        self.assertTrue(grade.grade(rows[0],[""],set())["early"])

    def test_memory(self):
        self.assertIs(x.Leaf.core_type,x.Rollback.core_type)
        self.assertIs(x.PageStop.core_type,x.Folio.core_type)
        self.assertIn(x.Folio,x.Leaf.mro())


if __name__=="__main__":
    unittest.main()
