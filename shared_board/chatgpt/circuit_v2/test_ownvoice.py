"""Reliability and separation of an examiner-only readout."""
import unittest
import numpy as np
from ownvoice_read import evaluate,panel,decode,FIELDS,TOTAL,WIDTHS


class Voice(unittest.TestCase):
    def test_tied_rows(self):
        X=np.ones((12,8))
        pred,margin=decode(X,np.arange(12)%4,X)
        self.assertTrue((pred==-1).all() and (margin<=1.e-6).all())

    def test_probe_order(self):
        X=np.eye(4).repeat(16,axis=0)*np.array([.1,1.,100.,1.])
        y=np.repeat(np.arange(4),16)
        pred,margin=decode(X,y,X[[17,2,33,49]])
        self.assertEqual(pred.tolist(),[1,0,2,3])
        self.assertGreater(min(margin),.9)
        shifted,_=decode(X,y,np.concatenate([X[:1],1000*X[1:]]))
        self.assertEqual(int(shifted[0]),0)

    def test_free_and_forced(self):
        rows=[]
        currents=[]
        for j in range(TOTAL):
            teachers=[0,1,2,3]
            probes=[j%4,(j+2)%4]
            labels=teachers+probes
            alt=[dict(item=u,continued=1,same=1) for u in labels]
            rows.append(dict(j=j,parity=1,role=0,alternatives=alt))
            volts={}
            for key,width in zip(FIELDS,WIDTHS,strict=True):
                x=np.eye(width)[labels]
                volts[key]=x if key=="gain" else 0.*x
            currents.append(volts)
        one=lambda:[q for q in panel(evaluate(rows,currents)) if q["group"]=="fresh" and q["view"]=="gain"][0]
        result=one()
        self.assertEqual((result["scripted"],result["free"],result["recovered"],result["qualifies"]),(32,16,8,1))
        rows[-1]["alternatives"][-1]["item"]=-1
        rows[-2]["role"]=2
        new=one()
        self.assertEqual((new["scripted"],new["free"],new["eligible"],new["recovered"]),(32,13,13,6))

    def test_transfer_labels_do_not_change_fit(self):
        X=np.eye(4)
        a=decode(X,np.arange(4),X)
        b=decode(X,np.arange(4),X[::-1])
        np.testing.assert_array_equal(a[0][::-1],b[0])
        with self.assertRaises(AssertionError):
            decode(X,np.array([-1,1,2,3]),X)


if __name__=="__main__":
    unittest.main()
