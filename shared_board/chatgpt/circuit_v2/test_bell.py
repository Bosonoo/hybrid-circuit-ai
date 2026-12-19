import unittest
import torch
import bell as b
import bell_world as w
import contract as io
import tempo
import tempo_ready as r
import world


class Wires(unittest.TestCase):
    def test_lights(self):
        for j in range(4):
            panel=w.deck(j)
            self.assertEqual(int((panel.onset[:,0]>panel.onset[:,1]).sum()),16)
            self.assertEqual(len({w.labels(panel,i,"pair")["i"] for i in range(32)}),32)
            body=io.rest(panel.scene.start)
            for k in range(17):
                y=w.frame(panel,k,body,"pair")
                currents,active=b.lamp(y)
                self.assertTrue(bool(active.all()))
                self.assertTrue(torch.equal(currents[:,[1,3]].bool(),panel.onset==k))
                wanted=(210+6*panel.brightness.float()-1000.)/800.
                torch.testing.assert_close(currents[:,[2,4]],wanted*(panel.onset==k),rtol=0.,atol=1.e-6)
                self.assertTrue(torch.equal(currents[:,5].bool(),panel.flashes[:,k]))
                mask=w.frame(panel,k,body,"impostor")
                self.assertTrue(b.lamp(mask)[0][:,1:6].eq(0).all())
                original=world.picture(panel.scene,torch.full_like(panel.scene.kind,k),body)
                self.assertTrue(torch.equal(w.frame(panel,k,body,"plain").pixels,original.pixels))
                stale=y._replace(fresh=torch.zeros_like(y.fresh))
                self.assertTrue(b.lamp(stale)[0][:,1:6].eq(0).all())

    def test_tick_matches(self):
        g=torch.Generator().manual_seed(9)
        x=torch.rand(7,1,8,generator=g)
        start=torch.rand(7,24,generator=g)
        high=torch.rand(7,2,generator=g)>.5
        for kind in b.CHOICES:
            ref=r.Alert(tempo.Bank(kind,3))
            ref.learned.copy_(torch.randn(25,2,generator=g))
            ref.bank.readout.copy_(torch.randn(25,6,generator=g))
            values,actions,after=ref(x,r.Activity(start,high))
            got,record=b.update(torch.cat((start,high.float()),1),x[:,0],
                        torch.ones(len(x),dtype=torch.bool),ref.bank.projection,ref.bank.rate,
                        ref.bank.readout,ref.learned,kind)
            self.assertTrue(torch.equal(got,torch.cat((after.charge,after.high.float()),1)))
            self.assertTrue(torch.equal(actions[:,0],record.requested))
            self.assertTrue(torch.equal(values[:,0],record.values))
