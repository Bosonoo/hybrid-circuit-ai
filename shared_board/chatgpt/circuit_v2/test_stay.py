"""Long gap controls with a tiny teaching set. No trained weights needed."""
import unittest
import torch
if __package__:
    from . import stay_run as s
else:
    import stay_run as s


class Stay(unittest.TestCase):
    def test_measurement(self):
        torch.set_num_threads(1)
        torch.manual_seed(57)
        x,y,z=s.worlds(4,8)
        self.assertEqual(tuple(z.shape),(4,8,3,14,10))
        self.assertTrue(torch.equal(y,s.worlds(4,8)[1]))
        for form in ("PD4","GP4"):
            net=s.Routed(form)
            with torch.inference_mode():
                a=s.measure(net,x,y,z[:,:,0],"deny",False)
                b=s.measure(net,x,y,z[:,:,0],"deny",True)
                self.assertEqual(len(a),3)
                self.assertEqual(a[0]["exact_all"],4)
                self.assertEqual(a[2]["positive"],64)
                self.assertLessEqual(b[2]["positive"],64)
                net.address.bias[-2:].fill_(-4)
                c=s.measure(net,x,y,z[:,:,1],"imagine",True)
                self.assertEqual(c[-1]["positive"],0)
                self.assertEqual(c[-1]["exact_all"],4)
                self.assertEqual(c[-1]["before"],c[-1]["final"])
                self.assertFalse(net.address._forward_hooks)
