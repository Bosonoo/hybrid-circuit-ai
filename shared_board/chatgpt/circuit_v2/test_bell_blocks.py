import unittest
import torch
from bell_blocks import Layout,structure
from bell_proof import match
from contract import rest


class TestTransfer(unittest.TestCase):
    def test_exact_values_shapes_and_nonalias(self):
        pos=torch.arange(16.).reshape(2,8)[:,1:3]
        body=rest(pos)
        z=torch.tensor([-0.,1.,-1.])
        v=(None,body,(pos,pos.T),z,torch.ones(2,dtype=torch.long),False==z,torch.tensor(.25),z[:0])
        shape=Layout(v)
        q=shape.pack(v)
        u=shape.unpack(q)
        self.assertIsNone(u[0])
        self.assertIs(type(u[1]),type(body))
        self.assertTrue(torch.equal(u[1].cursor,pos))
        self.assertTrue(u[3][0].signbit())
        self.assertTrue(torch.equal(u[2][1],pos.T))
        self.assertEqual(u[5].dtype,torch.bool)
        self.assertEqual(u[4].dtype,torch.long)
        self.assertEqual(u[-1].shape,(0,))
        self.assertEqual(u[-2].shape,())
        u[1].cursor.fill_(10.)
        self.assertTrue(torch.equal(u[2][0],pos))
        self.assertFalse(torch.equal(u[1].cursor,pos))
        self.assertTrue(torch.equal(u[1].cursor,shape.unpack(q)[1].cursor))

    def test_no_reinterpretation(self):
        x=torch.ones(2,dtype=torch.int64)
        a=Layout((x,))
        with self.assertRaises(ValueError):
            a.pack((x.float(),))
        with self.assertRaises(ValueError):
            a.pack((x.view(1,2),))
        with self.assertRaises(TypeError):
            structure((1,x),str)
        self.assertEqual(match(dict(seconds=1,rows=[1]),dict(seconds=2,rows=[2])),["rows"])
