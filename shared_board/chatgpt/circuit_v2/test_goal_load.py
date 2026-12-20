from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import torch
from goal_load import from_file,new,raw_weights
from book_train import weights,count,assign


class Load(unittest.TestCase):
    def test_loading(self):
        with TemporaryDirectory() as d:
            f=Path(d)/"local.f32"
            x=new(2)
            self.assertEqual(count(x),32884)
            weights(f,x)
            self.assertEqual(f.stat().st_size,131536)
            y=new(1).requires_grad_(False)
            self.assertEqual(count(y),0)
            with self.assertRaises(ValueError):
                assign(f,y)
            z=from_file(1,f,raw_weights(x))
            self.assertEqual(count(z),0)
            for a,b in zip(x.parameters(),z.parameters(),strict=True):
                self.assertTrue(torch.equal(a,b))
