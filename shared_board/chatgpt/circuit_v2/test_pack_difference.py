import json
import unittest
import pack_difference as d


class Transport(unittest.TestCase):
    def test_blocks_include_shrink(self):
        for new in (b"",b"123",b"abcdef"*8000):
            for original in (b"",new,new*2,b"xyz"*1000):
                self.assertEqual(new,d.apply(original,len(new),d.blocks(new,original)))

    def test_wrong_reference_or_hash(self):
        data=b"x"*5000
        with self.assertRaises(ValueError):
            d.verify(d.apply(bytes(len(data)),len(data),d.blocks(data,data)),d.stamp(data))
        with self.assertRaises(ValueError):
            d.apply(data,len(data),[(3,"")])

    def test_reject_cross_boundary(self):
        raw=json.dumps(dict(model="greet",seeds=[1,2,3],files={"data/../bad":"a"*64})).encode()
        with self.assertRaises(ValueError):
            d.manifest(raw,d.stamp(raw))
