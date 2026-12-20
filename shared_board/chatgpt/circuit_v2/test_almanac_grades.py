"""An answer can be correct on a misread instruction."""
import unittest
import numpy as np
from almanac_scores import grade


class Counts(unittest.TestCase):
    def test_clean_and_raw(self):
        truth=np.zeros((48,6,6),dtype=np.int64)
        truth[:,:,2:]=-1
        read=np.ones((48,7),dtype=bool)
        read[35,0]=False
        z,parts=grade(truth,truth,read)
        self.assertEqual(z["output_only"],48)
        self.assertEqual(z["all_six"],47)
        self.assertEqual(z["pairs"],23)
        self.assertFalse(parts[35].any())
        self.assertFalse(np.any((parts.sum(1)==6)&~read.all(1)))


if __name__=="__main__":
    unittest.main()
