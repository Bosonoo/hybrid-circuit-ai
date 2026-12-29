"""Offline lab checks. No weights, keystrokes, window, capture or experiment files."""
from pathlib import Path
import sys,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import companion_room as room
import intermission_cases as order


class Visits(unittest.TestCase):
    def test_editable(self):
        for i in (1,2,3):
            visits=room.episodes(i,room.coupled)
            self.assertEqual(len(visits),444)
            self.assertEqual(len({v["name"]for v in visits}),444)
            self.assertEqual(visits,room.episodes(i,room.front))
            self.assertEqual(visits,room.episodes(i,room.forward))
            self.assertEqual({v["turns"]for v in visits},
                             {v["turns"]for v in room.episodes(i,room.pilot)})
            old=order.deck(i)
            for x,n,j in zip(visits[396:],order.MIXED,order.SWAPPED,strict=True):
                self.assertEqual(order.opposite(old[j]),old[n])
                self.assertEqual(x["turns"],tuple(old[j]["turns"]))
                self.assertNotEqual(x["turns"],tuple(old[n]["turns"]))
                self.assertCountEqual(x["turns"],old[n]["turns"])

    def test_same_sight(self):
        for k in range(20):
            timing=room.schedule(room.coupled,k)
            self.assertEqual(timing,room.schedule(room.front,k))
            self.assertEqual(timing,room.schedule(room.forward,k))
            self.assertEqual(timing["phrase"],"")
            self.assertFalse(timing["cancel"])
        for course in room.AVAILABLE.values():
            for _,words,s in room.opening(1,course)["turns"]:
                self.assertEqual(words,room.line(words))

    def test_incomplete_is_closed(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory()as home:
            base=Path(home)
            with patch.object(room,"receipt",return_value=({},None))as prior,\
                 patch.object(room.coupled,"folder",return_value=base),\
                 patch.object(room.coupled,"restored")as restore:
                # The real outer call invokes the stub only for Mixed.
                for i in range(12):
                    (base/f"desk_{i}.json").touch()
                    if i!=7:(base/f"restore_{i}.json").touch()
                with self.assertRaisesRegex(RuntimeError,"twelve"):
                    _receipt(base,1,room.coupled)
                prior.assert_called_once_with(base,1,room.front)
                restore.assert_not_called()


_receipt=room.receipt
if __name__=="__main__":
    unittest.main()
