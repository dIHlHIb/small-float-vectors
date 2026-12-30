"""Small regression cases independent of a bulk replay."""
import csv
from pathlib import Path
import unittest

from reference import FORMATS, MODES, convert, divide, fmin, multiply
from replay import Corpus


class Regressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = Corpus()

    def test_same_bits_different_underflow(self):
        for word, expected in ((0x3c6f,(7,3)),(0x3c70,(8,3)),(0x3c77,(8,3)),
                               (0x3c78,(8,1)),(0x3c80,(8,0))):
            for sign in (0,1):
                for mode in ("RNE","RMM"):
                    args = ("bf16", word+32768*sign,"fpnew_e4m3", mode)
                    self.assertEqual(self.c.lookup(*args),(expected[0]+128*sign,expected[1]))

    def test_outward_open_endpoint(self):
        for word, expected in ((0x3c60,(7,0)),(0x3c61,(8,3)),(0x3c70,(8,3)),
                               (0x3c71,(8,1)),(0x3c80,(8,0))):
            self.assertEqual(self.c.lookup("bf16",word,"fpnew_e4m3","RUP"),expected)
            self.assertEqual(self.c.lookup("bf16",word+32768,"fpnew_e4m3","RDN"),
                             (expected[0]+128,expected[1]))

    def test_edge_file(self):
        here = Path(__file__).parent
        with (here/"edge.csv").open() as f:
            edges = list(csv.DictReader(f))
        with (here/"counts.csv").open() as f:
            counts = list(csv.DictReader(f))
        cells = {(r["src"],r["dst"],r["policy"],m)
                 for r in counts for m in MODES if int(r[m])}
        self.assertEqual(len(counts),130)
        self.assertEqual(len(edges),len(cells))
        for r in edges:
            s,d,p,m = [r[k] for k in ("src","dst","policy","mode")]
            cells.remove((s,d,p,m))
            x,a,b,y,flags = [int(r[k+"_hex"],16) for k in ("word","sa","sb","result","flags")]
            self.assertEqual(convert(FORMATS[s],x,FORMATS[d],m,p,a,b),(y,flags))
            self.assertEqual(self.c.lookup(s,x,d,m,p,a,b),(y,flags))
            width = FORMATS[d].width
            self.assertEqual(y % (1<<(width-1)), 1<<FORMATS[d].m)
            self.assertEqual(flags,3)
        self.assertFalse(cells)

    def test_scale_and_poison(self):
        for a,b,want in ((0,254,(0,3)),(254,0,(123,5)),(255,0,(126,0)),
                         (0,255,(0,0)),(255,255,(0,0)),(0,0,(60,0))):
            self.assertEqual(self.c.lookup("mx_e5m2",60,"mx_e5m2","RNE","SAT",a,b),want)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.c.lookup("fp16",0,"bf16","RNE",src_scale=1)
        with self.assertRaises(ValueError):
            self.c.lookup("mx_e4m3",256,"fp16","RNE")
        with self.assertRaises(KeyError):
            self.c.lookup("fp32",0,"mx_e5m2","RNE",dst_scale=0)

    def test_special_arithmetic(self):
        h = FORMATS["fp16"]
        self.assertEqual(multiply(h,0,0x7c00),(0x7e00,16))
        self.assertEqual(divide(h,0x3c00,0x8000),(0xfc00,8))
        self.assertEqual(divide(h,0x7c00,0x8000),(0xfc00,0))
        self.assertEqual(fmin(h,0x7c01,0),(0,16))
        self.assertEqual(fmin(h,0x7c01,0,"xuantie_pre_f2p2"),(0x7e00,16))
