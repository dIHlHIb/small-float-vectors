import unittest
from fractions import Fraction

from reference import (FORMATS, MODES, NX, UF, NV, OF, convert, decode,
                       dequantize_block, dot, expanding_dot, mx_dot, quantize_block)

H, B, S = (FORMATS[k] for k in ("fp16", "bf16", "fp32"))
E5, E4 = (FORMATS[k] for k in ("fpnew_e5m2", "fpnew_e4m3"))
M5, M4, M32, M23, M21, I8 = (FORMATS[k] for k in (
    "mx_e5m2", "mx_e4m3", "mx_e3m2", "mx_e2m3", "mx_e2m1", "mx_int8"))


def rational(x):
    assert x.kind == "finite"
    return (-x.n if x.negative else x.n) * Fraction(2) ** x.power


class EncodingTests(unittest.TestCase):
    def test_table_endpoints(self):
        rows = [(M5,0x7b,57344, Fraction(1,65536)), (M4,0x7e,448,Fraction(1,512)),
                (M32,31,28,Fraction(1,16)), (M23,31,Fraction(15,2),Fraction(1,8)),
                (M21,7,6,Fraction(1,2)), (E4,0x77,240,Fraction(1,512))]
        for fmt,top,largest,smallest in rows:
            sign = 1 << (fmt.width-1)
            for neg in (0,1):
                s = -1 if neg else 1
                self.assertEqual(rational(decode(fmt,neg*sign | top)),s*largest)
                self.assertEqual(rational(decode(fmt,neg*sign | 1)),s*smallest)
                self.assertEqual(decode(fmt,neg*sign).negative,bool(neg))

    def test_fp8_special_layouts(self):
        for s in (0,0x80):
            self.assertEqual(decode(E4,s|0x78).kind,"inf")
            self.assertEqual(rational(decode(M4,s|0x78)), -256 if s else 256)
            self.assertEqual(decode(M4,s|0x7f).kind,"qnan")
            self.assertEqual(decode(M5,s|0x7d).kind,"snan")
            self.assertEqual(decode(E5,s|0x7f).kind,"qnan")

    def test_fixed_point_all_codes(self):
        for i in range(-128,128):
            self.assertEqual(rational(decode(I8,i&255)),Fraction(i,64))
        self.assertEqual(convert(S,0xc0000000,I8),(128,0))
        self.assertEqual(convert(S,0x40000000,I8),(127,NV))
        self.assertEqual(convert(I8,0x40,S),(0x3f800000,0))
        self.assertEqual(convert(I8,0,H,src_scale=0x8f),(0,0))

    def test_invalid_controls(self):
        for op in (lambda:convert(H,1<<16,B), lambda:convert(E4,-1,H),
                   lambda:convert(H,0,B,"DYN"),lambda:convert(S,0,M21,policy="OVF"),
                   lambda:convert(H,0,M4,src_scale=254),lambda:convert(H,0,M4,dst_scale=256),
                   lambda:convert(M4,0,H,src_scale=-1),lambda:dot(H,[],H,[],S,0),
                   lambda:dot(H,[1],H,[1,2],S,0),lambda:mx_dot(M4,[0],127,M4,[0],127,S,0),
                   lambda:quantize_block(S,[0]*31,M21),lambda:dequantize_block(M5,1,[0]*33,S)):
            with self.assertRaises(ValueError):
                op()


class ConversionTests(unittest.TestCase):
    def test_half_and_bfloat_lane_values(self):
        for a,b in [(0x3c00,0x3f80),(0xbc00,0xbf80),(0x8000,0x8000),(1,0x3380)]:
            for m in MODES:
                self.assertEqual(convert(H,a,B,m),(b,0))
                self.assertEqual(convert(B,b,H,m),(a,0))

    def test_redmule_export_midpoint(self):
        self.assertEqual(convert(H,0x3780,E5),(0x38,NX))
        self.assertEqual(convert(H,0x3780,E5,"RTZ"),(0x37,NX))
        self.assertEqual(dot(E5,[0x39],E5,[0x3a],E5,0),(0x38,NX))

    def test_midpoints_in_all_modes(self):
        # All adjacent positive E2M1 endpoints and an out-of-range successor.
        grid = [Fraction(k,2) for k in (0,1,2,3,4,6,8,12,16)]
        for i,(a,b) in enumerate(zip(grid,grid[1:])):
            midpoint = (a+b)/2
            # FP32 magnitude from integers on the quarter grid, independent of convert.
            n = int(midpoint*4)
            l = n.bit_length()-1
            word = ((127+l-2)<<23) | ((n-(1<<l))<<(23-l))
            for neg in (False,True):
                for m in MODES:
                    up = {"RNE":bool(i&1),"RTZ":False,"RDN":neg,"RUP":not neg,
                          "RMM":True,"ROD":not(i&1)}[m]
                    output,flags = convert(S,word | (int(neg)<<31),M21,m)
                    self.assertEqual(output,(int(neg)<<3) | min(7,i+up))
                    self.assertTrue(flags & NX)
                    self.assertEqual(bool(flags & OF), i+up==8)

    def test_overflow_after_precision_rounding(self):
        for p,top in (("SAT",0x7b),("OVF",0x7c)):
            self.assertEqual(convert(S,0x47700000,M5,"RNE",p),(top,OF|NX))
            self.assertEqual(convert(S,0x47700000,M5,"RTZ",p),(0x7b,NX))
        self.assertEqual(convert(S,0x47800000,M5,"RTZ","OVF"),(0x7c,OF|NX))
        self.assertEqual(convert(S,0x47800000,E5,"RTZ"),(0x7b,OF|NX))
        self.assertEqual(convert(S,0x43e80000,M4,"RNE","OVF"),(0x7e,NX))
        self.assertEqual(convert(S,0xc3e80000,M4,"RMM","OVF"),(0x7f,OF|NX))
        self.assertEqual(convert(S,0x40e00000,M21),(7,OF|NX))

    def test_tininess_uses_unbounded_exponent(self):
        rows = [(0x387fc000,0x3ff,0), (0x387fdfff,0x3ff,UF|NX),
                (0x387fe000,0x400,UF|NX),(0x387fefff,0x400,UF|NX),
                (0x387ff000,0x400,NX),(0x38800000,0x400,0)]
        for w,out,flags in rows:
            for s in (0,1):
                self.assertEqual(convert(S,w | s<<31,H),(out | s<<15,flags))
        self.assertEqual(convert(S,0x3f400000,M21),(2,UF|NX))
        self.assertEqual(convert(S,0x80000001,H,"RUP"),(0x8000,UF|NX))
        self.assertEqual(convert(S,0x80000001,H,"RDN"),(0x8001,UF|NX))

    def test_special_flags_and_scale_poison(self):
        for m in MODES:
            self.assertEqual(convert(M5,0xfc,S,m,src_scale=0),(0xff800000,0))
            self.assertEqual(convert(S,0xff800000,M5,m,"SAT"),(0xfb,0))
            self.assertEqual(convert(S,0xff800000,M4,m,"OVF"),(0x7f,0))
            self.assertEqual(convert(H,0xfd00,B,m),(0x7fc0,NV))
            self.assertEqual(convert(H,0xfe01,B,m),(0x7fc0,0))
            self.assertEqual(convert(H,0xfe01,M32,m),(31,NV))
            self.assertEqual(convert(M5,0x7d,H,m,src_scale=255),(0x7e00,0))
            self.assertEqual(convert(M5,0x7d,M21,m,dst_scale=255),(0,0))
            self.assertEqual(convert(M5,0x7d,M21,m,src_scale=255),(7,NV))

    def test_finite_scale_endpoints(self):
        self.assertEqual(convert(M5,0x3c,S,src_scale=0),(0x00400000,0))
        self.assertEqual(convert(M5,0x3c,S,src_scale=254),(0x7f000000,0))
        self.assertEqual(convert(M5,0x3c,M5,src_scale=254,dst_scale=254),(0x3c,0))
        self.assertEqual(convert(M5,0x7b,M5,src_scale=254,dst_scale=0),(0x7b,OF|NX))
        self.assertEqual(convert(M5,0x80,H,src_scale=254),(0x8000,0))

    def test_block_quantization(self):
        words = [0x3f800000,0xbf000000,0x80000000]+[0]*29
        scale, elems = quantize_block(S,words,M21)
        self.assertEqual(scale,125)
        self.assertEqual(elems[:3],[(6,0),(12,0),(8,0)])
        self.assertEqual(dequantize_block(M21,scale,[x.bits for x in elems],S),
                         [(w,0) for w in words])
        self.assertEqual(quantize_block(S,[0]*32,M5),(0,[(0,0)]*32))
        self.assertEqual(quantize_block(S,[0x7f800001]+[0]*31,I8),(255,[(0,0)]*32))
        self.assertEqual(quantize_block(S,[0x3f800000]*32,I8),(127,[(64,0)]*32))
        self.assertEqual(quantize_block(S,[1]*32,M5)[0],0)
        self.assertEqual(quantize_block(S,[0x7f7fffff]*32,I8)[0],254)


class FusedTests(unittest.TestCase):
    def test_expanding_dot_normal_witnesses(self):
        rows = [(B,0x0754,0x23e2,0x8002,0x52b1,S,0x84800004,0x90b10001),
                (E5,0xf5,1,0x15,1,H,0x07ff,0xb500),
                (E5,0x81,0xd8,0x9d,1,B,0xb67a,0x3b00)]
        for src,a,b,c,d,dst,e,out in rows:
            self.assertEqual(expanding_dot(src,a,b,c,d,dst,e),(out,NX))

    def test_cancellation_retains_tiny_product(self):
        self.assertEqual(expanding_dot(B,0x3f80,0x3f80,1,1,S,0xbf800000,"RUP"),(1,UF|NX))
        self.assertEqual(expanding_dot(B,0x3f80,0x3f80,1,1,S,0xbf800000,"RNE"),(0,UF|NX))
        self.assertEqual(dot(S,[1],S,[1],S,0x80000000),(0,UF|NX))

    def test_zero_sign_and_special_products(self):
        for m in MODES:
            self.assertEqual(dot(H,[0x8000],H,[0x3c00],H,0x8000,m),(0x8000,0))
            self.assertEqual(dot(H,[0],H,[0x3c00],H,0x8000,m),(0x8000 if m=="RDN" else 0,0))
            self.assertEqual(dot(H,[0xbc00],H,[0x3c00],H,0x3c00,m),(0x8000 if m=="RDN" else 0,0))
        self.assertEqual(dot(H,[0],H,[0x7c00],H,0x7e00),(0x7e00,NV))
        self.assertEqual(dot(H,[0x3c00],H,[0x7c00],H,0xfc00),(0x7e00,NV))
        self.assertEqual(dot(M5,[0x7d],M5,[0x7c],H,0,scale_a=255),(0x7e00,0))
        self.assertEqual(dot(M5,[0x7d],M5,[0x7c],H,0),(0x7e00,NV))

    def test_mx_accumulator_bypass(self):
        def lanes(h):
            data = list(bytes.fromhex(h))
            return data + [0]*(32-len(data))
        self.assertEqual(mx_dot(M5,lanes("8def376d30993f18"),0x7d,
                                M5,lanes("96b929d05e45ee3d"),0x80,
                                S,0x606704d2,"RTZ"),(0x606704d1,NX))
        self.assertEqual(mx_dot(M5,lanes("6730366c1ff61014"),0x06,
                                M5,lanes("a5231fde6659aa09"),0x3a,
                                S,0x007be35d),(0x007be35d,UF|NX))
        self.assertEqual(mx_dot(I8,lanes("40"),127,I8,lanes("40"),127,S,0),(0x3f800000,0))
        self.assertEqual(mx_dot(M5,lanes("3c"),254,M5,lanes("3c"),254,B,0,"RTZ"),(0x7f7f,OF|NX))


if __name__ == "__main__":
    unittest.main()
