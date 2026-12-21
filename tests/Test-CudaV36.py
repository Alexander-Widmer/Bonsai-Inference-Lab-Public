"""CPU-only checks. Pass a pristine pinned llama.cpp directory to check both blobs."""
from collections import Counter
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

v = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/Experiment-CudaV36.py"))
source = Path(sys.argv.pop(1)) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else None


class Prefix3(unittest.TestCase):
    def test_schedule(self):
        plan = v["plan"]()
        comparison = plan["comparison"]
        self.assertIn((67, 3, 17408), v["b"].PLAIN)
        self.assertIn((3, 17408, 5120), v["b"].GATES)
        self.assertEqual(comparison["power_limit_w"], 100)
        self.assertEqual(comparison["reference_session"], "2026-12-18_12-21-36")
        counts = Counter((entry["runtime"], workload) for entry in comparison["schedule"]
                         for workload in entry["workloads"])
        self.assertEqual(counts, {(runtime, task): 4 for runtime in ("reference", v["VARIANT"])
                                  for task in ("short", "long", "vision")})
        self.assertFalse(v["plan"](build_only=True)["comparison"])
        self.assertEqual(v["plan"](runs=2)["comparison"]["schema"], 36)

    @unittest.skipUnless(source, "supply pristine upstream root")
    def test_sources(self):
        for name, digest in v["PATCHED"].items():
            data = (source / name).read_bytes()
            patched = v["patch_file"](name, data)
            self.assertEqual(v["build"].git_blob(patched), digest)
            with self.assertRaises(ValueError):
                v["patch_file"](name, patched)
            if name == v["HEADER"]:
                gate = v["v14"].patch_file("gate34", name, data)
                for old, new in reversed(v["EDITS"]):
                    self.assertEqual(patched.count(new), 1)
                    patched = patched.replace(new, old, 1)
                self.assertEqual(patched, gate)

    @unittest.skipUnless(source and shutil.which("g++"), "requires upstream source and g++")
    def test_block_dot(self):
        h = v["HEADER"]
        raw = (source / h).read_bytes()

        def extract(blob):
            start = blob.index(b"static __device__ __forceinline__ uint32_t ptq1_0_trit_step")
            end = blob.index(b"\n}", blob.index(b"void ptq1_0_pt_block_dot", start))
            return blob[start:end+2].decode()

        # Compile both actual dot routines with CPU substitutes for CUDA intrinsics.
        # Use signed fixed-point scales to exercise the fold order without GPU halfs.
        code = """
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cassert>
#include <random>
#define __device__
#define __forceinline__ inline
struct int4 { uint32_t w[4]; };
using half2 = uint32_t;
struct block_ptq1_0 { uint8_t qs[24], qh[2]; float d; };
float __low2float(half2 x) { return int16_t(x) / 256.f; }
int __high2half(half2 x) { return x >> 16; }
int __half_as_short(int x) { return int16_t(x); }
float __fmaf_rn(float a,float b,float c) { return std::fma(a,b,c); }
float __fmul_rn(float a,float b) { return a*b; }
uint32_t int4_at(int4 a,int i) { return a.w[i]; }
uint32_t get_int_b4(const uint8_t *p,int i) {
    uint32_t x; std::memcpy(&x,p+4*i,4); return x;
}
uint32_t __byte_perm(uint32_t a,uint32_t b,unsigned s) {
    uint64_t x = a | (uint64_t(b)<<32);
    uint32_t out = 0;
    for(int i=0;i<4;i++,s>>=4) out |= uint32_t((x>>(8*(s&7)))&255)<<(8*i);
    return out;
}
int ggml_cuda_dp4a_us(uint32_t q,uint32_t a,int sum) {
    for(int i=0;i<4;i++,q>>=8,a>>=8) sum += int(q&255)*int8_t(a);
    return sum;
}
"""
        code += "namespace ref {\n" + extract(v["v14"].patch_file("gate34", h, raw)) + "\n}\n"
        code += extract(v["patch_file"](h, raw))
        code += """
template<int C,int R> void check() {
    std::mt19937 rng(35);
    for(int t=0;t<2048;t++) {
        block_ptq1_0 weights[R];
        const block_ptq1_0 *b[R];
        for(int i=0;i<R;i++) {
            b[i]=&weights[i];
            for(auto &x:weights[i].qs) x=rng();
            for(auto &x:weights[i].qh) x=rng();
            weights[i].d=(i+1)*0.125f;
        }
        int4 planes[C][9]{};
        const char *y[C];
        for(int j=0;j<C;j++) {
            y[j]=(const char *)planes[j];
            for(int k=0;k<4;k++) {
                int sum=0;
                for(int z=0;z<32;z++) {
                    int a=t==0 ? -128 : t==1 ? 127 : t==2 ? 0 : int8_t(rng());
                    sum+=a;
                    planes[j][2*k+z/16].w[(z/4)%4] |= uint32_t(uint8_t(a))<<(8*(z%4));
                }
                planes[j][8].w[k]=(uint32_t(sum)<<16) | (rng()&65535);
            }
        }
        float old[C][R], now[C][R];
        ref::ptq1_0_pt_block_dot<C,R>(b,y,0,1,old);
        ptq1_0_pt_block_dot<C,R>(b,y,0,1,now);
        assert(std::memcmp(old,now,sizeof(old))==0);
    }
}
int main() {
    for (unsigned i=0; i<65536; ++i) {
        uint32_t word = i | ((i*40503u+17u)<<16);
        uint32_t lo=__byte_perm(word,0,0x4140), hi=__byte_perm(word,0,0x4342);
        uint32_t a=lo, b=hi, prior=0;
        for(int t=0;t<5;++t) {
            assert(ptq1_0_prefix_digit(lo,hi,prior,t)==ref::ptq1_0_trit_step(a,b));
        }
    }
    check<3,2>(); check<3,4>(); check<4,2>(); check<4,4>(); }
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check.exe"
            subprocess.run(["g++", "-std=c++17", "-O2", "-fno-strict-aliasing",
                            "-x", "c++", "-", "-o", exe], text=True, input=code, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
