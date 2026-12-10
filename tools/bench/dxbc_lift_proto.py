"""Phase 1 go/no-go prototype: lift ONE LSFG 3.1 CNN shader (RT_RCDATA N of Lossless_ori.dll) from its
DXBC disassembly to plain HLSL, so it can be recompiled with D3DCOMPILE_OPTIMIZATION_LEVEL3 and timed
against the original (ls2_lsfg4_bench cnn ...). Not the Phase 1 lifter: it knows only the opcodes the
CNN shaders use and raises on anything else, so a wrong translation cannot pass silently.

Registers are typeless in DXBC, so they are uint4 here: float reads go through asfloat, float results
through asuint, and plain movs copy bits. (float4 registers broke the lift: integer thread ids moved
through a float register are denormals, and drivers flush them to 0.)
--m16 keeps the {min16f} hints (each annotated instruction computes in min16float); without it every
instruction is full fp32, which isolates the effect of the optimiser from that of precision.

Usage:  py tools/bench/dxbc_lift_proto.py <Lossless_ori.dll> <resource id> <out.hlsl> [--m16]
        py tools/bench/dxbc_lift_proto.py --selftest
"""
import ctypes as C
import re
import sys
from ctypes import wintypes as W

CH = "xyzw"


def disassemble(dll, rid):
    k32 = C.WinDLL("kernel32", use_last_error=True)
    k32.LoadLibraryExW.restype = W.HMODULE
    k32.LoadLibraryExW.argtypes = [W.LPCWSTR, W.HANDLE, W.DWORD]
    for f, r, a in (("FindResourceW", W.HANDLE, [W.HMODULE, C.c_void_p, C.c_void_p]), ("LoadResource", W.HANDLE, [W.HMODULE, W.HANDLE]),
                    ("LockResource", C.c_void_p, [W.HANDLE]), ("SizeofResource", W.DWORD, [W.HMODULE, W.HANDLE])):
        getattr(k32, f).restype, getattr(k32, f).argtypes = r, a
    mod = k32.LoadLibraryExW(dll, None, 0x2 | 0x20)
    h = k32.FindResourceW(mod, C.c_void_p(rid), C.c_void_p(10)) if mod else None
    if not h:
        raise SystemExit(f"RT_RCDATA {rid} not found in {dll}")
    data = C.string_at(k32.LockResource(k32.LoadResource(mod, h)), k32.SizeofResource(mod, h))
    blob = C.c_void_p()
    if C.WinDLL("d3dcompiler_47").D3DDisassemble(C.c_char_p(data), C.c_size_t(len(data)), 0, None, C.byref(blob)):
        raise SystemExit("D3DDisassemble failed")
    vt = C.cast(C.cast(blob, C.POINTER(C.c_void_p))[0], C.POINTER(C.c_void_p))
    text = C.string_at(C.CFUNCTYPE(C.c_void_p, C.c_void_p)(vt[3])(blob), C.CFUNCTYPE(C.c_size_t, C.c_void_p)(vt[4])(blob))
    C.CFUNCTYPE(C.c_ulong, C.c_void_p)(vt[2])(blob)
    return text.decode("ascii", "replace").replace("\x00", "")


def split_top(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += 1 if ch in "([" else (-1 if ch in ")]" else 0)
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return out + ([cur.strip()] if cur.strip() else [])


OPND = re.compile(r"^(?P<neg>-)?(?P<abs>\|)?(?P<base>l\([^)]*\)|cb\d+\[\d+\]|vThreadID|[rtsu]\d+)(?:\.(?P<swz>[xyzw]+))?\|?\s*(?:\{(?P<ann>[^}]*)\})?$")


class Lifter:
    def __init__(self, m16):
        self.m16 = m16

    def opnd(self, tok):
        m = OPND.match(tok.strip())
        if not m:
            raise ValueError(f"operand not supported: {tok!r}")
        return m

    def src(self, tok, mask, kind="f", m16=False):
        """Source restricted to the components the destination mask selects. kind: f float, i int, u uint."""
        m = self.opnd(tok)
        base, swz = m["base"], m["swz"] or "xyzw"
        sel = "".join(swz[CH.index(c)] if len(swz) == 4 else swz[0] for c in mask)
        n = len(mask)
        vec = n if n > 1 else ""
        if base.startswith("l("):
            vals = [v.strip() for v in base[2:-1].split(",")]
            picked = [vals[CH.index(c)] if len(vals) == 4 else vals[0] for c in mask]
            isint = all(re.fullmatch(r"-?\d+", v) for v in picked)
            if kind == "f":
                body = ", ".join(f"asfloat({int(v)})" if isint else v for v in picked)
            elif kind == "u":
                body = ", ".join(f"{int(v) & 0xFFFFFFFF}u" if re.fullmatch(r"-?\d+", v) else f"asuint({v}f)" for v in picked)
            else:
                body = ", ".join(v if re.fullmatch(r"-?\d+", v) else f"asint({v}f)" for v in picked)
            e = f"{dict(f='float', i='int', u='uint')[kind]}{vec}({body})"
        elif base == "vThreadID":
            e = {"f": f"asfloat(tid.{sel})", "i": f"int{vec}(tid.{sel})", "u": f"tid.{sel}"}[kind]
        else:
            e = f"{base}.{sel}" if base.startswith("r") else f"asuint({base}.{sel})"  # cb is float4
            e = {"f": f"asfloat({e})", "i": f"asint({e})", "u": e}[kind]
        if m["abs"]:
            e = f"abs({e})"
        if m["neg"]:
            e = f"(-{e})"
        if m16 and kind == "f":
            e = f"(min16float{vec})({e})"
        return e

    def dst(self, tok):
        m = self.opnd(tok)
        if not m["base"].startswith("r") or m["neg"] or m["abs"]:
            raise ValueError(f"destination not supported: {tok!r}")
        return m["base"], m["swz"] or "xyzw", (m["ann"] or "").startswith("min16f")

    def line(self, raw):
        s = raw.strip()
        if not s:
            return None
        head, _, rest = s.partition(" ")
        args = split_top(rest)
        op = re.sub(r"\(.*", "", head)
        sat = op.endswith("_sat")
        op = op[:-4] if sat else op
        if op.startswith("dcl_") or op == "cs_5_0":
            return None
        if op == "ret":
            return "return;"
        if op in ("if_z", "if_nz"):
            return f"if ({self.src(args[0], 'x', 'u')} {'==' if op == 'if_z' else '!='} 0u) {{"
        if op == "else":
            return "} else {"
        if op == "endif":
            return "}"
        if op == "imul" and args[0] == "null":  # low 32 bits of a signed multiply (high half discarded)
            reg, mask, _ = self.dst(args[1])
            return f"{reg}.{mask} = asuint({self.src(args[2], mask, 'i')} * {self.src(args[3], mask, 'i')});"
        if op == "store_uav_typed":
            return f"{self.opnd(args[0])['base']}[{self.src(args[1], 'xy', 'u')}] = {self.src(args[2], 'xyzw')};"
        reg, mask, ann = self.dst(args[0])
        m16 = self.m16 and ann
        n = len(mask)
        ft = f"float{n if n > 1 else ''}"
        if op == "mov" and not (m16 or sat or self.opnd(args[1])["neg"] or self.opnd(args[1])["abs"]):
            return f"{reg}.{mask} = {self.src(args[1], mask, 'u')};"  # typeless bit copy
        if op == "mov":
            e = self.src(args[1], mask, "f", m16)
        elif op in ("add", "mul", "div", "min", "max"):
            a, b = (self.src(x, mask, "f", m16) for x in args[1:3])
            e = {"add": f"({a} + {b})", "mul": f"({a} * {b})", "div": f"({a} / {b})", "min": f"min({a}, {b})", "max": f"max({a}, {b})"}[op]
        elif op == "mad":
            a, b, c = (self.src(x, mask, "f", m16) for x in args[1:4])
            e = f"mad({a}, {b}, {c})"
        elif op in ("dp2", "dp3", "dp4"):
            k = int(op[2])
            a, b = (self.src(x, CH[:k], "f", m16) for x in args[1:3])
            e = f"dot({a}, {b})"  # scalar result replicated into every written component
        elif op == "itof":
            e = f"{ft}({self.src(args[1], mask, 'i')})"
        elif op == "utof":
            e = f"{ft}({self.src(args[1], mask, 'u')})"
        elif op == "ine":
            return f"{reg}.{mask} = uint{n if n > 1 else ''}({self.src(args[1], mask, 'i')} != {self.src(args[2], mask, 'i')}) * 0xFFFFFFFFu;"
        elif op == "resinfo_indexable":
            if "_uint" in head or "(texture2d)" not in head:
                raise ValueError(f"resinfo form not supported: {s}")
            t = self.opnd(args[2])
            sel = "".join((t["swz"] or "xyzw")[CH.index(c)] for c in mask)
            return (f"{{ uint w_, h_, l_; {t['base']}.GetDimensions({self.src(args[1], 'x', 'u')}, w_, h_, l_); "
                    f"{reg}.{mask} = asuint(float4(w_, h_, 0, l_).{sel}); }}")
        elif op in ("sample_l_indexable", "sample_l_aoffimmi_indexable"):
            if "(texture2d)" not in head:
                raise ValueError(f"sample form not supported: {s}")
            off = re.search(r"aoffimmi_indexable\((-?\d+),(-?\d+),0\)", head)
            t = self.opnd(args[2])
            sel = "".join((t["swz"] or "xyzw")[CH.index(c)] for c in mask)
            o = f", int2({off[1]}, {off[2]})" if off else ""
            e = f"{t['base']}.SampleLevel({self.opnd(args[3])['base']}, {self.src(args[1], 'xy')}, {self.src(args[4], 'x')}{o}).{sel}"
        else:
            raise ValueError(f"opcode not supported: {op} in {s}")
        if sat:
            e = f"saturate({e})"
        return f"{reg}.{mask} = asuint(({ft})({e}));"

    def lift(self, asm):
        lines = [ln.split("//")[0].rstrip() for ln in asm.splitlines()]
        decl, tg, temps = [], None, 0
        for ln in lines:
            s = ln.strip()
            if s.startswith("dcl_constantbuffer"):
                m = re.search(r"CB(\d+)\[(\d+)\]", s)
                decl.append(f"cbuffer CB{m[1]} : register(b{m[1]}) {{ float4 cb{m[1]}[{m[2]}]; }};")
            elif s.startswith("dcl_sampler"):
                n = re.search(r"s(\d+)", s)[1]
                decl.append(f"SamplerState s{n} : register(s{n});")
            elif s.startswith("dcl_resource_texture2d (float,float,float,float)"):
                n = re.search(r" t(\d+)$", s)[1]
                decl.append(f"Texture2D<float4> t{n} : register(t{n});")
            elif s.startswith("dcl_uav_typed_texture2d (float,float,float,float)"):
                n = re.search(r" u(\d+)$", s)[1]
                decl.append(f"RWTexture2D<float4> u{n} : register(u{n});")
            elif s.startswith("dcl_thread_group"):
                tg = re.findall(r"\d+", s)
            elif s.startswith("dcl_temps"):
                temps = int(s.split()[1])
            elif s.startswith(("dcl_input vThreadID", "dcl_globalFlags", "cs_5_0")) or not s:
                pass
            elif s.startswith("dcl_"):
                raise ValueError(f"declaration not supported: {s}")
        body = [b for b in (self.line(ln) for ln in lines) if b]
        regs = "\n".join(f"    uint4 r{i} = 0;" for i in range(temps))
        return ("// Generated by tools/bench/dxbc_lift_proto.py (Phase 1 prototype). Do not edit.\n" + "\n".join(decl) +
                f"\n[numthreads({', '.join(tg)})]\nvoid main(uint3 tid : SV_DispatchThreadID)\n{{\n{regs}\n    "
                + "\n    ".join(body) + "\n}\n")


def selftest():
    asm = """cs_5_0
dcl_globalFlags refactoringAllowed | skipOptimization | enableMinimumPrecision
dcl_constantbuffer CB0[2], immediateIndexed
dcl_sampler s0, mode_default
dcl_resource_texture2d (float,float,float,float) t0
dcl_uav_typed_texture2d (float,float,float,float) u0
dcl_input vThreadID.xy
dcl_temps 3
dcl_thread_group 8, 8, 1
mov r0.xyzw, vThreadID.xyyy
resinfo_indexable(texture2d)(float,float,float,float) r1.xy, l(0), t0.xyzw
utof r1.zw, r0.xxxw
add r1.zw, r1.zzzw, l(0.000000, 0.000000, 0.500000, 0.500000)
div r1.xy, r1.zwzz, r1.xyxx
itof r1.z, l(0)
sample_l_aoffimmi_indexable(-1,0,0)(texture2d)(float,float,float,float) r2.xyzw, r1.xyxx, t0.zwxy, s0, r1.z
mul r2.xy {min16f}, r2.xyxx {min16f}, -|r2.zwzz| {min16f}
ine r1.x, l(0, 0, 0, 0), cb0[0].w
if_z r1.x
  max_sat r2.zw, r2.zzzw, l(0.000000, 0.000000, 0.250000, 0.750000)
endif
dp4 r2.w {min16f}, r2.xyzw {min16f}, l(0.1,0.2,0.3,0.4) {def32 as min16f}
store_uav_typed u0.xyzw, r0.xwww, r2.xyzw
ret
"""
    h = Lifter(True).lift(asm)
    for want in ("r0.xyzw = tid.xyyy;", "r1.zw = asuint((float2)(float2(r0.xw)));",
                 "t0.SampleLevel(s0, asfloat(r1.xy), asfloat(r1.z), int2(-1, 0)).zwxy", "(min16float2)((-abs(asfloat(r2.zw))))",
                 "if (r1.x == 0u) {", "saturate(max(asfloat(r2.zw), float2(0.250000, 0.750000)))",
                 "u0[r0.xw] = asfloat(r2.xyzw);", "r1.x = uint(int(0) != asint(asuint(cb0[0].w))) * 0xFFFFFFFFu;",
                 "[numthreads(8, 8, 1)]", "asuint(float4(w_, h_, 0, l_).xy)", "uint4 r2 = 0;"):
        assert want in h, (want, h)
    try:
        Lifter(False).line("frc r0.x, r1.x")
        raise AssertionError("unknown opcode must raise")
    except ValueError:
        pass
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    elif len(sys.argv) >= 4:
        text = Lifter("--m16" in sys.argv).lift(disassemble(sys.argv[1], int(sys.argv[2])))
        open(sys.argv[3], "w").write(text)
        print(f"wrote {sys.argv[3]} ({text.count(chr(10))} lines)")
    else:
        sys.exit(__doc__)
