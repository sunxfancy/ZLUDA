import concurrent.futures
import pathlib
import subprocess
import sys
import tempfile

root = pathlib.Path(sys.argv[1]).resolve()
zoc = root / "target/release/zoc"
cases = sorted((root / "ptx/src/test/spirv_run").glob("*.ptx"))
assert cases

def check(pair):
    arch, case = pair
    with tempfile.TemporaryDirectory() as out:
        p = subprocess.run([zoc, "--arch", arch, "--output-dir", out, case],
                           capture_output=True, timeout=60)
        if p.returncode or b"error:" in p.stderr:
            return case.name, p.stderr.decode(errors="replace")[-180:]
        base = pathlib.Path(out) / case.stem
        asm = base.with_suffix(".asm").read_text()
        if "--mfma" in sys.argv and case.stem == "mma_m16n8k16_f32_f16_f16_f32":
            expected = 0 if arch == "gfx1201" else 2
            if asm.count("v_mfma_f32_16x16x16_f16") != expected:
                return case.name, "unexpected native MFMA count"
        wave = 64 if arch.startswith(("gfx942", "gfx950")) else 32
        if (f".wavefront_size: {wave}" not in asm or arch not in asm
                or not base.with_suffix(".elf").read_bytes().startswith(b"\x7fELF")):
            return case.name, "unexpected metadata or ELF"

failed = False
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    for arch in ("gfx942:sramecc+:xnack-", "gfx950:sramecc+:xnack-", "gfx1201"):
        errors = [e for e in pool.map(check, [(arch,c) for c in cases]) if e]
        print(arch, len(cases)-len(errors), "/", len(cases))
        for error in errors:
            print(*error)
        for case, diagnostic in errors:
            expected = {"extern_func.ptx": "undefined hidden symbol: foobar",
                        "func_ptr.ptx": "TranslateError::Todo"}
            if case not in expected or expected[case] not in diagnostic:
                failed = True
if "--mfma" in sys.argv:
    from mma_cases import FORMATS, kernel
    with tempfile.TemporaryDirectory() as tmp:
        for arch in ("gfx942", "gfx950"):
            for (x, y), opcode in FORMATS.items():
                path = pathlib.Path(tmp) / f"{arch}_{x}_{y}.ptx"
                path.write_bytes(kernel(x, y))
                p = subprocess.run([zoc, "--arch", arch, "--output-dir", tmp, path],
                                   capture_output=True, timeout=60, check=True)
                asm = path.with_suffix(".asm").read_text()
                if (asm.count("v_mfma_" + opcode + " ") != 2 or b"error:" in p.stderr
                        or not path.with_suffix(".elf").read_bytes().startswith(b"\x7fELF")):
                    raise AssertionError((arch, x, y, p.stderr))
                print("PASS", arch, opcode)
sys.exit(failed)
