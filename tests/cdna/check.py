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
sys.exit(failed)
