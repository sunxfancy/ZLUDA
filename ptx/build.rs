use std::fs::File;
use std::io::Read;

fn main() {
    #[cfg(feature = "cdna")]
    {
        println!("cargo:rerun-if-changed=lib/zluda_ptx_impl.cpp");
        println!("cargo:rerun-if-changed=lib/cdna.sh");
        println!("cargo:rerun-if-env-changed=ROCM_PATH");
        println!("cargo:rerun-if-env-changed=LLVM_BIN");
        println!("cargo:rerun-if-env-changed=OCML_BC");
        println!("cargo:rerun-if-changed=lib/wave64.h");
        println!("cargo:rerun-if-changed=lib/cdna_mfma.h");
        assert!(std::process::Command::new("bash")
            .arg("lib/cdna.sh")
            .status()
            .expect("running cdna helper build")
            .success());
    }
    let bc_path = "lib/zluda_ptx_impl.bc";
    let bc_constrained_path = "lib/zluda_ptx_impl_constrained.bc";
    println!("cargo:rerun-if-changed={}", bc_path);
    println!("cargo:rerun-if-changed={}", bc_constrained_path);
    check_lfs_file(bc_path);
    check_lfs_file(bc_constrained_path);
}

fn check_lfs_file(bc_path: &str) {
    let mut magic = [0u8; 2];
    File::open(bc_path)
        .unwrap_or_else(|e| panic!("Failed to open {}: {}", bc_path, e))
        .read_exact(&mut magic)
        .unwrap_or_else(|e| panic!("Failed to read {}: {}", bc_path, e));
    assert!(
        &magic == b"BC",
        "{} is a git lfs stub and not the actual file. Run `git lfs pull` to fetch it",
        bc_path
    );
}
