use std::path::PathBuf;
use std::process::Command;
fn main() {
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let object = out.join("callback.o");
    let archive = out.join("libfuse_spike_callback.a");
    let source = PathBuf::from("../adapter/callback.c");
    assert!(
        Command::new("cc")
            .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-c"])
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .status()
            .expect("C compiler")
            .success()
    );
    assert!(
        Command::new("ar")
            .arg("crs")
            .arg(&archive)
            .arg(&object)
            .status()
            .expect("archiver")
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=fuse_spike_callback");
    println!("cargo:rerun-if-changed=../adapter/callback.c");
    println!("cargo:rerun-if-changed=../adapter/bridge.h");
}
