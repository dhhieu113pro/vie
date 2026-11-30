fn main() {
    println!("cargo:rerun-if-env-changed=SEA_G2P_IOS_LIB_DIR");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("ios") {
        if let Some(directory) = std::env::var_os("SEA_G2P_IOS_LIB_DIR") {
            println!(
                "cargo:rustc-link-search=native={}",
                directory.to_string_lossy()
            );
        }
    }
}
