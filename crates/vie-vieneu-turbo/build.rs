// knf-rs-sys 0.3.2 compiles bundled C++ (kaldi-native-fbank) but does not link
// the C++ runtime itself. Termux/Android needs -lc++_shared on every final link
// (cargo's `cc` driver lacks clang++'s implicit -lc++_shared; there is no libc++.so).
// Desktop Linux and Windows link the C++ runtime themselves; `c++_shared`
// exists only on Android (where Termux needs it explicitly).
fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "android" {

        println!("cargo:rustc-link-lib=dylib=c++_shared");
    }
}
