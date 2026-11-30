use std::env;

fn main() {
    let dylib_path = env::var("ORT_DYLIB_PATH").unwrap_or_default();
    println!("ORT_DYLIB_PATH: {}", dylib_path);

    let env = ort::init_from(&dylib_path)
        .map_err(|e| format!("ORT dylib load from `{dylib_path}`: {e}"))
        .unwrap()
        .build()
        .map_err(|e| format!("ORT init from `{dylib_path}`: {e}"))
        .unwrap();
    println!("ORT initialized successfully!");
}
