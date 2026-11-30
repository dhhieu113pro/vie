# Cargo and Rust names

Use the Cargo package identifier for every Rust library. Cargo converts
hyphens to underscores. Use the package and Rust crate name `vieffi` for
the native reader library, yielding `libvieffi.so`, `libvieffi.dylib`,
`libvieffi.a`, or `vieffi.dll`, depending on the target. The C ABI uses
the existing `vieneu_reader_*` function names.
