# vie-core

Use `vie-core` to select a local speech engine from Rust. Enable the
`vieneu` feature for Turbo and Nano, `kokoro` for Kokoro, or `supertonic`
for Supertonic 3. The features export modules with the same names.

For a crates.io release, use Cargo to install the feature your project needs.

```sh
cargo add vie-core@0.1.0 --features kokoro
```

The integration guide explains model setup and native libraries, with code
examples for each engine and a Python example for the reader ABI.
[Integration guide](https://github.com/dhhieu113pro/vie/blob/main/docs/integrating.md)

Thank you to the Kokoro, VieNeu, and Supertonic teams and the maintainers of
the runtime and audio libraries used by Vie.
[Third-party credits and model terms](https://github.com/dhhieu113pro/vie/blob/main/NOTICE.md)
