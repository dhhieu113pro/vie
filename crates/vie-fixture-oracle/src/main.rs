use std::ffi::OsStr;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "Usage: vie-fixture-oracle check | export <output.ipynb>";

fn run(args: &[std::ffi::OsString]) -> Result<(), String> {
    match args {
        [command] if command == OsStr::new("--help") || command == OsStr::new("-h") => {
            println!("{USAGE}");
        }
        [command] if command == OsStr::new("check") => {
            vie_fixture_oracle::check()?;
            println!("Validated the independent upstream fixture notebook.");
        }
        [command, path] if command == OsStr::new("export") => {
            vie_fixture_oracle::write_notebook(Path::new(path))?;
            println!("Exported {}", Path::new(path).display());
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("vie-fixture-oracle: {error}");
            ExitCode::FAILURE
        }
    }
}
