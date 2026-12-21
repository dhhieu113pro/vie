//! Inspect and export the upstream Colab oracle, without running Python locally.

use serde_json::Value;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

const NOTEBOOK: &str = include_str!("../../../tools/fixtures_colab.ipynb");
const INVENTORY: &str = include_str!("../../../INVENTORY.md");
const SDK_PIN: &str = "vieneu==3.7.1";
const ORT_MARKER: &str = "ONNX Runtime version `V` = **";

fn ort_version(inventory: &str) -> Result<&str, String> {
    let version = inventory
        .lines()
        .find_map(|line| {
            line.trim_start()
                .strip_prefix("- ")
                .and_then(|line| line.strip_prefix(ORT_MARKER))
                .and_then(|line| line.split_once("**"))
                .map(|(version, _)| version)
        })
        .ok_or("missing ONNX Runtime pin in INVENTORY.md")?;
    if version.split('.').count() != 3
        || version
            .split('.')
            .any(|part| part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return Err(format!("invalid ONNX Runtime pin: {version}"));
    }
    Ok(version)
}

fn source(cell: &Value) -> Result<String, String> {
    if let Some(text) = cell["source"].as_str() {
        return Ok(text.to_owned());
    }
    let lines = cell["source"]
        .as_array()
        .ok_or("notebook cell source must be a string or an array of strings")?;
    let mut text = String::new();
    for line in lines {
        text.push_str(
            line.as_str()
                .ok_or("notebook cell contains a non-string source line")?,
        );
    }
    Ok(text)
}

fn validate(notebook: &str, inventory: &str) -> Result<(), String> {
    let ort = ort_version(inventory)?;
    let nb: Value = serde_json::from_str(notebook)
        .map_err(|error| format!("invalid notebook JSON: {error}"))?;
    if nb["nbformat"] != 4 || nb["metadata"]["kernelspec"]["name"] != "python3" {
        return Err("expected an nbformat 4 notebook for the upstream Python SDK".into());
    }

    let cells = nb["cells"].as_array().ok_or("notebook has no cell array")?;
    let expected = ["markdown", "code", "code", "code"];
    if cells.len() != expected.len()
        || cells
            .iter()
            .zip(expected)
            .any(|(cell, kind)| cell["cell_type"] != kind)
    {
        return Err(
            "expected header, dependency install, upstream battery and archive cells".into(),
        );
    }
    for cell in &cells[1..] {
        if !cell["execution_count"].is_null()
            || !cell["outputs"].as_array().is_some_and(Vec::is_empty)
        {
            return Err("strip execution counts and outputs before committing the oracle".into());
        }
    }

    let header = source(&cells[0])?;
    let install = source(&cells[1])?;
    let ort_pin = format!("onnxruntime=={ort}");
    if !header.contains(&format!("`{ort_pin}`"))
        || !header.contains(&format!("`{SDK_PIN}`"))
        || !install.split_whitespace().any(|arg| arg == ort_pin)
        || !install.split_whitespace().any(|arg| arg == SDK_PIN)
    {
        return Err(format!(
            "notebook must install and document {ort_pin} and {SDK_PIN}"
        ));
    }
    let oracle = source(&cells[2])?;
    let ort_assertion = format!("_ORT_V = \"{ort}\"");
    if !oracle.lines().any(|line| line.starts_with(&ort_assertion))
        || !oracle.contains("from vieneu._v3_turbo_engine.onnx_runtime_lite import")
        || !oracle.contains("OnnxV3LiteEngine(")
    {
        return Err("expected the pinned independent upstream VieNeu Turbo fixture engine".into());
    }
    let archive = source(&cells[3])?;
    if !archive.contains("fixtures.sha256") || !archive.contains("shutil.make_archive(") {
        return Err("notebook is missing the fixture manifest or archive step".into());
    }
    Ok(())
}

fn export(path: &Path, notebook: &str) -> Result<(), String> {
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("cannot create {}: {error}", path.display()))?;
    out.write_all(notebook.as_bytes())
        .map_err(|error| format!("cannot write {}: {error}", path.display()))
}

/// Validate the committed notebook and its documented version pins.
pub fn check() -> Result<(), String> {
    validate(NOTEBOOK, INVENTORY)
}

/// Export the validated notebook without replacing an existing file.
pub fn write_notebook(path: &Path) -> Result<(), String> {
    check()?;
    export(path, NOTEBOOK)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_notebook_is_valid() {
        validate(NOTEBOOK, INVENTORY).unwrap();
    }

    #[test]
    fn refuses_dependency_pin_drift() {
        let version = ort_version(INVENTORY).unwrap();
        let wrong = NOTEBOOK.replace(&format!("onnxruntime=={version}"), "onnxruntime==0.0.0");
        assert!(validate(&wrong, INVENTORY).unwrap_err().contains("install"));
    }

    #[test]
    fn refuses_a_non_upstream_model_as_oracle() {
        let wrong = NOTEBOOK.replace("OnnxV3LiteEngine", "RustEngine");
        assert!(validate(&wrong, INVENTORY)
            .unwrap_err()
            .contains("upstream"));
    }

    #[test]
    fn refuses_saved_execution_output() {
        let mut nb: Value = serde_json::from_str(NOTEBOOK).unwrap();
        nb["cells"][2]["execution_count"] = 1.into();
        assert!(validate(&nb.to_string(), INVENTORY)
            .unwrap_err()
            .contains("execution counts"));
    }
}
