//! The JSON sidecar written next to each exported model by `gt-train export`.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// The sidecar schema version this crate understands.
pub const SCHEMA_VERSION: u32 = 1;

/// How to use one exported model: what it looks for, what tile size it expects and
/// where to draw the line between "yes" and "no".
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct ModelMeta {
    pub schema_version: u32,
    /// Short name of the task, for example `planes`.
    pub task: String,
    /// Label for tiles that contain the object, for example `plane`.
    pub positive_label: String,
    /// Label for every other tile, for example `no-plane`.
    pub negative_label: String,
    /// Side length in pixels of the square tiles the model was trained on.
    pub tile_size: u32,
    /// Scores at or above this value count as positive.
    pub threshold: f32,
    pub input: TensorSpec,
    pub output: TensorSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    /// Metrics measured on the held-out test scenes at export time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_metrics: Option<TestMetrics>,
}

/// Name of a tensor in the ONNX graph.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct TensorSpec {
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct TestMetrics {
    pub accuracy: f64,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
}

impl ModelMeta {
    /// The sidecar that belongs to a model file: `planes.onnx` -> `planes.json`.
    pub fn sidecar_path(model_path: &Path) -> PathBuf {
        model_path.with_extension("json")
    }

    /// Read and validate a sidecar file.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
        let meta: Self = serde_json::from_str(&text)
            .map_err(|source| Error::Meta { path: path.to_path_buf(), source })?;
        meta.validate()?;
        Ok(meta)
    }

    /// Reject descriptions this crate cannot act on.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(Error::InvalidModel(format!(
                "schema version {} is not supported (expected {SCHEMA_VERSION})",
                self.schema_version
            )));
        }
        if self.tile_size == 0 {
            return Err(Error::InvalidModel("tile_size must be positive".into()));
        }
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err(Error::InvalidModel(format!(
                "threshold {} is outside 0..=1",
                self.threshold
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> ModelMeta {
        serde_json::from_str(
            r#"{
                "schema_version": 1,
                "task": "planes",
                "positive_label": "plane",
                "negative_label": "no-plane",
                "tile_size": 20,
                "threshold": 0.5,
                "input": {"name": "tiles", "layout": "NCHW"},
                "output": {"name": "prob"},
                "some_future_field": true
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn parses_and_ignores_unknown_fields() {
        let meta = sample();
        assert_eq!(meta.tile_size, 20);
        assert_eq!(meta.input.name, "tiles");
        assert!(meta.test_metrics.is_none());
        meta.validate().unwrap();
    }

    #[test]
    fn rejects_unknown_schema_version() {
        let meta = ModelMeta { schema_version: 2, ..sample() };
        assert!(matches!(meta.validate(), Err(Error::InvalidModel(_))));
    }

    #[test]
    fn rejects_out_of_range_threshold() {
        let meta = ModelMeta { threshold: 1.5, ..sample() };
        assert!(matches!(meta.validate(), Err(Error::InvalidModel(_))));
    }

    #[test]
    fn sidecar_sits_next_to_the_model() {
        assert_eq!(
            ModelMeta::sidecar_path(Path::new("models/planes.onnx")),
            Path::new("models/planes.json")
        );
    }
}
