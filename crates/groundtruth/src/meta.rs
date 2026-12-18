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
    pub input: InputSpec,
    pub output: TensorSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    /// Metrics measured on the held-out test scenes at export time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_metrics: Option<TestMetrics>,
}

/// Description of the model's input tensor in the ONNX graph.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct InputSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<[f32; 2]>,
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
        for (field, value) in [
            ("task", self.task.as_str()),
            ("positive_label", self.positive_label.as_str()),
            ("negative_label", self.negative_label.as_str()),
            ("input.name", self.input.name.as_str()),
            ("output.name", self.output.name.as_str()),
        ] {
            if value.trim().is_empty() {
                return Err(Error::InvalidModel(format!("{field} must not be empty")));
            }
        }
        if self.tile_size == 0 {
            return Err(Error::InvalidModel("tile_size must be positive".into()));
        }
        let tile = self.tile_size as usize;
        if tile.checked_mul(tile).and_then(|p| p.checked_mul(3)).is_none() {
            return Err(Error::InvalidModel(format!("tile_size {} is too large", self.tile_size)));
        }
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err(Error::InvalidModel(format!(
                "threshold {} is outside 0..=1",
                self.threshold
            )));
        }
        if let Some(layout) = &self.input.layout
            && layout != "NCHW"
        {
            return Err(Error::InvalidModel(format!(
                "input layout {layout:?} is not supported (expected \"NCHW\")"
            )));
        }
        if let Some(channels) = &self.input.channels
            && channels != "RGB"
        {
            return Err(Error::InvalidModel(format!(
                "input channels {channels:?} is not supported (expected \"RGB\")"
            )));
        }
        if let Some([lo, hi]) = self.input.range
            && ((lo - 0.0).abs() > 1e-6 || (hi - 1.0).abs() > 1e-6)
        {
            return Err(Error::InvalidModel(format!(
                "input range [{lo}, {hi}] is not supported (expected [0.0, 1.0])"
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
                "input": {"name": "tiles", "layout": "NCHW", "channels": "RGB", "range": [0.0, 1.0]},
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
    fn rejects_unsupported_input_contract_and_empty_fields() {
        let bad_layout = ModelMeta {
            input: InputSpec { layout: Some("NHWC".into()), ..sample().input },
            ..sample()
        };
        assert!(matches!(bad_layout.validate(), Err(Error::InvalidModel(_))));

        let bad_channels = ModelMeta {
            input: InputSpec { channels: Some("BGR".into()), ..sample().input },
            ..sample()
        };
        assert!(matches!(bad_channels.validate(), Err(Error::InvalidModel(_))));

        let bad_range = ModelMeta {
            input: InputSpec { range: Some([0.0, 255.0]), ..sample().input },
            ..sample()
        };
        assert!(matches!(bad_range.validate(), Err(Error::InvalidModel(_))));

        let empty_label = ModelMeta { positive_label: "  ".into(), ..sample() };
        assert!(matches!(empty_label.validate(), Err(Error::InvalidModel(_))));

        let huge_tile = ModelMeta { tile_size: u32::MAX, ..sample() };
        assert!(matches!(huge_tile.validate(), Err(Error::InvalidModel(_))));
    }

    #[test]
    fn sidecar_sits_next_to_the_model() {
        assert_eq!(
            ModelMeta::sidecar_path(Path::new("models/planes.onnx")),
            Path::new("models/planes.json")
        );
    }
}
