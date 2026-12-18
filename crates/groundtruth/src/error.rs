use std::path::PathBuf;

/// Everything that can go wrong while loading or running a model.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("cannot read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("{path} is not a valid model description: {source}")]
    Meta {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error("model description is not usable: {0}")]
    InvalidModel(String),

    #[error("invalid scan options: {0}")]
    InvalidOptions(String),

    #[error(
        "scene is {width}x{height} pixels, smaller than the model's {tile_size}x{tile_size} tile"
    )]
    SceneTooSmall { width: u32, height: u32, tile_size: u32 },

    #[error("cannot decode image {path}: {source}")]
    Image {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },

    #[error("ONNX Runtime error: {0}")]
    Runtime(#[from] ort::Error),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
