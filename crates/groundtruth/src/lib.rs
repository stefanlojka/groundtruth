//! Find planes and ships in satellite imagery.
//!
//! This crate runs the tile classifiers trained by the Python side of the project
//! (`gt-train`). Each model answers one yes/no question about a small square tile --
//! "is there a plane here?" or "is there a ship here?" -- and ships as two files:
//! `name.onnx` (the network) and `name.json` (tile size, labels, decision threshold).
//!
//! ```no_run
//! use groundtruth::{Classifier, ScanOptions};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut planes = Classifier::load("models/planes.onnx")?;
//! let scene = image::open("airport.png")?.to_rgb8();
//! for hit in planes.scan(&scene, &ScanOptions::default())? {
//!     println!("{} at ({}, {}), score {:.2}", hit.label, hit.x, hit.y, hit.score);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! The model graph contains its own preprocessing (resizing and normalisation), so this
//! crate only crops pixels and scales them to `0..=1`.

mod annotate;
mod classifier;
mod error;
pub mod geo;
mod meta;
pub mod radar;
mod raster;
pub mod scan;

pub use annotate::draw_detections;
pub use classifier::{Classifier, Device, Prediction, ScanOptions};
pub use error::{Error, Result};
pub use geo::GeoReference;
pub use meta::{InputSpec, ModelMeta, SCHEMA_VERSION, TensorSpec, TestMetrics};
pub use radar::{RadarDetection, RadarDetector, RadarMeta, RadarScene};
pub use scan::{Detection, Window};
