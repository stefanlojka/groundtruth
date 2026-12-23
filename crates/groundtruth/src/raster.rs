//! TIFFs of numbers: single bands, such as radar backscatter or a water mask, and images of
//! several bands.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use tiff::decoder::{Decoder, DecodingResult};
use tiff::tags::Tag;

use crate::error::{Error, Result};
use crate::geo::GeoReference;

/// One band as `f32`, row by row, NaN where the file has no data or was not read.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Raster {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

/// Rows and columns `top..bottom`, `left..right` of a raster.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Block {
    pub top: usize,
    pub bottom: usize,
    pub left: usize,
    pub right: usize,
}

impl Raster {
    /// Read the band's tiles (or strips) that `wanted` accepts; the rest stays NaN.
    pub fn read_where(path: &Path, wanted: impl Fn(Block) -> bool) -> Result<Self> {
        let invalid = |what: String| Error::GeoTiff(format!("{}: {what}", path.display()));
        let bad = |e: tiff::TiffError| invalid(e.to_string());
        let file =
            File::open(path).map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
        let mut tiff = Decoder::new(BufReader::new(file)).map_err(bad)?;
        let samples = tiff.find_tag_unsigned::<u16>(Tag::SamplesPerPixel).map_err(bad)?;
        if samples.unwrap_or(1) != 1 {
            return Err(invalid("has several bands, expected one".into()));
        }
        // GDAL writes the value that stands for "no data" as text, NaN included.
        let no_data = match tiff.find_tag(Tag::GdalNodata).map_err(bad)? {
            Some(value) => value.into_string().map_err(bad)?.trim().parse::<f32>().ok(),
            None => None,
        };
        let (width, height) = tiff.dimensions().map_err(bad)?;
        let (width, height) = (width as usize, height as usize);
        let (chunk_width, chunk_height) = tiff.chunk_dimensions();
        let (chunk_width, chunk_height) = (chunk_width as usize, chunk_height as usize);
        if width == 0 || height == 0 || chunk_width == 0 || chunk_height == 0 {
            return Err(invalid("is empty".into()));
        }
        let across = width.div_ceil(chunk_width);
        let mut data = vec![f32::NAN; width * height];
        for index in 0..across * height.div_ceil(chunk_height) {
            let (top, left) = (index / across * chunk_height, index % across * chunk_width);
            let bottom = (top + chunk_height).min(height);
            let right = (left + chunk_width).min(width);
            if !wanted(Block { top, bottom, left, right }) {
                continue;
            }
            let values = to_f32(tiff.read_chunk(index as u32).map_err(bad)?)
                .ok_or_else(|| invalid("has a number type that is not supported".into()))?;
            // A tile cut off by the image's edge comes without its padding.
            let columns = right - left;
            if values.len() < columns * (bottom - top) {
                return Err(invalid("a tile is shorter than its size says".into()));
            }
            for (row, line) in (top..bottom).zip(values.chunks_exact(columns)) {
                data[row * width + left..row * width + right].copy_from_slice(line);
            }
        }
        if let Some(no_data) = no_data.filter(|v| !v.is_nan()) {
            for value in data.iter_mut().filter(|v| **v == no_data) {
                *value = f32::NAN;
            }
        }
        Ok(Self { width, height, data })
    }

    pub fn at(&self, row: usize, col: usize) -> f32 {
        self.data[row * self.width + col]
    }
}

/// Several bands of 16-bit numbers, one after the other, each row by row.
pub(crate) struct Bands {
    pub width: usize,
    pub height: usize,
    data: Vec<u16>,
}

impl Bands {
    /// Read an image that must have `count` bands, whichever way they are interleaved.
    pub fn read(path: &Path, count: usize) -> Result<Self> {
        let invalid = |what: String| Error::GeoTiff(format!("{}: {what}", path.display()));
        let bad = |e: tiff::TiffError| invalid(e.to_string());
        let file =
            File::open(path).map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
        let mut tiff = Decoder::new(BufReader::new(file)).map_err(bad)?;
        let samples = tiff.find_tag_unsigned::<u16>(Tag::SamplesPerPixel).map_err(bad)?;
        let samples = usize::from(samples.unwrap_or(1));
        if samples != count {
            return Err(invalid(format!("has {samples} bands, expected {count}")));
        }
        const PLANAR: u16 = 2; // each tile holds one band
        let layout = tiff.find_tag_unsigned::<u16>(Tag::PlanarConfiguration).map_err(bad)?;
        let per_chunk = if layout == Some(PLANAR) { 1 } else { count };
        let (width, height) = tiff.dimensions().map_err(bad)?;
        let (width, height) = (width as usize, height as usize);
        let (chunk_width, chunk_height) = tiff.chunk_dimensions();
        let (chunk_width, chunk_height) = (chunk_width as usize, chunk_height as usize);
        if width == 0 || height == 0 || chunk_width == 0 || chunk_height == 0 {
            return Err(invalid("is empty".into()));
        }
        let across = width.div_ceil(chunk_width);
        let chunks = across * height.div_ceil(chunk_height);
        let mut data = vec![0; count * width * height];
        for index in 0..chunks * count / per_chunk {
            let (first_band, place) = (index / chunks, index % chunks);
            let (top, left) = (place / across * chunk_height, place % across * chunk_width);
            let bottom = (top + chunk_height).min(height);
            let columns = (left + chunk_width).min(width) - left;
            let DecodingResult::U16(values) = tiff.read_chunk(index as u32).map_err(bad)? else {
                return Err(invalid("does not hold 16-bit whole numbers".into()));
            };
            if values.len() < columns * per_chunk * (bottom - top) {
                return Err(invalid("a tile is shorter than its size says".into()));
            }
            for (row, line) in (top..bottom).zip(values.chunks_exact(columns * per_chunk)) {
                for band in 0..per_chunk {
                    let start = ((first_band + band) * height + row) * width + left;
                    let pixels = line[band..].iter().step_by(per_chunk);
                    for (out, &value) in data[start..start + columns].iter_mut().zip(pixels) {
                        *out = value;
                    }
                }
            }
        }
        Ok(Self { width, height, data })
    }

    pub fn band(&self, index: usize) -> &[u16] {
        let size = self.width * self.height;
        &self.data[index * size..(index + 1) * size]
    }
}

fn to_f32(values: DecodingResult) -> Option<Vec<f32>> {
    Some(match values {
        DecodingResult::F32(v) => v,
        DecodingResult::F64(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::U8(v) => v.into_iter().map(f32::from).collect(),
        DecodingResult::U16(v) => v.into_iter().map(f32::from).collect(),
        DecodingResult::I16(v) => v.into_iter().map(f32::from).collect(),
        _ => return None,
    })
}

/// The georeference of a raster that must have one.
pub(crate) fn georeference(path: &Path) -> Result<GeoReference> {
    GeoReference::read(path)?.ok_or_else(|| Error::GeoTiff(format!("{}: has none", path.display())))
}
