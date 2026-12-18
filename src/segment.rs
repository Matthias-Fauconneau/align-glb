use birefnet::{
    device::{Precision, configure_precision},
    inference::{Segmenter, SegmenterConfig},
    model::BiRefNet,
    weights::{BiRefNetWeightLoading, ManagedModel, ModelName},
};
use burn::tensor::Device;
use image::{DynamicImage, RgbaImage};
use std::{error::Error, path::Path};

/// Configures `device` to use F32 precision before any tensor allocation.
pub fn configure_f32(device: &mut Device) -> Result<(), Box<dyn Error>> {
    configure_precision(device, Precision::F32)?;
    Ok(())
}

/// Returns `true` if every pixel in `img` has full opacity (`alpha == 255`).
pub fn is_opaque(img: &RgbaImage) -> bool {
    img.pixels().all(|p| p[3] == 255)
}

/// Segments an opaque image using BiRefNet `General-Lite` in F32 precision.
pub fn segment(
    img: DynamicImage,
    weights_path: &Path,
    device: &Device,
) -> Result<RgbaImage, Box<dyn Error>> {
    let managed = ManagedModel::from_local(
        ModelName::new("General-Lite")?,
        weights_path,
        None,
    );
    let model: BiRefNet = managed
        .build_config()
        .init(device)?
        .load_weights(weights_path, device)?;

    let segmenter = Segmenter::new(&model, SegmenterConfig::new());
    let output = segmenter.segment_image(img, device)?;
    Ok(output.to_rgba_image()?.to_rgba8())
}
