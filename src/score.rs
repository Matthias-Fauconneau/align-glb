use burn::tensor::{DType, Device, Tensor, TensorData};
use burn_dinov3::{DinoVisionTransformer, PretrainNormalization};
use image::{GenericImageView, ImageBuffer, Rgba, RgbaImage, imageops::FilterType};
use std::borrow::Cow;

#[derive(Clone, Debug)]
pub struct Candidate {
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub fov: f32,
    pub poses: Vec<String>,
    pub score: f32,
    pub iou: f32,
    pub sim: f32,
}

impl Candidate {
    pub fn view_arg(&self) -> String {
        format!("{:.1},{:.1},{:.1}", self.yaw, self.pitch, self.roll)
    }
}

pub struct RenderedView {
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub fov: f32,
    pub poses: Vec<String>,
    pub rgba: RgbaImage,
}

pub fn crop_rgba(img: &RgbaImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0, 0);
    for (x, y, p) in img.enumerate_pixels() {
        if p[3] > 0 {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    if max_x < min_x || max_y < min_y {
        return img.clone();
    }
    img.view(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1).to_image()
}

pub fn prep_rgba(rgba: &RgbaImage, mask_sz: u32, img_sz: u32) -> (Vec<bool>, Vec<f32>) {
    let cropped = crop_rgba(rgba);
    let (w, h) = cropped.dimensions();
    let side = w.max(h);

    let mut padded: RgbaImage = ImageBuffer::from_pixel(side, side, Rgba([0, 0, 0, 0]));
    image::imageops::overlay(
        &mut padded,
        &cropped,
        ((side - w) / 2) as i64,
        ((side - h) / 2) as i64,
    );

    let mask = mask_from_padded(&padded, mask_sz);

    let rgb_cow: Cow<'_, RgbaImage> = if side == img_sz {
        Cow::Borrowed(&padded)
    } else {
        Cow::Owned(image::imageops::resize(&padded, img_sz, img_sz, FilterType::CatmullRom))
    };
    let plane = (img_sz * img_sz) as usize;
    let mut chw = vec![0.0f32; 3 * plane];
    for (i, p) in rgb_cow.pixels().enumerate() {
        let a = p[3] as f32 / 255.0;
        chw[i] = (p[0] as f32 / 255.0) * a + (1.0 - a);
        chw[plane + i] = (p[1] as f32 / 255.0) * a + (1.0 - a);
        chw[2 * plane + i] = (p[2] as f32 / 255.0) * a + (1.0 - a);
    }
    (mask, chw)
}

fn mask_from_padded(padded: &RgbaImage, mask_sz: u32) -> Vec<bool> {
    let mask_img = image::imageops::resize(padded, mask_sz, mask_sz, FilterType::Triangle);
    mask_img.pixels().map(|p| p[3] > 64).collect()
}

pub fn compute_iou(a: &[bool], b: &[bool]) -> f32 {
    let mut inter = 0u32;
    let mut union = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x && y {
            inter += 1;
        }
        if x || y {
            union += 1;
        }
    }
    if union > 0 { inter as f32 / union as f32 } else { 0.0 }
}

pub fn filter_top_iou(ref_mask: &[bool], views: Vec<RenderedView>, top_k: usize) -> Vec<RenderedView> {
    if views.len() <= top_k {
        return views;
    }
    let mut scored: Vec<(f32, RenderedView)> = views
        .into_iter()
        .map(|v| {
            let cropped = crop_rgba(&v.rgba);
            let (w, h) = cropped.dimensions();
            let side = w.max(h);
            let mut padded: RgbaImage = ImageBuffer::from_pixel(side, side, Rgba([0, 0, 0, 0]));
            image::imageops::overlay(
                &mut padded,
                &cropped,
                ((side - w) / 2) as i64,
                ((side - h) / 2) as i64,
            );
            let mask = mask_from_padded(&padded, 128);
            (compute_iou(ref_mask, &mask), v)
        })
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().take(top_k).map(|(_, v)| v).collect()
}

fn l2_norm(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    for x in v.iter_mut() {
        *x /= norm;
    }
}

pub fn embed_batch(
    model: &DinoVisionTransformer,
    chws: &[Vec<f32>],
    img_sz: usize,
    device: &Device,
    batch_size: usize,
) -> Vec<(Vec<f32>, Vec<f32>)> {
    let model_dtype = model.patch_embed.proj.weight.val().dtype();
    let mut out = Vec::with_capacity(chws.len());
    let plane_len = 3 * img_sz * img_sz;
    for chunk in chws.chunks(batch_size) {
        let bs = chunk.len();
        let mut flat: Vec<f32> = Vec::with_capacity(batch_size * plane_len);
        for v in chunk {
            flat.extend_from_slice(v);
        }
        // Pad partial batches to batch_size so CubeCL only autotunes a single tensor shape.
        if bs < batch_size {
            flat.resize(batch_size * plane_len, 0.0);
        }
        let raw = Tensor::<4>::from_data(TensorData::new(flat, [batch_size, 3, img_sz, img_sz]), device)
            .cast(model_dtype);
        let norm_img = PretrainNormalization::Lvd1689m.normalize(raw);
        let feats = model.forward_features(norm_img, None);

        let [_, dim] = feats.cls_token.dims();
        let [_, n_patches, _] = feats.patch_tokens.dims();

        let cls_data: Vec<f32> = feats.cls_token.cast(DType::F32).into_data().try_to_vec().unwrap();
        let pat_data: Vec<f32> = feats.patch_tokens.cast(DType::F32).into_data().try_to_vec().unwrap();

        for b in 0..bs {
            let mut cls = cls_data[b * dim..(b + 1) * dim].to_vec();
            l2_norm(&mut cls);

            let mut patches = pat_data[b * n_patches * dim..(b + 1) * n_patches * dim].to_vec();
            for p in 0..n_patches {
                l2_norm(&mut patches[p * dim..(p + 1) * dim]);
            }
            out.push((cls, patches));
        }
    }
    out
}

pub fn score_candidates(
    ref_mask: &[bool],
    ref_cls: &[f32],
    ref_pat: &[f32],
    model: &DinoVisionTransformer,
    rendered: &[RenderedView],
    device: &Device,
    iou_w: f32,
    use_patch: bool,
    img_sz: usize,
    batch_size: usize,
) -> Vec<Candidate> {
    let t_prep = std::time::Instant::now();
    let mut masks = Vec::with_capacity(rendered.len());
    let mut chws = Vec::with_capacity(rendered.len());
    for view in rendered {
        let (m, chw) = prep_rgba(&view.rgba, 128, img_sz as u32);
        masks.push(m);
        chws.push(chw);
    }
    let prep_elapsed = t_prep.elapsed();

    let t_emb = std::time::Instant::now();
    let embeds = embed_batch(model, &chws, img_sz, device, batch_size);
    device.memory_cleanup();
    eprintln!(
        "[profile] score {} views: prep={:.2?}, embed={:.2?}",
        rendered.len(),
        prep_elapsed,
        t_emb.elapsed()
    );
    let dim = ref_cls.len();
    let n_patches = ref_pat.len() / dim;

    let mut scored: Vec<Candidate> = rendered
        .iter()
        .zip(masks.iter().zip(embeds.iter()))
        .map(|(view, (mask, (cls, pat)))| {
            let c_sim: f32 = cls.iter().zip(ref_cls.iter()).map(|(a, b)| a * b).sum();
            let sim = if use_patch {
                let mut p_sum = 0.0f32;
                for pidx in 0..n_patches {
                    let s = pidx * dim;
                    p_sum += pat[s..s + dim]
                        .iter()
                        .zip(&ref_pat[s..s + dim])
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
                }
                0.5 * (c_sim + p_sum / n_patches as f32)
            } else {
                c_sim
            };

            let iou = compute_iou(ref_mask, mask);
            let score = iou_w * iou + (1.0 - iou_w) * sim.max(0.0);

            Candidate {
                yaw: view.yaw,
                pitch: view.pitch,
                roll: view.roll,
                fov: view.fov,
                poses: view.poses.clone(),
                score,
                iou,
                sim,
            }
        })
        .collect();

    scored.sort_by(|a, b| b.score.total_cmp(&a.score));
    scored
}
