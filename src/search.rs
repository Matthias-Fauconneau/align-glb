use crate::score::{
    Candidate, RenderedView, embed_batch, filter_top_iou, prep_rgba, score_candidates,
};
use burn::{
    store::{BurnpackStore, ModuleSnapshot},
    tensor::Device,
};
use burn_dinov3::{DinoVisionTransformer, vit_huge_plus, vit_large};
use glam::{EulerRot, Quat};
use glbviewer::{
    HeadlessRenderer, JointPose, LoadOptions, Msaa, RenderMode, RenderOptions, RenderSize,
    ViewAngle,
};
use image::RgbaImage;
use std::{collections::HashSet, path::Path, time::Instant};

const GOLDEN_ANGLE_DEG: f32 = 137.507_77;

#[derive(Clone, Copy, Debug)]
pub struct SearchOptions {
    pub search_roll: bool,
    pub pose_yaw_range: f32,
    pub pose_pitch_range: f32,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            search_roll: false,
            pose_yaw_range: 50.0,
            pose_pitch_range: 20.0,
        }
    }
}

fn wrap_yaw(y: f32) -> f32 {
    (y + 180.0).rem_euclid(360.0) - 180.0
}

pub fn parse_joint_pose(s: &str) -> JointPose {
    let (joint, angles) = s.split_once('=').expect("Invalid pose format");
    let parts: Vec<f32> = angles
        .split(',')
        .map(|p| p.trim().parse::<f32>().expect("Invalid pose angle"))
        .collect();
    let (y, p, r) = (
        parts[0].to_radians(),
        parts[1].to_radians(),
        parts.get(2).copied().unwrap_or(0.0).to_radians(),
    );
    JointPose {
        joint: joint.trim().to_string(),
        rotation: Quat::from_euler(EulerRot::YXZ, y, p, r),
    }
}

fn render_views(
    renderer: &mut HeadlessRenderer,
    views: &[(f32, f32, f32)],
    size: u32,
    fov: f32,
    poses: &[String],
) -> Vec<RenderedView> {
    let t_rend = Instant::now();
    let mut rendered = Vec::with_capacity(views.len());
    for &(y, p, r) in views {
        let out = renderer
            .render(&RenderOptions {
                size: RenderSize {
                    width: size,
                    height: size,
                },
                view: ViewAngle {
                    yaw_deg: y,
                    pitch_deg: p,
                    roll_deg: r,
                },
                mode: RenderMode::Lit,
                fov: Some(fov),
                msaa: Some(Msaa::Off),
                ..Default::default()
            })
            .expect("HeadlessRenderer::render failed");
        let rgba = RgbaImage::from_raw(out.image.width, out.image.height, out.image.data)
            .expect("Invalid RGBA buffer from glbviewer");
        rendered.push(RenderedView {
            yaw: y,
            pitch: p,
            roll: r,
            fov,
            poses: poses.to_vec(),
            rgba,
        });
    }
    eprintln!(
        "[profile] render {} views (size={size}, fov={fov:.1}): {:.2?}",
        views.len(),
        t_rend.elapsed()
    );
    rendered
}

fn render_pose_view(
    glb: &Path,
    view: (f32, f32, f32),
    size: u32,
    fov: f32,
    joints: &[String],
    py: f32,
    pp: f32,
) -> RenderedView {
    let n = joints.len() as f32;
    let pa: Vec<String> = joints
        .iter()
        .map(|j| format!("{j}={:.2},{:.2},0", py / n, pp / n))
        .collect();
    let parsed: Vec<JointPose> = pa.iter().map(|s| parse_joint_pose(s)).collect();
    let mut pr = HeadlessRenderer::load(
        glb,
        &LoadOptions {
            poses: parsed,
            ..Default::default()
        },
    )
    .expect("Failed to load GLB for pose");
    let out = pr
        .render(&RenderOptions {
            size: RenderSize {
                width: size,
                height: size,
            },
            view: ViewAngle {
                yaw_deg: view.0,
                pitch_deg: view.1,
                roll_deg: view.2,
            },
            mode: RenderMode::Lit,
            fov: Some(fov),
            msaa: Some(Msaa::Off),
            ..Default::default()
        })
        .expect("Pose render failed");
    let rgba = RgbaImage::from_raw(out.image.width, out.image.height, out.image.data)
        .expect("Invalid RGBA buffer");
    RenderedView {
        yaw: view.0,
        pitch: view.1,
        roll: view.2,
        fov,
        poses: pa,
        rgba,
    }
}

pub fn render_final(glb: &Path, cand: &Candidate, size: u32, out_path: &Path) {
    let poses: Vec<JointPose> = cand.poses.iter().map(|p| parse_joint_pose(p)).collect();
    let mut renderer = HeadlessRenderer::load(
        glb,
        &LoadOptions {
            poses,
            ..Default::default()
        },
    )
    .expect("Failed to load GLB for final render");
    let out = renderer
        .render(&RenderOptions {
            size: RenderSize {
                width: size,
                height: size,
            },
            view: ViewAngle {
                yaw_deg: cand.yaw,
                pitch_deg: cand.pitch,
                roll_deg: cand.roll,
            },
            mode: RenderMode::Lit,
            fov: Some(cand.fov),
            msaa: Some(Msaa::Sample4),
            ..Default::default()
        })
        .expect("Final render failed");
    let rgba = RgbaImage::from_raw(out.image.width, out.image.height, out.image.data)
        .expect("Invalid RGBA buffer");
    rgba.save(out_path).expect("Failed to save final output");
}

fn load_dino(model: &mut DinoVisionTransformer, weights: &Path) {
    let mut store = BurnpackStore::from_file(weights);
    let res = model
        .load_from(&mut store)
        .expect("Failed to load .bpk checkpoint");
    assert!(res.missing.is_empty() && res.errors.is_empty(), "{res}");
}

fn view_key(y: f32, p: f32, r: f32) -> (i32, i32, i32) {
    (
        (y * 10.0).round() as i32,
        (p * 10.0).round() as i32,
        (r * 10.0).round() as i32,
    )
}

fn fibonacci_sphere_views(n: usize, max_sin_pitch: f32) -> Vec<(f32, f32, f32)> {
    (0..n)
        .map(|i| {
            let t = (i as f32 + 0.5) / n as f32;
            let sin_p = max_sin_pitch * (1.0 - 2.0 * t);
            let pitch = sin_p.clamp(-1.0, 1.0).asin().to_degrees();
            let yaw = wrap_yaw(i as f32 * GOLDEN_ANGLE_DEG);
            (yaw, pitch, 0.0)
        })
        .collect()
}

fn compass_neighbors(
    base: (f32, f32, f32),
    sy: f32,
    sp: f32,
    sr: f32,
    search_roll: bool,
    seen: &mut HashSet<(i32, i32, i32)>,
) -> Vec<(f32, f32, f32)> {
    let mut offsets = vec![
        (sy, 0.0, 0.0),
        (-sy, 0.0, 0.0),
        (0.0, sp, 0.0),
        (0.0, -sp, 0.0),
        (sy, sp, 0.0),
        (sy, -sp, 0.0),
        (-sy, sp, 0.0),
        (-sy, -sp, 0.0),
    ];
    if search_roll {
        offsets.extend([
            (0.0, 0.0, sr),
            (0.0, 0.0, -sr),
            (sy, 0.0, sr),
            (sy, 0.0, -sr),
            (-sy, 0.0, sr),
            (-sy, 0.0, -sr),
            (0.0, sp, sr),
            (0.0, sp, -sr),
            (0.0, -sp, sr),
            (0.0, -sp, -sr),
        ]);
    } else {
        // Pack coarse + half-step + wider axial probes into one full 18-sample 2D batch.
        offsets.extend([
            (sy * 0.5, 0.0, 0.0),
            (-sy * 0.5, 0.0, 0.0),
            (0.0, sp * 0.5, 0.0),
            (0.0, -sp * 0.5, 0.0),
            (sy * 0.5, sp * 0.5, 0.0),
            (sy * 0.5, -sp * 0.5, 0.0),
            (-sy * 0.5, sp * 0.5, 0.0),
            (-sy * 0.5, -sp * 0.5, 0.0),
            (sy * 2.0, 0.0, 0.0),
            (-sy * 2.0, 0.0, 0.0),
        ]);
    }
    let mut out = Vec::with_capacity(offsets.len());
    for (dy, dp, dr) in offsets {
        let y = wrap_yaw(base.0 + dy);
        let p = (base.1 + dp).clamp(-85.0, 85.0);
        let r = if search_roll { base.2 + dr } else { 0.0 };
        if seen.insert(view_key(y, p, r)) {
            out.push((y, p, r));
        }
    }
    out
}

pub fn search(
    glb: &Path,
    ref_rgba: &RgbaImage,
    coarse_weights: &Path,
    fine_weights: &Path,
    use_h16plus: bool,
    embed_size: usize,
    device: &Device,
    joints: &[String],
    batch_size: usize,
    opts: SearchOptions,
) -> Candidate {
    let sz = embed_size as u32;
    let (ref_mask, ref_chw) = prep_rgba(ref_rgba, 128, sz);

    let t_load_glb = Instant::now();
    let mut renderer = HeadlessRenderer::load(glb, &LoadOptions::default())
        .expect("Failed to load GLB in HeadlessRenderer");
    eprintln!("[profile] load_glb: {:.2?}", t_load_glb.elapsed());

    // Stage 1: Fibonacci sphere (64 views, ±50° pitch band) -> conservative silhouette filter (top batch_size) -> ViT-L/16
    let c_views = fibonacci_sphere_views(64, 50.0f32.to_radians().sin());
    let c_rend = render_views(&mut renderer, &c_views, sz, 25.0, &[]);
    let t_sil = Instant::now();
    let c_filtered = filter_top_iou(&ref_mask, c_rend, batch_size);
    eprintln!(
        "[profile] coarse_silhouette_filter (64 -> {}): {:.2?}",
        c_filtered.len(),
        t_sil.elapsed()
    );

    let t_lc = Instant::now();
    let mut coarse_model = vit_large(16, device);
    load_dino(&mut coarse_model, coarse_weights);
    eprintln!("[profile] load_vitl16: {:.2?}", t_lc.elapsed());

    let t_re = Instant::now();
    let coarse_ref_emb = embed_batch(&coarse_model, &[ref_chw.clone()], embed_size, device, batch_size)
        .pop()
        .unwrap();
    eprintln!("[profile] ref_embed: {:.2?}", t_re.elapsed());

    let mut coarse_scored = score_candidates(
        &ref_mask,
        &coarse_ref_emb.0,
        &coarse_ref_emb.1,
        &coarse_model,
        &c_filtered,
        device,
        0.55,
        false,
        embed_size,
        batch_size,
    );

    let (fine_model, ref_emb, mut base) = if use_h16plus {
        coarse_scored.truncate(2);
        drop(coarse_model);
        device.memory_cleanup();

        let t_lf = Instant::now();
        let mut fm = vit_huge_plus(16, device);
        load_dino(&mut fm, fine_weights);
        eprintln!("[profile] load_vith16plus: {:.2?}", t_lf.elapsed());

        let t_fre = Instant::now();
        let fe = embed_batch(&fm, &[ref_chw], embed_size, device, batch_size)
            .pop()
            .unwrap();
        eprintln!("[profile] fine_ref_embed: {:.2?}", t_fre.elapsed());

        let init_views: Vec<(f32, f32, f32)> = coarse_scored
            .iter()
            .map(|c| (c.yaw, c.pitch, c.roll))
            .collect();
        let init_rend = render_views(&mut renderer, &init_views, sz, 25.0, &[]);
        let b = score_candidates(
            &ref_mask,
            &fe.0,
            &fe.1,
            &fm,
            &init_rend,
            device,
            0.55,
            false,
            embed_size,
            batch_size,
        )
        .remove(0);
        (fm, fe, b)
    } else {
        let b = coarse_scored.remove(0);
        (coarse_model, coarse_ref_emb, b)
    };

    // Stage 2: Hooke-Jeeves Batched Compass Search (18 packed samples per batch)
    let mut seen = HashSet::new();
    seen.insert(view_key(base.yaw, base.pitch, base.roll));
    for (sy, sp, sr) in [
        (12.0f32, 8.0f32, 10.0f32),
        (4.0, 3.0, 4.0),
        (1.5, 1.0, 1.25),
    ] {
        for _ in 0..2 {
            let neighbors = compass_neighbors(
                (base.yaw, base.pitch, base.roll),
                sy,
                sp,
                sr,
                opts.search_roll,
                &mut seen,
            );
            if neighbors.is_empty() {
                break;
            }
            let f_rend = render_views(&mut renderer, &neighbors, sz, 25.0, &[]);
            let best_n = score_candidates(
                &ref_mask,
                &ref_emb.0,
                &ref_emb.1,
                &fine_model,
                &f_rend,
                device,
                0.55,
                false,
                embed_size,
                batch_size,
            )
            .remove(0);
            if best_n.score <= base.score {
                break;
            }
            base = best_n;
        }
    }

    // Stage 3: FOV optimization — single packed logarithmic sweep across batch_size samples
    let best_view = [(base.yaw, base.pitch, base.roll)];
    let fov_count = batch_size.max(2);
    let mut fov_rend = Vec::with_capacity(fov_count);
    let (fov_min, fov_max) = (8.0f32, 65.0f32);
    for i in 0..fov_count {
        let t = i as f32 / (fov_count - 1) as f32;
        let fov = fov_min * (fov_max / fov_min).powf(t);
        fov_rend.extend(render_views(&mut renderer, &best_view, sz, fov, &[]));
    }
    let mut win = score_candidates(
        &ref_mask,
        &ref_emb.0,
        &ref_emb.1,
        &fine_model,
        &fov_rend,
        device,
        0.55,
        false,
        embed_size,
        batch_size,
    )
    .remove(0);
    drop(renderer);

    // Stage 4: Optional joint pose sweep — 2D Fibonacci lattice (18 points) + 2D Hooke-Jeeves compass
    if !joints.is_empty() {
        let t_pose_rend = Instant::now();
        let n_fib = 18usize;
        let phi = 0.618_034f32;
        let mut p_pts = Vec::with_capacity(n_fib);
        let mut p_rend = Vec::with_capacity(n_fib);
        let mut seen_p = HashSet::new();

        for i in 0..n_fib {
            let u = (i as f32 + 0.5) / n_fib as f32;
            let v = ((i as f32 * phi).fract() + 0.5 / n_fib as f32).min(0.999);
            let py = (u * 2.0 - 1.0) * opts.pose_yaw_range;
            let pp = (v * 2.0 - 1.0) * opts.pose_pitch_range;
            seen_p.insert(((py * 10.0).round() as i32, (pp * 10.0).round() as i32));
            p_pts.push((py, pp));
            p_rend.push(render_pose_view(
                glb,
                (win.yaw, win.pitch, win.roll),
                sz,
                win.fov,
                joints,
                py,
                pp,
            ));
        }
        eprintln!(
            "[profile] render {} fibonacci poses: {:.2?}",
            p_rend.len(),
            t_pose_rend.elapsed()
        );
        let cands = score_candidates(
            &ref_mask,
            &ref_emb.0,
            &ref_emb.1,
            &fine_model,
            &p_rend,
            device,
            0.0,
            true,
            embed_size,
            batch_size,
        );
        let mut best_cand = cands.into_iter().next().unwrap();
        let mut base_p = p_pts
            .iter()
            .copied()
            .find(|&(py, pp)| {
                let n = joints.len() as f32;
                let expected = format!("{}={:.2},{:.2},0", joints[0], py / n, pp / n);
                best_cand.poses.first() == Some(&expected)
            })
            .unwrap_or((0.0, 0.0));

        for (sy, sp) in [(16.0f32, 10.0f32), (6.0, 4.0)] {
            let mut batch_pts = Vec::new();
            let mut batch_rend = Vec::new();
            for (dy, dp) in [
                (sy, 0.0),
                (-sy, 0.0),
                (0.0, sp),
                (0.0, -sp),
                (sy, sp),
                (sy, -sp),
                (-sy, sp),
                (-sy, -sp),
                (sy * 0.5, 0.0),
                (-sy * 0.5, 0.0),
                (0.0, sp * 0.5),
                (0.0, -sp * 0.5),
                (sy * 0.5, sp * 0.5),
                (sy * 0.5, -sp * 0.5),
                (-sy * 0.5, sp * 0.5),
                (-sy * 0.5, -sp * 0.5),
                (sy * 1.5, 0.0),
                (-sy * 1.5, 0.0),
            ] {
                let py = (base_p.0 + dy).clamp(-opts.pose_yaw_range, opts.pose_yaw_range);
                let pp = (base_p.1 + dp).clamp(-opts.pose_pitch_range, opts.pose_pitch_range);
                if seen_p.insert(((py * 10.0).round() as i32, (pp * 10.0).round() as i32)) {
                    batch_pts.push((py, pp));
                    batch_rend.push(render_pose_view(
                        glb,
                        (win.yaw, win.pitch, win.roll),
                        sz,
                        win.fov,
                        joints,
                        py,
                        pp,
                    ));
                }
            }
            if batch_rend.is_empty() {
                continue;
            }
            let scored = score_candidates(
                &ref_mask,
                &ref_emb.0,
                &ref_emb.1,
                &fine_model,
                &batch_rend,
                device,
                0.0,
                true,
                embed_size,
                batch_size,
            );
            let top = scored.into_iter().next().unwrap();
            if top.score > best_cand.score {
                let new_p = batch_pts
                    .iter()
                    .copied()
                    .find(|&(py, pp)| {
                        let n = joints.len() as f32;
                        let expected = format!("{}={:.2},{:.2},0", joints[0], py / n, pp / n);
                        top.poses.first() == Some(&expected)
                    })
                    .unwrap_or(base_p);
                best_cand = top;
                base_p = new_p;
            }
        }
        win = best_cand;
    }

    win
}
