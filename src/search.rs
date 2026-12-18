use crate::score::{Candidate, RenderedView, score_candidates};
use burn::tensor::Device;
use burn_dinov3::DinoVisionTransformer;
use std::{
    collections::HashSet,
    fs,
    path::Path,
    process::{Command, Stdio},
};

const BEAM_K: usize = 3;

fn wrap_yaw(y: f32) -> f32 {
    (y + 180.0).rem_euclid(360.0) - 180.0
}

fn parse_nums(stem: &str) -> Vec<f32> {
    let mut nums = Vec::new();
    let mut cur = String::new();
    for ch in stem.chars() {
        if ch.is_ascii_digit() || ch == '.' || (ch == '-' && cur.is_empty()) {
            cur.push(ch);
        } else if !cur.is_empty() && cur != "-" {
            if let Ok(v) = cur.parse::<f32>() {
                nums.push(v);
            }
            cur.clear();
        } else {
            cur.clear();
        }
    }
    if !cur.is_empty() && cur != "-" {
        if let Ok(v) = cur.parse::<f32>() {
            nums.push(v);
        }
    }
    nums
}

pub fn render_views(
    glb: &Path,
    views: &[(f32, f32, f32)],
    out_dir: &Path,
    size: u32,
    fov: f32,
    poses: &[String],
) -> Vec<RenderedView> {
    fs::create_dir_all(out_dir).unwrap();
    let mut cmd = Command::new("glbviewer");
    cmd.arg(glb)
        .args(["--size", &size.to_string(), "--msaa", "1", "--mode", "lit"])
        .arg("--output")
        .arg(out_dir.join("v_{view}.png"))
        .arg("-f")
        .args(["--fov", &format!("{fov}")]);

    for p in poses {
        cmd.args(["--pose", p]);
    }
    for (y, p, r) in views {
        cmd.args(["--view", &format!("{y},{p},{r}")]);
    }

    let status = cmd
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("Failed to run glbviewer");
    assert!(status.success(), "glbviewer exited with error");

    let mut rendered = Vec::new();
    for entry in fs::read_dir(out_dir).unwrap().flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("png") {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let nums = parse_nums(stem);
            if nums.len() >= 2 {
                let r = if nums.len() >= 3 { nums[2] } else { 0.0 };
                rendered.push(RenderedView {
                    yaw: nums[0],
                    pitch: nums[1],
                    roll: r,
                    fov,
                    poses: poses.to_vec(),
                    path: p,
                });
            }
        }
    }
    rendered
}

pub fn search(
    glb: &Path,
    tmp_dir: &Path,
    ref_mask: &[bool],
    ref_cls: &[f32],
    ref_pat: &[f32],
    model: &DinoVisionTransformer,
    device: &Device,
    joints: &[String],
) -> Candidate {
    // Stage 1: Coarse 360° Yaw + Pitch sweep
    let mut c_views = Vec::new();
    for y in (-160..=180).step_by(20) {
        for p in [-15.0, 0.0, 15.0] {
            c_views.push((y as f32, p, 0.0));
        }
    }
    let c_rend = render_views(glb, &c_views, &tmp_dir.join("c"), 224, 25.0, &[]);
    let mut beam = score_candidates(ref_mask, ref_cls, ref_pat, model, &c_rend, device, 0.55, false);
    beam.truncate(BEAM_K);

    // Stage 2: Adaptive top-K beam refinement with halving steps
    let step_schedule = [(10.0f32, 8.0f32, 10.0f32), (5.0, 4.0, 5.0), (2.0, 2.0, 2.0)];
    for (level, (sy, sp, sr)) in step_schedule.into_iter().enumerate() {
        let mut seen = HashSet::new();
        let mut f_views = Vec::new();
        for cand in &beam {
            for dy in [-sy, 0.0, sy] {
                for dp in [-sp, 0.0, sp] {
                    for dr in [-sr, 0.0, sr] {
                        let y = wrap_yaw(cand.yaw + dy);
                        let p = (cand.pitch + dp).clamp(-85.0, 85.0);
                        let r = cand.roll + dr;
                        let key = (
                            (y * 10.0).round() as i32,
                            (p * 10.0).round() as i32,
                            (r * 10.0).round() as i32,
                        );
                        if seen.insert(key) {
                            f_views.push((y, p, r));
                        }
                    }
                }
            }
        }
        let f_rend = render_views(glb, &f_views, &tmp_dir.join(format!("f_{level}")), 256, 25.0, &[]);
        beam = score_candidates(ref_mask, ref_cls, ref_pat, model, &f_rend, device, 0.55, false);
        beam.truncate(BEAM_K);
    }

    // Stage 3: Telephoto FOV sweep across top-K beam
    let mut fov_rend = Vec::new();
    let fov_views: Vec<(f32, f32, f32)> = beam.iter().map(|c| (c.yaw, c.pitch, c.roll)).collect();
    for (idx, fov) in [12.0, 18.0, 25.0, 35.0, 45.0].into_iter().enumerate() {
        fov_rend.extend(render_views(
            glb,
            &fov_views,
            &tmp_dir.join(format!("fov_{idx}")),
            256,
            fov,
            &[],
        ));
    }
    let mut win = score_candidates(ref_mask, ref_cls, ref_pat, model, &fov_rend, device, 0.55, false)
        .remove(0);

    // Stage 4: Optional joint pose sweep (pure DINOv3 CLS + spatial patch similarity)
    if !joints.is_empty() {
        let mut p_rend = Vec::new();
        let n = joints.len() as f32;
        let mut idx = 0;
        for py in [-50.0, -35.0, -20.0, -10.0, 0.0, 10.0, 20.0, 35.0, 50.0] {
            for pp in [-25.0, -12.0, 0.0, 12.0, 25.0] {
                let pa: Vec<String> = joints
                    .iter()
                    .map(|j| format!("{j}={},{},0", py / n, pp / n))
                    .collect();
                p_rend.extend(render_views(
                    glb,
                    &[(win.yaw, win.pitch, win.roll)],
                    &tmp_dir.join(format!("p_{idx}")),
                    256,
                    win.fov,
                    &pa,
                ));
                idx += 1;
            }
        }
        win = score_candidates(ref_mask, ref_cls, ref_pat, model, &p_rend, device, 0.0, true)
            .remove(0);
    }

    win
}
