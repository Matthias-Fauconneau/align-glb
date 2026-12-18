#[cfg(debug_assertions)]
compile_error!("Debug builds are disabled for Burn/CubeCL");

mod defringe;
mod score;
mod search;
mod segment;

use burn::{
    store::{BurnpackStore, ModuleSnapshot},
    tensor::Device,
};
use burn_dinov3::vit_huge_plus;
use image::DynamicImage;
use std::{
    env, fs,
    path::PathBuf,
    process::{Command, Stdio},
};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage: {} <model.glb> <input.png> [-o out.png] [--pose-joints j1,j2] [--weights path.bpk] [--birefnet-weights path.bpk] [--defringe]",
            args[0]
        );
        std::process::exit(1);
    }

    let glb = PathBuf::from(&args[1]);
    let input_path = PathBuf::from(&args[2]);
    let mut output: Option<PathBuf> = None;
    let mut joints: Vec<String> = Vec::new();
    let mut weights = PathBuf::from("/var/cache/models/dinov3_vith16plus_pretrain_lvd1689m.bpk");
    let mut birefnet_weights = PathBuf::from("/var/cache/models/general_lite.bpk");
    let mut do_defringe = false;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                output = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--pose-joints" => {
                joints = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                i += 2;
            }
            "--weights" => {
                weights = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--birefnet-weights" => {
                birefnet_weights = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--defringe" => {
                do_defringe = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(1);
            }
        }
    }

    let mut device = Device::cuda(0);
    segment::configure_f32(&mut device).expect("Failed to configure F32 precision");

    let raw_rgba = image::open(&input_path)
        .expect("Failed to open input image")
        .to_rgba8();
    let opaque = segment::is_opaque(&raw_rgba);
    if do_defringe && !opaque {
        eprintln!("Error: --defringe requires an opaque input image");
        std::process::exit(1);
    }

    let ref_rgba = if opaque {
        let seg_input = if do_defringe {
            let rgb = defringe::defringe(&DynamicImage::ImageRgba8(raw_rgba).to_rgb8());
            DynamicImage::ImageRgb8(rgb)
        } else {
            DynamicImage::ImageRgba8(raw_rgba)
        };
        segment::segment(seg_input, &birefnet_weights, &device)
            .expect("Failed to segment opaque image")
    } else {
        raw_rgba
    };

    if let Some(ref out_path) = output {
        let cropped = score::crop_rgba(&ref_rgba);
        let ref_save = out_path.with_file_name(format!(
            "{}_ref.png",
            out_path.file_stem().unwrap().to_string_lossy()
        ));
        cropped.save(ref_save).unwrap();
    }

    let (ref_mask, ref_chw) = score::prep_rgba(&ref_rgba, 128, 224);

    let mut model = vit_huge_plus(16, &device);
    let mut store = BurnpackStore::from_file(&weights);
    let res = model
        .load_from(&mut store)
        .expect("Failed to load .bpk checkpoint");
    assert!(res.missing.is_empty() && res.errors.is_empty(), "{res}");

    let ref_emb = score::embed_batch(&model, &[ref_chw], 224, &device, 1)
        .pop()
        .unwrap();

    let tmp_dir = env::temp_dir().join(format!("glb_align_rs_{}", std::process::id()));
    let win = search::search(
        &glb,
        &tmp_dir,
        &ref_mask,
        &ref_emb.0,
        &ref_emb.1,
        &model,
        &device,
        &joints,
    );

    if let Some(ref out_path) = output {
        let mut cmd = Command::new("glbviewer");
        cmd.arg(&glb)
            .args(["--view", &win.view_arg(), "--fov", &win.fov.to_string(), "--size", "512"])
            .arg("--output")
            .arg(out_path)
            .arg("-f");
        for pa in &win.poses {
            cmd.args(["--pose", pa]);
        }
        cmd.stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .unwrap();
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    let pose_str = win
        .poses
        .iter()
        .map(|p| format!("--pose {p}"))
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "Best: --view {} --fov {} {} (score={:.4}, IoU={:.4}, sim={:.4})",
        win.view_arg(),
        win.fov,
        pose_str,
        win.score,
        win.iou,
        win.sim
    );
}
