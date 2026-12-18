#[cfg(debug_assertions)]
compile_error!("Never build debug Burn/CubeCL");

mod defringe;
mod score;
mod search;
mod segment;

use burn::tensor::{Device, FloatDType};
use image::DynamicImage;
use std::{
    env, fs,
    path::PathBuf,
    process::Command,
    time::Instant,
};

fn run_segment_only(args: &[String]) -> ! {
    let input_path = PathBuf::from(&args[2]);
    let out_path = PathBuf::from(&args[3]);
    let mut weights = PathBuf::from("/var/cache/models/general_lite.bpk");
    let mut do_defringe = false;
    let mut i = 4;
    while i < args.len() {
        match args[i].as_str() {
            "--birefnet-weights" => {
                weights = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--defringe" => {
                do_defringe = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown --segment-only arg: {other}");
                std::process::exit(1);
            }
        }
    }
    let mut device = Device::cuda(0);
    segment::configure_f32(&mut device).expect("Failed to configure F32 precision");
    let raw_rgba = image::open(&input_path)
        .expect("Failed to open input image")
        .to_rgba8();
    let seg_input = if do_defringe {
        let rgb = defringe::defringe(&DynamicImage::ImageRgba8(raw_rgba).to_rgb8());
        DynamicImage::ImageRgb8(rgb)
    } else {
        DynamicImage::ImageRgba8(raw_rgba)
    };
    let ref_rgba = segment::segment(seg_input, &weights, &device)
        .expect("Failed to segment opaque image");
    ref_rgba.save(&out_path).expect("Failed to save segmented png");
    std::process::exit(0);
}

fn main() {
    use cubecl_runtime::config::RuntimeConfig as _;
    let _ = cubecl_runtime::config::CubeClRuntimeConfig::get();
    cubecl_environment::environment::set_root("/var/cache/cubecl");

    let t_total = Instant::now();
    let args: Vec<String> = env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("--segment-only") {
        run_segment_only(&args);
    }
    if args.len() < 3 {
        eprintln!(
            "Usage: {} <model.glb> <input.png> [-o out.png] [--pose-out path.pose] [--pose-joints j1,j2] [--pose-yaw-range deg] [--pose-pitch-range deg] [--search-roll] [--vith16plus] [--embed-size 224|384] [--batch-size N] [--weights path.bpk] [--coarse-weights path.bpk] [--birefnet-weights path.bpk] [--defringe]",
            args[0]
        );
        std::process::exit(1);
    }

    let glb = PathBuf::from(&args[1]);
    let input_path = PathBuf::from(&args[2]);
    let mut output: Option<PathBuf> = None;
    let mut pose_out: Option<PathBuf> = None;
    let mut joints: Vec<String> = Vec::new();
    let mut search_opts = search::SearchOptions::default();
    let mut weights = PathBuf::from("/var/cache/models/dinov3_vith16plus_pretrain_lvd1689m.bpk");
    let mut coarse_weights = PathBuf::from("/var/cache/models/dinov3_vitl16_pretrain_lvd1689m.bpk");
    let mut birefnet_weights = PathBuf::from("/var/cache/models/general_lite.bpk");
    let mut do_defringe = false;
    let mut use_h16plus = false;
    let mut embed_size: usize = 224;
    let mut batch_size: usize = 18;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                output = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--pose-out" => {
                pose_out = Some(PathBuf::from(&args[i + 1]));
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
            "--pose-yaw-range" => {
                search_opts.pose_yaw_range = args[i + 1].parse().expect("Invalid --pose-yaw-range");
                i += 2;
            }
            "--pose-pitch-range" => {
                search_opts.pose_pitch_range = args[i + 1].parse().expect("Invalid --pose-pitch-range");
                i += 2;
            }
            "--search-roll" => {
                search_opts.search_roll = true;
                i += 1;
            }
            "--vith16plus" => {
                use_h16plus = true;
                i += 1;
            }
            "--embed-size" => {
                embed_size = args[i + 1].parse().expect("Invalid --embed-size");
                assert!(
                    embed_size == 224 || embed_size == 384,
                    "--embed-size must be 224 or 384"
                );
                i += 2;
            }
            "--weights" => {
                weights = PathBuf::from(&args[i + 1]);
                use_h16plus = true;
                i += 2;
            }
            "--coarse-weights" => {
                coarse_weights = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--birefnet-weights" => {
                birefnet_weights = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--batch-size" => {
                batch_size = args[i + 1].parse().expect("Invalid --batch-size");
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

    let tmp_dir = env::temp_dir().join(format!("glb_align_rs_{}", std::process::id()));
    fs::create_dir_all(&tmp_dir).unwrap();

    let t_seg = Instant::now();
    let raw_rgba = image::open(&input_path)
        .expect("Failed to open input image")
        .to_rgba8();
    let opaque = segment::is_opaque(&raw_rgba);
    if do_defringe && !opaque {
        eprintln!("Error: --defringe requires an opaque input image");
        std::process::exit(1);
    }

    let ref_rgba = if opaque {
        let seg_path = tmp_dir.join("seg_ref.png");
        let exe = env::current_exe().expect("Failed to get current_exe");
        let mut cmd = Command::new(exe);
        cmd.arg("--segment-only")
            .arg(&input_path)
            .arg(&seg_path)
            .arg("--birefnet-weights")
            .arg(&birefnet_weights);
        if do_defringe {
            cmd.arg("--defringe");
        }
        let status = cmd.status().expect("Failed to spawn segmentation subprocess");
        assert!(status.success(), "Segmentation subprocess failed");
        image::open(&seg_path)
            .expect("Failed to open segmented image")
            .to_rgba8()
    } else {
        raw_rgba
    };
    eprintln!("[profile] segment: {:.2?}", t_seg.elapsed());

    let mut device = Device::cuda(0);
    device
        .configure(FloatDType::BF16)
        .expect("Failed to configure BF16 precision");

    if let Some(ref out_path) = output {
        let cropped = score::crop_rgba(&ref_rgba);
        let ref_save = out_path.with_file_name(format!(
            "{}_ref.png",
            out_path.file_stem().unwrap().to_string_lossy()
        ));
        cropped.save(ref_save).unwrap();
    }

    let t_search = Instant::now();
    let win = search::search(
        &glb,
        &ref_rgba,
        &coarse_weights,
        &weights,
        use_h16plus,
        embed_size,
        &device,
        &joints,
        batch_size,
        search_opts,
    );
    eprintln!("[profile] search_total: {:.2?}", t_search.elapsed());

    if let Some(ref out_path) = output {
        let t_final = Instant::now();
        search::render_final(&glb, &win, 512, out_path);
        eprintln!("[profile] render_final: {:.2?}", t_final.elapsed());
    }

    let _ = fs::remove_dir_all(&tmp_dir);
    let pose_str = win
        .poses
        .iter()
        .map(|p| format!("--pose {p}"))
        .collect::<Vec<_>>()
        .join(" ");
    let pose_flags = if pose_str.is_empty() {
        format!("--view {} --fov {}", win.view_arg(), win.fov)
    } else {
        format!("--view {} --fov {} {}", win.view_arg(), win.fov, pose_str)
    };
    let pose_path = pose_out.unwrap_or_else(|| glb.with_extension("pose"));
    fs::write(&pose_path, format!("{pose_flags}\n")).expect("Failed to write .pose file");
    println!(
        "Best: {} (score={:.4}, IoU={:.4}, sim={:.4}) -> {}",
        pose_flags,
        win.score,
        win.iou,
        win.sim,
        pose_path.display()
    );
    eprintln!("[profile] total: {:.2?}", t_total.elapsed());
}
