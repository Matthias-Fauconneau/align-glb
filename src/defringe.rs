use image::{Rgb, RgbImage};

fn sample_bilinear(ch: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let dx = x - x0 as f32;
    let dy = y - y0 as f32;

    let v00 = ch[y0 * w + x0];
    let v10 = ch[y0 * w + x1];
    let v01 = ch[y1 * w + x0];
    let v11 = ch[y1 * w + x1];

    (v00 * (1.0 - dx) + v10 * dx) * (1.0 - dy) + (v01 * (1.0 - dx) + v11 * dx) * dy
}

fn warp_radial(ch: &[f32], w: usize, h: usize, scale: f32) -> Vec<f32> {
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        let sy = cy + (y as f32 - cy) * scale;
        for x in 0..w {
            let sx = cx + (x as f32 - cx) * scale;
            out[y * w + x] = sample_bilinear(ch, w, h, sx, sy);
        }
    }
    out
}

fn find_best_scale(ch: &[f32], g: &[f32], edges: &[bool], w: usize, h: usize) -> f32 {
    let mut a = 0.995f32;
    let mut b = 1.005f32;
    let phi = 0.618_034f32;

    let loss = |s: f32| -> f32 {
        let warped = warp_radial(ch, w, h, s);
        let mut sum = 0.0;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let idx = y * w + x;
                if edges[idx] {
                    let dx = (warped[idx + 1] - g[idx + 1]) - (warped[idx - 1] - g[idx - 1]);
                    let dy = (warped[idx + w] - g[idx + w]) - (warped[idx - w] - g[idx - w]);
                    sum += dx * dx + dy * dy;
                }
            }
        }
        sum
    };

    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = loss(c);
    let mut fd = loss(d);

    for _ in 0..20 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = loss(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = loss(d);
        }
    }
    0.5 * (a + b)
}

/// Removes lateral chromatic aberration and purple fringing from an RGB image.
pub fn defringe(img: &RgbImage) -> RgbImage {
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w < 3 || h < 3 {
        return img.clone();
    }

    let mut r = vec![0.0f32; w * h];
    let mut g = vec![0.0f32; w * h];
    let mut b = vec![0.0f32; w * h];

    for (i, p) in img.pixels().enumerate() {
        r[i] = p[0] as f32;
        g[i] = p[1] as f32;
        b[i] = p[2] as f32;
    }

    let mut edges = vec![false; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            let gx = g[idx + 1] - g[idx - 1];
            let gy = g[idx + w] - g[idx - w];
            if (gx * gx + gy * gy).sqrt() > 45.0 {
                edges[idx] = true;
            }
        }
    }

    let sr = find_best_scale(&r, &g, &edges, w, h);
    let sb = find_best_scale(&b, &g, &edges, w, h);
    r = warp_radial(&r, w, h, sr);
    b = warp_radial(&b, w, h, sb);

    let mut out = RgbImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let mut min_g = g[idx];
            let mut max_g = g[idx];
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let ny = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    let nx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let gv = g[ny * w + nx];
                    min_g = min_g.min(gv);
                    max_g = max_g.max(gv);
                }
            }

            let mut rv = r[idx];
            let gv = g[idx];
            let mut bv = b[idx];

            if (max_g - min_g) > 30.0 {
                let purple_excess = (rv.min(bv) - gv).max(0.0);
                if purple_excess > 5.0 {
                    rv -= purple_excess * 0.90;
                    bv -= purple_excess * 0.90;
                }
            }

            out.put_pixel(
                x as u32,
                y as u32,
                Rgb([
                    rv.clamp(0.0, 255.0) as u8,
                    gv.clamp(0.0, 255.0) as u8,
                    bv.clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }

    out
}
