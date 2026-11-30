//! Aggregate three B map variants on the nominal quadrants of a decoded JXL
//! witness. Keep the scalar scores, quadrant sums and stream hashes in the
//! caller's study ledger. This tool writes only numerical summaries.

use std::error::Error;
use std::path::Path;
use zensim::{DiffmapOptions, DiffmapWeighting, Zensim, ZensimProfile};

fn read_reference(
    path: &str,
    width: usize,
    height: usize,
) -> Result<[Vec<f32>; 3], Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() != width * height * 3 {
        return Err("expected packed sRGB8 reference".into());
    }
    // The JXL float witness ledger uses the IEC transfer on source bytes.
    let linear: [f32; 256] =
        core::array::from_fn(|i| linear_srgb::iec::srgb_to_linear_f64(i as f64 / 255.0) as f32);
    Ok(core::array::from_fn(|channel| {
        bytes
            .as_chunks::<3>()
            .0
            .iter()
            .map(|rgb| linear[usize::from(rgb[channel])])
            .collect()
    }))
}

fn read_pfm(path: &str, width: usize, height: usize) -> Result<[Vec<f32>; 3], Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let header = format!("PF\n{width} {height}\n1.0\n");
    let pixels = bytes
        .strip_prefix(header.as_bytes())
        .ok_or("expected big-endian RGB PFM")?;
    if pixels.len() != width * height * 12 {
        return Err("invalid PFM length".into());
    }
    Ok(core::array::from_fn(|channel| {
        let start = channel * 4;
        pixels
            .chunks_exact(width * 12)
            .rev()
            .flat_map(|row| row.as_chunks::<12>().0.iter())
            .map(|rgb| f32::from_be_bytes(rgb[start..start + 4].try_into().unwrap()))
            .collect()
    }))
}

fn read_weights(path: &Path) -> Result<&'static [f32; 288], Box<dyn Error>> {
    let text = std::fs::read_to_string(path)?;
    let values = text
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<f32>, _>>()?;
    let array = values
        .try_into()
        .map_err(|_: Vec<f32>| "expected 288 linear loss weights")?;
    // DiffmapWeighting is Copy and holds borrowed static study coefficients.
    // One coefficient row lives for the duration of this command.
    Ok(Box::leak(Box::new(array)))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (args, only) = match args.as_slice() {
        [args @ .., only]
            if args.len() == 5 && matches!(only.as_str(), "stock" | "mlp" | "linear") =>
        {
            (args, Some(only.as_str()))
        }
        args => (args, None),
    };
    let [width, height, reference, candidate, weights] = args else {
        return Err("usage: b_map_regions WIDTH HEIGHT REFERENCE.rgb DECODED.pfm WEIGHTS.txt [stock|mlp|linear]".into());
    };
    let (width, height) = (width.parse::<usize>()?, height.parse::<usize>()?);
    if width < 8
        || height < 8
        || width
            .checked_mul(height)
            .and_then(|p| p.checked_mul(12))
            .is_none()
    {
        return Err("invalid witness geometry".into());
    }
    let reference = read_reference(reference, width, height)?;
    let candidate = read_pfm(candidate, width, height)?;
    let weights = read_weights(Path::new(weights))?;
    let scorer = Zensim::new(ZensimProfile::B).with_parallel(false);
    let pre = scorer.precompute_reference_linear_planar(
        reference.each_ref().map(Vec::as_slice),
        width,
        height,
        width,
    )?;
    for (name, weighting) in [
        ("stock", DiffmapWeighting::Trained),
        ("mlp", DiffmapWeighting::BScoreSensitivity),
        ("linear", DiffmapWeighting::BLinearLossSensitivity(weights)),
    ] {
        if only.is_some_and(|arm| arm != name) {
            continue;
        }
        let options = if name == "stock" {
            DiffmapOptions {
                weighting,
                include_edge_mse: true,
                include_hf: true,
                ..Default::default()
            }
        } else {
            weighting.into()
        };
        let map = scorer.compute_with_ref_and_diffmap_linear_planar(
            &pre,
            candidate.each_ref().map(Vec::as_slice),
            width,
            height,
            width,
            options,
        )?;
        let mut l1 = [0.0; 4];
        let mut fourth_powers = [0.0; 4];
        let mut count = [0; 4];
        // The quantizer receipt identifies individual transform quadrants by
        // transform center on the 8x8 grid. Our proxy bins pixels using the
        // corresponding nominal split. A transform crossing a split contributes
        // to both proxy bins, so report this as quadrant-level screening.
        let split_x = width.div_ceil(8) / 2 * 8;
        let split_y = height.div_ceil(8) / 2 * 8;
        for (y, row) in map.diffmap().chunks_exact(width).enumerate() {
            for (x, &value) in row.iter().enumerate() {
                let i = usize::from(x >= split_x) + 2 * usize::from(y >= split_y);
                let value = f64::from(value);
                l1[i] += value;
                fourth_powers[i] += value.powi(4);
                count[i] += 1;
            }
        }
        let l4 = core::array::from_fn::<_, 4, _>(|i| {
            (fourth_powers[i] / f64::from(count[i])).sqrt().sqrt()
        });
        println!(
            "{}",
            serde_json::json!({"map": name, "b": map.score(), "sum": l1, "l4": l4})
        );
    }
    Ok(())
}
