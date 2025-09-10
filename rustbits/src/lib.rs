use rayon::prelude::*;
use num_complex::Complex;
use std::f64::consts::TAU;



// --- HASKELL HOLOGRAM FUNCTIONS ---

#[unsafe(no_mangle)]
pub extern "C" fn template_coeffs(
    n: usize, w: usize, h: usize,
    coeffs: *const u8, template: *const u16, out: *mut u8
) {
    let template = unsafe { std::slice::from_raw_parts(template, w*h) };
    let n_zs = template.iter().copied().max().unwrap() as usize+1;
    let coeffs = unsafe { std::slice::from_raw_parts(coeffs, n_zs*n) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, w*h) };

    out.par_iter_mut()
        .zip(template)
        .enumerate()
        .for_each(|(i, (o, &t))| {
            let (mp_x, mp_y) = ((i%w)%n, (i/w)%n);
            let idx = t as usize*n+mp_x;

            *o = ((mp_y as u8) < coeffs[idx]) as u8;
        });
}

#[unsafe(no_mangle)]
pub extern "C" fn template_hadamard(
    n: usize, w: usize, h: usize, n_shifts: usize,
    shifts: *const i8, template: *const u16, out: *mut u8
) {
    let shifts = unsafe { std::slice::from_raw_parts(shifts, n_shifts) };
    let template = unsafe { std::slice::from_raw_parts(template, w*h) };
    let n_zs = *template.iter().max().unwrap() as usize+1;
    let out = unsafe { std::slice::from_raw_parts_mut(out, w*h*n_zs*n_shifts) };

    out.par_chunks_mut(w*h)
        .enumerate()
        .for_each(|(j, out)| {
            let pat_idx = j/n_shifts;
            let shift = shifts[j%n_shifts];

            if shift == -1 {
                out.fill(0);
            }
            else {
                for (i, (o, &t)) in out.iter_mut().zip(template).enumerate() {
                    let stripe = ((i+n-shift as usize)%w)%n < n/2;
                    let hadamard = (t & pat_idx as u16).count_ones()%2;

                    *o = (stripe as u8)^(hadamard as u8);
                }
            }
        });
}



// --- SUPERPIXEL HOLOGRAM FUNCTIONS ---

#[unsafe(no_mangle)]
pub extern "C" fn complex_values_sp(
    n: usize, magnitude: f64, out: *mut Complex<f64>
) {
    let n_values = 1 << (n*n);
    let out = unsafe { std::slice::from_raw_parts_mut(out, n_values) };
    let basis = (0..n*n)
        .map(|i| Complex::from_polar(magnitude, TAU*i as f64/(n*n) as f64))
        .collect::<Vec<Complex<f64>>>();

    out.par_iter_mut()
        .enumerate()
        .for_each(|(i, o)| {
            *o = (0..n*n)
                .map(|j| ((i >> j) & 1) as f64*basis[j])
                .sum();
        });
}

#[unsafe(no_mangle)]
pub extern "C" fn template_coeffs_sp(
    n: usize, w: usize, h: usize,
    pat_ids: *const u64, template: *const u16, out: *mut u8
) {
    let template = unsafe { std::slice::from_raw_parts(template, w*h) };
    let n_zs = template.iter().copied().max().unwrap() as usize+1;
    let pat_ids = unsafe { std::slice::from_raw_parts(pat_ids, n_zs) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, w*h) };

    out.par_iter_mut()
        .zip(template)
        .enumerate()
        .for_each(|(i, (o, &t))| {
            let (x, y) = (i%w, i/w);
            let (mp_x, mp_y) = (x%n, y%n);
            let bit_idx = mp_y+((mp_x+y/n)%n)*n;
            let binary_pat_id = pat_ids[t as usize];

            *o = ((binary_pat_id >> bit_idx) & 1) as u8;
        });
}

#[unsafe(no_mangle)]
pub extern "C" fn template_hadamard_sp(
    n: usize, w: usize, h: usize, n_shifts: usize,
    shifts: *const i8, template: *const u16, out: *mut u8
) {
    let shifts = unsafe { std::slice::from_raw_parts(shifts, n_shifts) };
    let template = unsafe { std::slice::from_raw_parts(template, w*h) };
    let n_zs = *template.iter().max().unwrap() as usize+1;
    let out = unsafe { std::slice::from_raw_parts_mut(out, w*h*n_zs*n_shifts) };

    let bit_idcs = (0..w*h)
        .map(|i| {
            let (x, y) = (i%w, i/w);
            let (mp_x, mp_y) = (x%n, y%n);
            let bit_idx = mp_y+((mp_x+y/n)%n)*n;

            bit_idx as u8
        })
        .collect::<Vec<u8>>();

    out.par_chunks_mut(w*h)
        .enumerate()
        .for_each(|(j, out)| {
            let pat_idx = j/n_shifts;
            let shift = shifts[j%n_shifts];

            if shift == -1 {
                out.fill(0);
            }
            else {
                for (i, (o, &t)) in out.iter_mut().zip(template).enumerate() {
                    let bit_idx = bit_idcs[i] as usize;
                    let stripe = (bit_idx+n*n-n*shift as usize)%(n*n) < (n*n)/2;
                    let hadamard = (t & pat_idx as u16).count_ones()%2;

                    *o = (stripe as u8)^(hadamard as u8);
                }
            }
        });
}



// --- MISCELLANEOUS HOLOGRAM UTILITIES ---

#[unsafe(no_mangle)]
pub extern "C" fn pack_bits(bytes_in: usize, imgs: *const u8, out: *mut u8) {
    let imgs = unsafe { std::slice::from_raw_parts(imgs, bytes_in) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, bytes_in/8) };

    imgs.par_chunks(8)
        .zip(out)
        .for_each(|(c, o)| {
            *o = ((c[0] & 1) << 7) | ((c[1] & 1) << 6) | ((c[2] & 1) << 5)
                | ((c[3] & 1) << 4) | ((c[4] & 1) << 3) | ((c[5] & 1) << 2)
                | ((c[6] & 1) << 1) | (c[7] & 1);
        });
}
