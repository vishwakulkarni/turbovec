//! Bit-plane to SIMD-blocked layout repacking.
//!
//! Converts bit-plane packed codes into a layout optimised for SIMD scoring:
//! - x86: FAISS-style perm0-interleaved for AVX2 cross-lane compatibility
//! - ARM: Sequential layout for NEON

use crate::BLOCK;

const PERM0: [usize; 16] = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];

/// Decode the compact code byte for one vector and byte group directly from
/// the bit-plane representation.
#[inline]
fn decode_group_byte(
    packed_codes: &[u8],
    vec_idx: usize,
    group: usize,
    bits: usize,
    dim: usize,
) -> u8 {
    let bytes_per_plane = dim / 8;
    let bytes_per_row = bits * bytes_per_plane;
    let codes_per_byte = 8 / bits;
    let dim_start = group * codes_per_byte;
    let row_start = vec_idx * bytes_per_row;
    let mut byte_val = 0u8;

    for c in 0..codes_per_byte {
        let coord = dim_start + c;
        let byte_in_plane = coord / 8;
        let bit_in_byte = 7 - (coord % 8);
        let mask = 1u8 << bit_in_byte;
        let mut code = 0u8;

        for plane in 0..bits {
            let plane_byte = packed_codes[row_start + plane * bytes_per_plane + byte_in_plane];
            if plane_byte & mask != 0 {
                code |= 1 << plane;
            }
        }

        // Three-bit codes leave the upper nibble unused because two complete
        // three-bit codes fit in a byte; search kernels consume them as nibbles.
        let shift = if bits == 3 {
            (codes_per_byte - 1 - c) * 4
        } else {
            (codes_per_byte - 1 - c) * bits
        };
        byte_val |= code << shift;
    }

    byte_val
}

/// Repack bit-plane codes into SIMD-blocked layout.
/// Returns (blocked_codes, n_blocks).
pub fn repack(
    packed_codes: &[u8],
    n_vectors: usize,
    bits: usize,
    dim: usize,
) -> (Vec<u8>, usize) {
    let codes_per_byte = 8 / bits;
    let n_byte_groups = dim / codes_per_byte;
    let n_blocks = (n_vectors + BLOCK - 1) / BLOCK;
    let blocked_size = n_blocks * n_byte_groups * BLOCK;

    let blocked = pack_blocked(
        packed_codes,
        n_vectors,
        n_blocks,
        n_byte_groups,
        blocked_size,
        bits,
        dim,
    );
    (blocked, n_blocks)
}

#[cfg(target_arch = "x86_64")]
fn pack_blocked(
    packed_codes: &[u8],
    n: usize,
    n_blocks: usize,
    n_byte_groups: usize,
    blocked_size: usize,
    bits: usize,
    dim: usize,
) -> Vec<u8> {
    // FAISS layout: split each byte into hi/lo nibbles, interleave with perm0.
    // Decode directly into the final blocked allocation instead of first
    // materialising one heap-allocated byte vector per database vector.
    let mut blocked = vec![0u8; blocked_size];
    for block_idx in 0..n_blocks {
        let base_vec = block_idx * BLOCK;
        for group in 0..n_byte_groups {
            let out_offset = (block_idx * n_byte_groups + group) * BLOCK;
            for j in 0..16 {
                let va = base_vec + PERM0[j];
                let vb = va + 16;
                let ba = if va < n {
                    decode_group_byte(packed_codes, va, group, bits, dim)
                } else {
                    0
                };
                let bb = if vb < n {
                    decode_group_byte(packed_codes, vb, group, bits, dim)
                } else {
                    0
                };
                blocked[out_offset + j] = (ba >> 4) | ((bb >> 4) << 4);
                blocked[out_offset + 16 + j] = (ba & 0x0F) | ((bb & 0x0F) << 4);
            }
        }
    }
    blocked
}

/// Inverse of the `PERM0` permutation used by the x86 `pack_blocked`:
/// `INV_PERM0[lane] == j` such that `PERM0[j] == lane`, for `lane` in 0..16.
// Used by the x86 scalar fallback and by the round-trip test on every arch.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) const INV_PERM0: [usize; 16] =
    [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15];

/// Reconstruct the *sequential* code byte for vector `lane` (0..32) of a
/// block group from the x86 `PERM0`-interleaved hi/lo-nibble layout that the
/// x86 [`pack_blocked`] produces. `group_off` is the byte offset of the group
/// within `blocked` (i.e. `block_offset + g * BLOCK`).
///
/// The x86 SIMD kernels read that interleaved layout natively, but the scalar
/// fallback ([`crate::search::score_query_into_heap`]) decodes one sequential
/// byte per vector. Without this de-interleave the scalar path — taken on
/// pre-AVX2 x86 / VMs without AVX2 — read the wrong bytes and returned
/// silently-wrong top-k results (issue #106). The returned byte is identical
/// to what the non-x86 sequential layout stores directly: high nibble = the
/// vector's "hi" code, low nibble = its "lo" code.
#[inline]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn deinterleave_x86_code_byte(blocked: &[u8], group_off: usize, lane: usize) -> u8 {
    let j = INV_PERM0[lane & 15];
    let hi_plane = blocked[group_off + j]; // byte holding hi-nibbles of two vectors
    let lo_plane = blocked[group_off + 16 + j]; // byte holding lo-nibbles
    let (hi, lo) = if lane < 16 {
        (hi_plane & 0x0F, lo_plane & 0x0F)
    } else {
        (hi_plane >> 4, lo_plane >> 4)
    };
    (hi << 4) | lo
}

#[cfg(not(target_arch = "x86_64"))]
fn pack_blocked(
    packed_codes: &[u8],
    n: usize,
    n_blocks: usize,
    n_byte_groups: usize,
    blocked_size: usize,
    bits: usize,
    dim: usize,
) -> Vec<u8> {
    // Sequential layout: decode directly into the final blocked allocation.
    let mut blocked = vec![0u8; blocked_size];
    for block_idx in 0..n_blocks {
        let base_vec = block_idx * BLOCK;
        for group in 0..n_byte_groups {
            let out_offset = (block_idx * n_byte_groups + group) * BLOCK;
            for lane in 0..BLOCK {
                let vec_idx = base_vec + lane;
                if vec_idx < n {
                    blocked[out_offset + lane] =
                        decode_group_byte(packed_codes, vec_idx, group, bits, dim);
                }
            }
        }
    }
    blocked
}

#[cfg(test)]
mod tests {
    use super::{deinterleave_x86_code_byte, repack, BLOCK, PERM0};

    fn reference_repack(
        packed_codes: &[u8],
        n_vectors: usize,
        bits: usize,
        dim: usize,
    ) -> (Vec<u8>, usize) {
        let bytes_per_plane = dim / 8;
        let codes_per_byte = 8 / bits;
        let n_byte_groups = dim / codes_per_byte;
        let n_blocks = (n_vectors + BLOCK - 1) / BLOCK;
        let blocked_size = n_blocks * n_byte_groups * BLOCK;
        let bytes_per_row = bits * bytes_per_plane;

        let mut codes_flat = vec![vec![0u8; n_byte_groups]; n_vectors];
        for vec_idx in 0..n_vectors {
            for group in 0..n_byte_groups {
                let dim_start = group * codes_per_byte;
                let mut byte_val = 0u8;
                for c in 0..codes_per_byte {
                    let coord = dim_start + c;
                    let byte_in_plane = coord / 8;
                    let bit_in_byte = 7 - (coord % 8);
                    let mask = 1u8 << bit_in_byte;
                    let mut code = 0u8;
                    for plane in 0..bits {
                        let plane_byte = packed_codes
                            [vec_idx * bytes_per_row + plane * bytes_per_plane + byte_in_plane];
                        if plane_byte & mask != 0 {
                            code |= 1 << plane;
                        }
                    }
                    let shift = if bits == 3 {
                        (codes_per_byte - 1 - c) * 4
                    } else {
                        (codes_per_byte - 1 - c) * bits
                    };
                    byte_val |= code << shift;
                }
                codes_flat[vec_idx][group] = byte_val;
            }
        }

        let mut blocked = vec![0u8; blocked_size];
        for block_idx in 0..n_blocks {
            let base_vec = block_idx * BLOCK;
            for group in 0..n_byte_groups {
                let out_offset = (block_idx * n_byte_groups + group) * BLOCK;
                #[cfg(target_arch = "x86_64")]
                for j in 0..16 {
                    let va = base_vec + PERM0[j];
                    let vb = va + 16;
                    let ba = if va < n_vectors { codes_flat[va][group] } else { 0 };
                    let bb = if vb < n_vectors { codes_flat[vb][group] } else { 0 };
                    blocked[out_offset + j] = (ba >> 4) | ((bb >> 4) << 4);
                    blocked[out_offset + 16 + j] = (ba & 0x0F) | ((bb & 0x0F) << 4);
                }
                #[cfg(not(target_arch = "x86_64"))]
                for lane in 0..BLOCK {
                    let vec_idx = base_vec + lane;
                    if vec_idx < n_vectors {
                        blocked[out_offset + lane] = codes_flat[vec_idx][group];
                    }
                }
            }
        }

        (blocked, n_blocks)
    }

    #[test]
    fn repack_matches_allocation_heavy_reference() {
        for bits in [2usize, 3, 4] {
            for dim in [8usize, 16, 24, 32, 64] {
                if dim % (8 / bits) != 0 {
                    continue;
                }
                for n_vectors in [0usize, 1, 15, 31, 32, 33, 65] {
                    let bytes_per_row = bits * (dim / 8);
                    let mut packed_codes = vec![0u8; n_vectors * bytes_per_row];
                    let mut state = 0x1234_5678u32;
                    for byte in &mut packed_codes {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        *byte = (state >> 24) as u8;
                    }

                    assert_eq!(
                        repack(&packed_codes, n_vectors, bits, dim),
                        reference_repack(&packed_codes, n_vectors, bits, dim),
                        "bits={bits}, dim={dim}, n_vectors={n_vectors}",
                    );
                }
            }
        }
    }

    /// Pack one 32-vector block exactly as the x86 `pack_blocked` does, then
    /// verify `deinterleave_x86_code_byte` recovers each vector's sequential
    /// code byte. This validates the issue-#106 scalar-fallback fix on every
    /// architecture (including ARM, where the x86 search path can't run) by
    /// exercising the layout math directly.
    #[test]
    fn deinterleave_x86_recovers_sequential_code_bytes() {
        let n_byte_groups = 5usize;
        // Deterministic pseudo-random code bytes for 32 vectors.
        let mut codes_flat = vec![vec![0u8; n_byte_groups]; BLOCK];
        let mut s = 0x1234_5678u32;
        for row in &mut codes_flat {
            for byte in row {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *byte = (s >> 24) as u8;
            }
        }

        let mut blocked = vec![0u8; n_byte_groups * BLOCK];
        for group in 0..n_byte_groups {
            let out_offset = group * BLOCK;
            for j in 0..16 {
                let ba = codes_flat[PERM0[j]][group];
                let bb = codes_flat[PERM0[j] + 16][group];
                blocked[out_offset + j] = (ba >> 4) | ((bb >> 4) << 4);
                blocked[out_offset + 16 + j] = (ba & 0x0F) | ((bb & 0x0F) << 4);
            }
        }

        for group in 0..n_byte_groups {
            for lane in 0..BLOCK {
                assert_eq!(
                    deinterleave_x86_code_byte(&blocked, group * BLOCK, lane),
                    codes_flat[lane][group],
                    "mismatch at lane {lane}, group {group}",
                );
            }
        }
    }
}
