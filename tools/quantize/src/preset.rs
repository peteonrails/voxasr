//! Quantization presets (`f16`, `q8_0`, `q6_k`, `q4_k_m`), tensor dtype
//! selection rules, and stacked sibling grouping so `voxasr-core`'s
//! `load::mat_from` keeps zero-copy views on stacked QKV/KV/gate+up weights.

use std::collections::HashMap;
use voxasr_core::gguf::{TensorInfo, TYPE_F16, TYPE_F32, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    F16,
    Q8_0,
    Q6K,
    Q4KM,
}

impl Preset {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "f16" => Ok(Preset::F16),
            "q8_0" | "q8" => Ok(Preset::Q8_0),
            "q6_k" | "q6k" => Ok(Preset::Q6K),
            "q4_k_m" | "q4km" => Ok(Preset::Q4KM),
            _ => Err(format!("unknown preset {:?} (expected f16, q8_0, q6_k, q4_k_m)", s)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Preset::F16 => "f16",
            Preset::Q8_0 => "q8_0",
            Preset::Q6K => "q6_k",
            Preset::Q4KM => "q4_k_m",
        }
    }
}

/// Extract the first numeric layer/block index from a tensor name
/// (e.g. `enc.blocks.12.ff1.linear2.weight` -> `Some(12)`).
pub fn layer_index(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split('.').collect();
    for w in parts.windows(2) {
        if matches!(w[0], "blocks" | "layers" | "blk" | "encoders" | "tp_encoders") {
            if let Ok(idx) = w[1].parse::<usize>() {
                return Some(idx);
            }
        }
    }
    None
}

/// True if this tensor is a pointwise 1x1 conv stored as `[1, cols, rows]`
/// with `cols % 256 == 0`.
fn is_quantizable_pointwise(t: &TensorInfo) -> bool {
    t.dims.len() == 3
        && t.dims[0] == 1
        && t.name.contains("pointwise")
        && t.dims[1] % 256 == 0
}

fn is_sensitive_head(arch: &str, name: &str) -> bool {
    if name.starts_with("vad.")
        || name.contains("pos_bias_")
        || name.contains("pos_enc")
        || name.contains("pos_emb")
        || name.contains("mel_filter")
    {
        return true;
    }
    if arch == "ecapa_tdnn" && (name == "fc.weight" || name.ends_with(".fc.weight")) {
        return true;
    }
    if arch == "xlmr_punct" && name.starts_with("head.") {
        return true;
    }
    false
}

fn is_embedding_or_head(name: &str) -> bool {
    name.contains("embed")
        || name.contains("emb.")
        || name.contains("token_embd")
        || name.contains("lm_head")
        || name == "output.weight"
        || name.ends_with(".output.weight")
        || name.contains("joint.out")
        || name.contains("ctc.out")
        || name.ends_with(".proj.weight")
}

fn is_v_proj(name: &str) -> bool {
    name.contains("v_proj")
        || name.ends_with(".linear_v.weight")
        || name.ends_with(".attn.v.weight")
        || name.ends_with(".self_attn.v.weight")
        || name.ends_with(".cross_attn.v.weight")
}

fn is_ff_down(name: &str) -> bool {
    name.contains("ff_down")
        || name.contains("down_proj")
        || name.ends_with(".ff1.linear2.weight")
        || name.ends_with(".ff2.linear2.weight")
        || name.ends_with(".ff.out.weight")
        || name.ends_with(".fc2.weight")
        || name.ends_with(".w_2.weight")
}

/// Choose the target GGUF dtype for a single tensor before sibling-group
/// unification.
pub fn choose_tensor_dtype(preset: Preset, arch: &str, t: &TensorInfo) -> u32 {
    let keep_unquantized_dtype = if t.dtype == TYPE_F16 { TYPE_F16 } else { TYPE_F32 };

    // 1D tensors (biases, norms, CMVN, tables) always stay unquantized.
    if t.dims.len() <= 1 {
        return keep_unquantized_dtype;
    }

    // Small/sensitive heads always stay F32 or F16.
    if is_sensitive_head(arch, &t.name) {
        return keep_unquantized_dtype;
    }

    // Convolutions: keep unquantized (F32/F16) so 3D/4D conv loaders keep
    // exact expected dtypes, except `[1, cols, rows]` pointwise convs with
    // `cols % 256 == 0`.
    let pointwise_ok = is_quantizable_pointwise(t);
    if !pointwise_ok
        && (t.dims.len() >= 3 || t.name.contains("conv") || t.name.contains("fsmn"))
    {
        return keep_unquantized_dtype;
    }

    let k = if pointwise_ok { t.dims[1] } else { t.dims[0] };

    match preset {
        Preset::F16 => TYPE_F16,
        Preset::Q8_0 => {
            if k % 32 == 0 {
                TYPE_Q8_0
            } else {
                TYPE_F16
            }
        }
        Preset::Q6K => {
            if k % 256 == 0 {
                TYPE_Q6_K
            } else if k % 32 == 0 {
                TYPE_Q8_0
            } else {
                TYPE_F16
            }
        }
        Preset::Q4KM => {
            let half_layer = layer_index(&t.name).is_none_or(|i| i % 2 == 0);
            let elevate = is_embedding_or_head(&t.name)
                || (half_layer && (is_v_proj(&t.name) || is_ff_down(&t.name)));
            if k % 256 == 0 {
                if elevate {
                    TYPE_Q6_K
                } else {
                    TYPE_Q4_K
                }
            } else if k % 32 == 0 {
                TYPE_Q8_0
            } else {
                TYPE_F16
            }
        }
    }
}

fn precision_rank(dtype: u32) -> u8 {
    match dtype {
        TYPE_Q4_K => 1,
        TYPE_Q6_K => 2,
        TYPE_Q8_0 => 3,
        TYPE_F16 => 4,
        TYPE_F32 => 5,
        _ => 0,
    }
}

/// A planned output tensor: index in the input GGUF + target dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedTensor {
    pub input_index: usize,
    pub target_dtype: u32,
}

/// Detect stacked sibling groups (`linear_q/k/v`, `q/k/v`, `k/v`, `q/k`,
/// `gate_proj/up_proj`), unify each group's target dtype, and reorder output
/// tensors so siblings are adjacent in canonical order.
pub fn plan_tensors(preset: Preset, arch: &str, tensors: &[TensorInfo]) -> Vec<PlannedTensor> {
    let mut name_to_idx: HashMap<&str, usize> = HashMap::with_capacity(tensors.len());
    for (i, t) in tensors.iter().enumerate() {
        name_to_idx.insert(t.name.as_str(), i);
    }

    let mut target_dtypes: Vec<u32> = tensors
        .iter()
        .map(|t| choose_tensor_dtype(preset, arch, t))
        .collect();

    // Identify sibling groups: map each member's index -> group id.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut member_group: Vec<Option<usize>> = vec![None; tensors.len()];

    let try_register = |members: Vec<usize>,
                        groups: &mut Vec<Vec<usize>>,
                        member_group: &mut [Option<usize>]| {
        if members.len() < 2 {
            return;
        }
        if members.iter().any(|&idx| member_group[idx].is_some()) {
            return;
        }
        // Only group tensors with matching shape (same dims).
        let dims0 = &tensors[members[0]].dims;
        if !members.iter().all(|&idx| &tensors[idx].dims == dims0) {
            return;
        }
        let gid = groups.len();
        for &idx in &members {
            member_group[idx] = Some(gid);
        }
        groups.push(members);
    };

    for (i, t) in tensors.iter().enumerate() {
        if member_group[i].is_some() {
            continue;
        }
        if let Some(prefix) = t.name.strip_suffix(".linear_q.weight") {
            let k_name = format!("{}.linear_k.weight", prefix);
            let v_name = format!("{}.linear_v.weight", prefix);
            if let (Some(&ki), Some(&vi)) = (name_to_idx.get(k_name.as_str()), name_to_idx.get(v_name.as_str())) {
                try_register(vec![i, ki, vi], &mut groups, &mut member_group);
            }
        } else if let Some(prefix) = t.name.strip_suffix(".q.weight") {
            let k_name = format!("{}.k.weight", prefix);
            let v_name = format!("{}.v.weight", prefix);
            if let Some(&ki) = name_to_idx.get(k_name.as_str()) {
                if let Some(&vi) = name_to_idx.get(v_name.as_str()) {
                    try_register(vec![i, ki, vi], &mut groups, &mut member_group);
                } else {
                    try_register(vec![i, ki], &mut groups, &mut member_group);
                }
            }
        } else if let Some(prefix) = t.name.strip_suffix(".k.weight") {
            let q_name = format!("{}.q.weight", prefix);
            let v_name = format!("{}.v.weight", prefix);
            if !name_to_idx.contains_key(q_name.as_str()) {
                if let Some(&vi) = name_to_idx.get(v_name.as_str()) {
                    try_register(vec![i, vi], &mut groups, &mut member_group);
                }
            }
        } else if let Some(prefix) = t.name.strip_suffix(".gate_proj.weight") {
            let u_name = format!("{}.up_proj.weight", prefix);
            if let Some(&ui) = name_to_idx.get(u_name.as_str()) {
                try_register(vec![i, ui], &mut groups, &mut member_group);
            }
        }
    }

    // Unify dtype within each sibling group (pick highest-precision member).
    for group in &groups {
        let mut best_dtype = target_dtypes[group[0]];
        for &idx in &group[1..] {
            if precision_rank(target_dtypes[idx]) > precision_rank(best_dtype) {
                best_dtype = target_dtypes[idx];
            }
        }
        for &idx in group {
            target_dtypes[idx] = best_dtype;
        }
    }

    // Emit tensors in original order, placing each sibling group contiguously
    // when its first member is reached.
    let mut emitted = vec![false; tensors.len()];
    let mut plan = Vec::with_capacity(tensors.len());
    for i in 0..tensors.len() {
        if emitted[i] {
            continue;
        }
        if let Some(gid) = member_group[i] {
            for &idx in &groups[gid] {
                if !emitted[idx] {
                    emitted[idx] = true;
                    plan.push(PlannedTensor {
                        input_index: idx,
                        target_dtype: target_dtypes[idx],
                    });
                }
            }
        } else {
            emitted[i] = true;
            plan.push(PlannedTensor {
                input_index: i,
                target_dtype: target_dtypes[i],
            });
        }
    }

    plan
}
