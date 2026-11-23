//! What an Inkling 2 Mini pack holds, as plain data: [`PackInventory`] (GLM's: plain tensors and EXL3 groups with their codebook,
//! bits and file offsets), read from one of two places.
//!
//! * [`from_pack`]: a pack folder. The target's shards are scanned through `model.safetensors.index.json` (the index is the
//!   authority on placement), and the drafter's `mtp.safetensors` — which the index does not list — is read from its own header and
//!   merged in under its own names (`layers.*`, `markov_head.*`, `fuse_weight`, `mask_embed`, `norm.weight`; no target tensor starts
//!   with anything but `model.`). Unlike the Small's, the Mini's drafter is EXL3 (4-bit linears): its groups are recognised by their
//!   `.trellis` and read by the same group parser as the target's.
//! * [`from_table`]: a compact table (`testdata/inkling2_loop/tensor_inventory.tsv`, derived as its README says), so the bind's
//!   refusals are tested everywhere without 14 GiB of weights.

pub use crate::families::glm::inventory::{GroupInfo, PackInventory, TensorInfo};
use gb_exl3::checkpoint::{dtype_size, parse_group, read_header_checked, scan_indexed, Checkpoint, Entry, Group};
use gb_exl3::Codebook;
use std::collections::BTreeMap;
use std::path::Path;

/// The drafter's file in the pack folder (not in the index).
pub const DRAFTER_FILE: &str = "mtp.safetensors";

/// The parts a group's tensors may carry.
const GROUP_PARTS: [&str; 6] = ["suh", "svh", "mul1", "mcg", "trellis", "bias"];

/// Expand a compact table (`PackInventory::from_table`'s format).
pub fn from_table(text: &str) -> Result<PackInventory, String> {
    PackInventory::from_table(text)
}

/// Scan a pack folder: the indexed target shards plus the drafter's header. A group the scanner refused is kept in
/// [`PackInventory::refused`] for the bind to name.
pub fn from_pack(dir: &Path) -> Result<PackInventory, String> {
    scan(dir).map(|(_, inv)| inv)
}

/// [`from_pack`] that also returns the scan itself (the loader reads the groups through it).
pub fn scan(dir: &Path) -> Result<(Checkpoint, PackInventory), String> {
    let ck = scan_indexed(dir, true).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut inv = PackInventory::from_checkpoint(&ck)?;
    add_drafter(&mut inv, &dir.join(DRAFTER_FILE))?;
    Ok((ck, inv))
}

fn group_info(g: &Group, infos: &BTreeMap<String, TensorInfo>) -> Result<GroupInfo, String> {
    let get = |p: &str| infos.get(p).cloned().ok_or_else(|| format!("{}.{p} is missing", g.prefix));
    Ok(GroupInfo {
        k: g.k,
        n: g.n,
        bits: g.bits,
        codebook: g.codebook,
        in_scales: g.in_scales,
        out_scales: g.out_scales,
        trellis: get("trellis")?,
        in_scale: get(g.in_scales)?,
        out_scale: get(g.out_scales)?,
        bias: if g.bias { Some(get("bias")?) } else { None },
        marker: if g.codebook == Codebook::Inst3 { None } else { Some(get(g.codebook.name())?) },
    })
}

/// Merge one unindexed safetensors file's tensors into `inv`: a name with a `.trellis` is an EXL3 group (parsed by the checkpoint
/// scanner's own `parse_group`; one it refuses goes to [`PackInventory::refused`]), every other tensor is plain.
fn add_drafter(inv: &mut PackInventory, path: &Path) -> Result<(), String> {
    let (header, data_len, map) = read_header_checked(path).map_err(|e| e.to_string())?;
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    if inv.files.contains(&name) {
        return Err(format!("{name} is both indexed and the drafter's file"));
    }
    let file = u16::try_from(inv.files.len()).map_err(|_| "more than 65,535 shards".to_string())?;
    inv.files.push(name.clone());
    let mut tensors: BTreeMap<String, (TensorInfo, Entry)> = BTreeMap::new();
    for (tensor, v) in map {
        let at = |m: &str| format!("{name}: `{tensor}`: {m}");
        let dtype = v.get("dtype").and_then(|d| d.as_str()).ok_or_else(|| at("no dtype"))?.to_string();
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| at("no shape"))?
            .iter()
            .map(|d| d.as_u64().map(|x| x as usize).ok_or_else(|| at("a non-integer dimension")))
            .collect::<Result<_, _>>()?;
        let off = v.get("data_offsets").and_then(|o| o.as_array()).ok_or_else(|| at("no data_offsets"))?;
        let (a, b) = match (off.first().and_then(|x| x.as_u64()), off.get(1).and_then(|x| x.as_u64())) {
            (Some(a), Some(b)) if a <= b && b <= data_len => (a, b),
            _ => return Err(at("data_offsets outside the file")),
        };
        let size = dtype_size(&dtype).ok_or_else(|| at(&format!("unknown dtype {dtype}")))?;
        if shape.iter().product::<usize>() as u64 * size != b - a {
            return Err(at("data_offsets do not span its dtype and shape"));
        }
        let info = TensorInfo { file, dtype: dtype.clone(), shape: shape.clone(), offset: 8 + header + a, bytes: b - a };
        tensors.insert(tensor, (info, Entry { file: name.clone(), dtype, shape, offsets: (a, b) }));
    }
    let prefixes: Vec<String> = tensors.keys().filter_map(|t| t.strip_suffix(".trellis").map(str::to_string)).collect();
    for prefix in &prefixes {
        let mut entries: BTreeMap<String, Entry> = BTreeMap::new();
        let mut infos: BTreeMap<String, TensorInfo> = BTreeMap::new();
        for part in GROUP_PARTS {
            if let Some((info, entry)) = tensors.remove(&format!("{prefix}.{part}")) {
                entries.insert(part.to_string(), entry);
                infos.insert(part.to_string(), info);
            }
        }
        match parse_group(prefix, &entries) {
            Ok(g) => {
                inv.groups.insert(prefix.clone(), group_info(&g, &infos)?);
            }
            Err(why) => {
                inv.refused.insert(prefix.clone(), why);
            }
        }
    }
    for (tensor, (info, _)) in tensors {
        if inv.plain.contains_key(&tensor) || inv.groups.contains_key(tensor.rsplit_once('.').map_or("", |(p, _)| p)) {
            return Err(format!("{name}: `{tensor}`: also in the indexed shards"));
        }
        inv.plain.insert(tensor, info);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The compact fixture (`testdata/inkling2_loop/README.md` says how it was derived).
    pub(crate) const TABLE: &str = include_str!("../../../../../testdata/inkling2_loop/tensor_inventory.tsv");

    fn pack_with_mtp(name: &str, header: &[u8], data: usize) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-inkling2-loop-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend(std::iter::repeat(0u8).take(data));
        std::fs::write(dir.join(DRAFTER_FILE), &bytes).unwrap();
        dir
    }

    #[test]
    fn a_drafter_header_merges_its_exl3_groups_and_plain_tensors_with_their_offsets() {
        // one 4-bit EXL3 group 128 -> 128 (trellis [8, 8, 64] int16 = 8,192 B, suh and svh 256 B each, mul1 4 B) and two plain tensors
        let header = br#"{"__metadata__":{"format":"pt"},
            "mask_embed":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},
            "fuse_weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[8,12]},
            "layers.0.mlp.up_proj.mul1":{"dtype":"I32","shape":[],"data_offsets":[12,16]},
            "layers.0.mlp.up_proj.suh":{"dtype":"F16","shape":[128],"data_offsets":[16,272]},
            "layers.0.mlp.up_proj.svh":{"dtype":"F16","shape":[128],"data_offsets":[272,528]},
            "layers.0.mlp.up_proj.trellis":{"dtype":"I16","shape":[8,8,64],"data_offsets":[528,8720]}}"#;
        let dir = pack_with_mtp("merge", header, 8720);
        let mut inv = PackInventory::default();
        add_drafter(&mut inv, &dir.join(DRAFTER_FILE)).unwrap();
        assert_eq!(inv.files, vec![DRAFTER_FILE.to_string()]);
        let base = 8 + header.len() as u64;
        let m = &inv.plain["mask_embed"];
        assert_eq!((m.file, m.offset, m.bytes, m.shape.clone()), (0, base, 8, vec![4]));
        assert_eq!(inv.plain["fuse_weight"].offset, base + 8);
        // the group is a group, not four plain tensors, and carries its own width and codebook
        assert_eq!(inv.plain.len(), 2);
        let g = &inv.groups["layers.0.mlp.up_proj"];
        assert_eq!((g.k, g.n, g.bits.twice(), g.codebook), (128, 128, 8, Codebook::Mul1));
        assert_eq!((g.trellis.offset, g.trellis.bytes), (base + 528, 8192));
        assert_eq!(g.marker.as_ref().unwrap().offset, base + 12);
        assert!(inv.refused.is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_drafter_header_with_bad_offsets_or_a_refused_group_is_named() {
        let bad = br#"{"mask_embed":{"dtype":"BF16","shape":[4],"data_offsets":[0,6]}}"#;
        let dir = pack_with_mtp("badspan", bad, 8);
        let e = add_drafter(&mut PackInventory::default(), &dir.join(DRAFTER_FILE)).unwrap_err();
        assert!(e.contains("`mask_embed`: data_offsets do not span"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
        // a trellis whose scales are missing is a refused group, not a silent plain tensor
        let header = br#"{"layers.0.mlp.up_proj.trellis":{"dtype":"I16","shape":[8,8,64],"data_offsets":[0,8192]}}"#;
        let dir = pack_with_mtp("refused", header, 8192);
        let mut inv = PackInventory::default();
        add_drafter(&mut inv, &dir.join(DRAFTER_FILE)).unwrap();
        assert!(inv.groups.is_empty() && inv.plain.is_empty());
        assert!(inv.refused["layers.0.mlp.up_proj"].contains("no input scales"), "{:?}", inv.refused);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
