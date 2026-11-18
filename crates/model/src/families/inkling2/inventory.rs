//! What an Inkling 2 pack holds, as plain data: [`PackInventory`] (GLM's: plain tensors and EXL3 groups with their codebook,
//! bits and file offsets), read from one of two places.
//!
//! * [`from_pack`]: a pack folder. The target's shards are scanned through `model.safetensors.index.json` (the index is the
//!   authority on placement), and the DSpark drafter's `mtp.safetensors` — which the index does not list — is read from its own
//!   header and merged in under its own names (`layers.*`, `markov_head.*`, `fuse_weight`, `mask_embed`, `norm.weight`; no
//!   target tensor starts with anything but `model.`). On a DGX Spark each rank's folder holds only the expert shards of the
//!   experts it owns (`model-experts-LL-0r`, expert `E` in shard `E mod 4`), so a rank's scan names the other shards as issues
//!   and lacks their groups: [`ExpertStaging::Owned`] is how `bind` is told to expect exactly that.
//! * [`from_table`]: the compact table committed as `testdata/inkling2/tensor_inventory.tsv`, expanded to the 222,686 tensors
//!   of the real pack (222,602 indexed + 84 drafter), so the bind's refusals are tested everywhere without 290 GiB of weights.

pub use crate::families::glm::inventory::{GroupInfo, PackInventory, TensorInfo};
use gb_exl3::checkpoint::{dtype_size, read_header_checked, scan_indexed, Checkpoint};
use std::path::Path;

/// The drafter's file in the pack folder (not in the index).
pub const DRAFTER_FILE: &str = "mtp.safetensors";

/// Which routed experts a pack folder holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertStaging {
    /// Every expert of every layer (the published pack, or a folder with all 192 expert shards).
    Full,
    /// Exactly the experts the binding rank owns; any other expert present is refused as unexpected.
    Owned,
}

/// Expand the committed compact table.
pub fn from_table(text: &str) -> Result<PackInventory, String> {
    PackInventory::from_table(text)
}

/// Scan a pack folder: the indexed target shards plus the drafter's header. A group the scanner refused is kept in
/// [`PackInventory::refused`] for the bind to name.
pub fn from_pack(dir: &Path) -> Result<PackInventory, String> {
    scan(dir).map(|(_, inv)| inv)
}

/// [`from_pack`] that also returns the scan itself (the loader reads the expert groups through it).
pub fn scan(dir: &Path) -> Result<(Checkpoint, PackInventory), String> {
    let ck = scan_indexed(dir, true).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut inv = PackInventory::from_checkpoint(&ck)?;
    add_drafter(&mut inv, &dir.join(DRAFTER_FILE))?;
    Ok((ck, inv))
}

/// Merge one unindexed safetensors file's tensors into `inv` as plain tensors (the drafter is all bf16: no EXL3 group).
fn add_drafter(inv: &mut PackInventory, path: &Path) -> Result<(), String> {
    let (header, data_len, map) = read_header_checked(path).map_err(|e| e.to_string())?;
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    if inv.files.contains(&name) {
        return Err(format!("{name} is both indexed and the drafter's file"));
    }
    let file = u16::try_from(inv.files.len()).map_err(|_| "more than 65,535 shards".to_string())?;
    inv.files.push(name.clone());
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
        if inv.plain.contains_key(&tensor) || inv.groups.contains_key(tensor.rsplit_once('.').map_or("", |(p, _)| p)) {
            return Err(at("also in the indexed shards"));
        }
        inv.plain.insert(tensor, TensorInfo { file, dtype, shape, offset: 8 + header + a, bytes: b - a });
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const TABLE: &str = include_str!("../../../../../testdata/inkling2/tensor_inventory.tsv");

    #[test]
    fn the_committed_table_expands_to_the_real_packs_tensor_count() {
        let inv = from_table(TABLE).unwrap();
        // 222,602 indexed tensors (the pack's model.safetensors.index.json) + 84 in mtp.safetensors
        assert_eq!(inv.tensor_count(), 222_686);
        assert!(inv.refused.is_empty(), "{:?}", inv.refused.iter().next());
        // 48 layers x 384 experts x (gate, up, down), every one an mcg 4-bit group
        assert_eq!(inv.groups.len(), 48 * 384 * 3);
        let g = &inv.groups["model.llm.layers.0.mlp.experts.0.gate_proj"];
        assert_eq!((g.k, g.n, g.bits.twice(), g.codebook), (4608, 2304, 8, gb_exl3::Codebook::Mcg));
        let d = &inv.groups["model.llm.layers.47.mlp.experts.383.down_proj"];
        assert_eq!((d.k, d.n), (2304, 4608));
        assert!(inv.plain.contains_key("markov_head.rnn_proj.weight") && inv.plain.contains_key("model.llm.unembed.weight"));
    }

    #[test]
    fn a_drafter_header_merges_as_plain_tensors_with_their_offsets() {
        let dir = std::env::temp_dir().join(format!("rexl3-inkling2-mtp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let header = br#"{"__metadata__":{"format":"pt"},"mask_embed":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},"fuse_weight":{"dtype":"BF16","shape":[1,2],"data_offsets":[8,12]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 12]);
        std::fs::write(dir.join(DRAFTER_FILE), &bytes).unwrap();
        let mut inv = PackInventory::default();
        add_drafter(&mut inv, &dir.join(DRAFTER_FILE)).unwrap();
        assert_eq!(inv.files, vec![DRAFTER_FILE.to_string()]);
        let m = &inv.plain["mask_embed"];
        assert_eq!((m.file, m.offset, m.bytes, m.shape.clone()), (0, 8 + header.len() as u64, 8, vec![4]));
        assert_eq!(inv.plain["fuse_weight"].offset, 8 + header.len() as u64 + 8);
        // a header whose offsets do not span the dtype and shape is refused by tensor
        let bad = br#"{"mask_embed":{"dtype":"BF16","shape":[4],"data_offsets":[0,6]}}"#;
        let mut bytes = (bad.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(bad);
        bytes.extend_from_slice(&[0u8; 8]);
        std::fs::write(dir.join(DRAFTER_FILE), &bytes).unwrap();
        let e = add_drafter(&mut PackInventory::default(), &dir.join(DRAFTER_FILE)).unwrap_err();
        assert!(e.contains("`mask_embed`: data_offsets do not span"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
