//! The prefix cache's side of the Mini's rank: a pool of snapshot slots allocated once at boot, the snapshot of a slot's state after a
//! prompt chunk, and the restore that puts another slot in that state (design: the engine's `PrefixCaps`/`Backend::prefix_*`; the
//! Small's `families::inkling2::model` is the template).
//!
//! **What a snapshot of `len` tokens holds** (everything a prompt leaves behind that its pages do not carry; the forward's AttnRes
//! blocks, the message bank and the prelude's partial live in the step's buffers and are rebuilt from the token's own rows, so they
//! are not state):
//!
//! * the 40 sliding visits' rings: slot `s`'s `[ring_rows = 1,031][kv_row]` bf16 rows, whole, in visit order (position `p` is row
//!   `p mod 1031`; the 1,024 positions before `len` are the ones a later row reads, the 7 rows of slack and any row not yet written
//!   are copied along and never read: a slot's ring is not cleared at `begin_slot` either);
//! * every one of the 48 visits' three short-convolution states (the K/V stream at the KV width, the attention-output and the
//!   MoE-output streams at the hidden width, 3 raw inputs each): the prefill chunk that ended at `len` has committed them;
//! * the 8 global visits' int8 pages are NOT copied: the snapshot holds one reference to each of the `ceil(len / 256)` pages of the
//!   slot's table (all 8 visits address the same page ids), and a restore shares the full pages by reference and copies the partial
//!   last page of every global visit (K and V). A shared page is never written again through either holder: a position `< len` is
//!   written once, and every later row lands past it.
//!
//! * the pack drafter's rings and `f_rnn` when it is attached, and the trained DFlash2 draft's context rows when it is: the positions
//!   `max(0, len - 2048)..len` of its ring, K and V of every draft layer, into per-layer `[snapshots][2048][kv_heads x head_dim]` bf16
//!   buffers ([`Draft::save_window`]). No snapshot is taken while an attached drafter's context is not at `len` (a refused slot): the slot's
//!   state is left as it is rather than snapshotting a stale ring.
//!
//! The fixed bytes of a slot are [`super::super::memory::snapshot_bytes`]: 168,919,040 B of rings and 1,916,928 B of conv state, plus each
//! attached drafter's part (the pack drafter's 8,458,752 B, the DFlash2 draft's 41,943,040 B window), checked against the plan at
//! [`Inkling2LoopRank::enable_snapshots`].

use super::{draft_err, DevBuf, Inkling2LoopRank, KvError, ModelError, Pick};
use crate::draft::{Draft, LAYERS};
use crate::families::inkling2_loop::memory;
use gb_cuda::dflash2::DraftCtxLayout;
use gb_cuda::inkling2::conv;
use gb_cuda::inkling2::dspark::mini::MiniDrafter;
use gb_cuda::inkling2::dspark::SlotBook;
use gb_cuda::inkling2_attn::{LayerKind, Ring};

/// The window a sliding visit reads back: the positions before a row that its attention reaches.
const WINDOW: usize = 1024;

/// A held snapshot: the tokens it covers, the pages it holds a reference to, the pack drafter's book of the slot (None without that
/// drafter) and the DFlash2 draft's context rows (`None` without that draft).
#[derive(Clone, Debug, PartialEq, Eq)]
struct SnapMeta {
    len: usize,
    pages: Vec<u32>,
    book: Option<SlotBook>,
    /// The DFlash2 draft's rows the snapshot keeps: positions `lo..lo + n` of the slot's ring, `n <= [`DraftCtxLayout::WINDOW`].
    window: Option<(usize, usize)>,
}

/// The snapshot slots: one device buffer of `held.len()` slots of `bytes` each, and the DFlash2 draft's windows beside it (one K and one V
/// buffer per draft layer, `[slots][WINDOW][kv_heads x head_dim]` bf16, the layout [`Draft::save_window`] writes).
pub(super) struct SnapPool {
    buf: DevBuf,
    bytes: usize,
    dk: Vec<DevBuf>,
    dv: Vec<DevBuf>,
    held: Vec<Option<SnapMeta>>,
}

/// Where each part of a snapshot slot lives, in bytes.
struct Layout {
    /// One sliding visit's ring of one slot.
    ring: usize,
    kv_conv: usize,
    out_conv: usize,
    rings: usize,
    visits: usize,
    /// The pack drafter's part (its two rings and `f_rnn`, [`MiniDrafter::save_slot`]), last in the slot's own region; 0 without it.
    draft: usize,
    /// The DFlash2 draft's window (K and V of its five layers, [`Draft::window_snapshot_bytes`]); 0 without the draft.
    dflash: usize,
}

impl Layout {
    fn total(&self) -> usize {
        self.rings * self.ring + self.visits * (self.kv_conv + 2 * self.out_conv) + self.draft + self.dflash
    }

    /// Bytes of one snapshot slot's own region: the windows are per-layer buffers of the whole pool, so they are not carved from it.
    fn pool(&self) -> usize {
        self.total() - self.dflash
    }
}

/// What a slot's state is, read back for the equality tests: everything a later row of the slot depends on and nothing else.
#[derive(Debug, PartialEq, Eq)]
pub struct SlotState {
    pub len: usize,
    /// Per global visit: K then V of positions `0..len` (int8 values `[len][nkv x 128]`, then one exponent byte a (token, head)).
    pub kv: Vec<Vec<u8>>,
    /// Per sliding visit: the rows of the positions `max(0, len - 1024)..len`, in position order.
    pub rings: Vec<Vec<u8>>,
    /// Every visit's K/V, attention-output and MoE-output conv state of the slot.
    pub conv: Vec<u8>,
}

impl Inkling2LoopRank {
    fn snap_layout(&self) -> Layout {
        let shape = self.vs.shape();
        let (rings, _) = self.vs.counts();
        Layout {
            ring: Ring::bytes_for_shape(shape, 1, self.d.ring_rows),
            kv_conv: shape.slot_bytes(),
            out_conv: conv::STATE_ROWS * self.d.hidden * 2,
            rings,
            visits: self.d.visits,
            draft: if self.has_dspark() { MiniDrafter::slot_snapshot_bytes() } else { 0 },
            dflash: if self.has_dflash() { Draft::window_snapshot_bytes() as usize } else { 0 },
        }
    }

    /// Bytes of one snapshot slot (the memory model's [`memory::snapshot_bytes`]).
    pub fn snapshot_bytes(&self) -> usize {
        self.snap_layout().total()
    }

    /// Allocates `slots` snapshot slots (once) and returns the bytes of one.
    pub fn enable_snapshots(&mut self, slots: usize) -> Result<u64, ModelError> {
        if self.snaps.is_some() || slots == 0 {
            return Err(ModelError::Config(format!("inkling2_loop: snapshot slots enabled twice or with {slots} slots")));
        }
        let lay = self.snap_layout();
        let bytes = lay.total();
        let priced = memory::snapshot_bytes(&self.cfg, self.has_dspark(), self.has_dflash());
        if bytes as u64 != priced {
            return Err(ModelError::Config(format!(
                "inkling2_loop: a snapshot holds {bytes} bytes, the memory model priced {priced}"
            )));
        }
        let region = lay.pool();
        let total = slots
            .checked_mul(region)
            .ok_or_else(|| ModelError::Config(format!("inkling2_loop: {slots} snapshot slots of {region} bytes overflow")))?;
        // one K and one V buffer a draft layer, each holding every snapshot slot's window (the layout `Draft::save_window` writes); every
        // slot is written by a snapshot before a restore reads it, so they are not zeroed
        let (mut dk, mut dv) = (Vec::new(), Vec::new());
        if lay.dflash > 0 {
            let per = lay.dflash / (2 * LAYERS);
            debug_assert_eq!(per * 2 * LAYERS, lay.dflash);
            for _ in 0..LAYERS {
                dk.push(DevBuf::alloc(slots * per)?);
                dv.push(DevBuf::alloc(slots * per)?);
            }
        }
        self.snaps = Some(SnapPool { buf: DevBuf::zeroed(total)?, bytes: region, dk, dv, held: vec![None; slots] });
        Ok(bytes as u64)
    }

    /// Snapshot slots no snapshot holds.
    pub fn free_snapshots(&self) -> usize {
        self.snaps.as_ref().map_or(0, |s| s.held.iter().filter(|h| h.is_none()).count())
    }

    /// Snapshot slots a snapshot holds.
    pub fn held_snapshots(&self) -> usize {
        self.snaps.as_ref().map_or(0, |s| s.held.iter().filter(|h| h.is_some()).count())
    }

    /// Pages of the KV pool no slot and no snapshot references.
    pub fn free_pages(&self) -> usize {
        self.tables.free_blocks()
    }

    /// Copies (`save`) or restores (`!save`) `slot`'s ring, conv and output-conv state to or from snapshot slot `idx`, in the order of
    /// the module doc: the rings in visit order, each visit's three conv states, then the drafter's rings and `f_rnn`. A save returns the
    /// drafter's book; a restore sets it to `book`.
    fn move_state(&mut self, slot: usize, idx: usize, save: bool, book: Option<SlotBook>) -> Result<Option<SlotBook>, ModelError> {
        let lay = self.snap_layout();
        let st = &self.st;
        let pool = self.snaps.as_mut().expect("snapshots enabled");
        let mut off = idx * pool.bytes;
        let mut mv = |dev: &mut DevBuf, dev_off: usize, bytes: usize, off: &mut usize| -> Result<(), ModelError> {
            if save {
                pool.buf.copy_from_at(*off, dev, dev_off, bytes, st)?;
            } else {
                dev.copy_from_at(dev_off, &pool.buf, *off, bytes, st)?;
            }
            *off += bytes;
            Ok(())
        };
        for v in 0..lay.visits {
            if let Some(r) = self.vs.ring_mut(v) {
                mv(&mut r.buf, slot * lay.ring, lay.ring, &mut off)?;
            }
        }
        for v in 0..lay.visits {
            mv(&mut self.vs.conv_mut(v).buf, slot * lay.kv_conv, lay.kv_conv, &mut off)?;
            mv(&mut self.attn_state[v], slot * lay.out_conv, lay.out_conv, &mut off)?;
            mv(&mut self.mlp_state[v], slot * lay.out_conv, lay.out_conv, &mut off)?;
        }
        debug_assert_eq!(off + lay.draft, (idx + 1) * pool.bytes);
        let mut saved = None;
        if let Some(dr) = self.draft.as_mut().filter(|dr| dr.dspark.is_some()) {
            let d = &mut dr.dspark.as_mut().expect("filtered").d;
            if save {
                saved = Some(d.save_slot(slot, &mut pool.buf, off, st).map_err(draft_err)?);
            } else {
                let b = book.ok_or_else(|| ModelError::Request("a snapshot without the drafter's book restored into a drafting rank".into()))?;
                d.load_slot(slot, &pool.buf, off, b, st).map_err(draft_err)?;
            }
        }
        Ok(saved)
    }

    /// Saves the DFlash2 draft's context rows a snapshot keeps: positions `max(0, len - WINDOW)..len` of `slot`'s ring into snapshot
    /// `idx`'s per-layer buffers. `None` without the draft.
    fn save_dflash_window(&mut self, slot: usize, len: usize, idx: usize) -> Result<Option<(usize, usize)>, ModelError> {
        let (Some(pool), Some(dr)) = (self.snaps.as_mut(), self.draft.as_mut()) else { return Ok(None) };
        let Some(f) = dr.dflash2.as_mut() else { return Ok(None) };
        let lo = len.saturating_sub(DraftCtxLayout::WINDOW);
        let n = len - lo;
        f.d.save_window(slot, lo, n, &mut pool.dk, &mut pool.dv, idx, &self.st)?;
        Ok(Some((lo, n)))
    }

    /// A snapshot of `slot` after its first `len` tokens (the pending commits applied first): its state into a free snapshot slot and
    /// a reference to each of its `ceil(len / 256)` pages. Returns the snapshot slot and the pages; `None` when no slot is free.
    pub fn take_snapshot(&mut self, slot: usize, len: usize) -> Result<Option<(u32, Vec<u32>)>, ModelError> {
        self.check_slot(slot)?;
        self.apply_pending()?;
        if !self.live[slot] || self.len[slot] != len || len == 0 {
            return Err(ModelError::Request(format!(
                "a snapshot of slot {slot} at {len}: the slot holds {} tokens (live {})",
                self.len[slot], self.live[slot]
            )));
        }
        let pool = self.snaps.as_ref().ok_or_else(|| ModelError::Request("the prefix cache is not enabled".into()))?;
        let Some(idx) = pool.held.iter().position(|h| h.is_none()) else { return Ok(None) };
        let need = len.div_ceil(memory::PAGE_TOKENS as usize);
        if self.tables.blocks_of(slot).len() < need {
            return Err(ModelError::Request(format!(
                "a snapshot of slot {slot} at {len}: the slot holds {} pages, {need} needed",
                self.tables.blocks_of(slot).len()
            )));
        }
        // a drafter that is not at the snapshot's length (a slot it was refused) is no state to restore: no snapshot of it
        let unsynced = self.draft.as_ref().is_some_and(|dr| {
            (dr.dspark.is_some() && dr.len_of(Pick::Dspark, slot) != Some(len))
                || (dr.dflash2.is_some() && dr.len_of(Pick::Dflash2, slot) != Some(len))
        });
        if unsynced {
            eprintln!("rexl3 level=warn event=inkling2_loop_snapshot_skipped slot={slot} len={len} reason=\"a drafter's context is not at the snapshot's length\"");
            return Ok(None);
        }
        let book = self.move_state(slot, idx, true, None)?;
        let window = self.save_dflash_window(slot, len, idx)?;
        let pages = self.tables.retain_prefix(slot, need);
        self.snaps.as_mut().expect("checked above").held[idx] = Some(SnapMeta { len, pages: pages.clone(), book, window });
        Ok(Some((idx as u32, pages)))
    }

    /// Starts `slot` over from snapshot `snap` (its `len` tokens, its `pages`): the slot's previous pages are let go, the snapshot's full
    /// pages shared by reference, its partial last page copied into a fresh one (K and V of every global visit), its rings and conv
    /// state copied in. On an error the slot holds nothing.
    pub fn restore_prefix(&mut self, slot: usize, snap: u32, pages: &[u32], len: usize) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        self.apply_pending()?;
        let pool = self.snaps.as_ref().ok_or_else(|| ModelError::Request("the prefix cache is not enabled".into()))?;
        let (book, window) = match pool.held.get(snap as usize) {
            Some(Some(m)) if m.len == len && m.pages == pages => (m.book, m.window),
            other => {
                return Err(ModelError::Request(format!(
                    "snapshot {snap} of {len} tokens and {} pages is not held (it holds {:?})",
                    pages.len(),
                    other.as_ref().and_then(|o| o.as_ref()).map(|m| (m.len, m.pages.len()))
                )))
            }
        };
        self.end_slot(slot);
        let page = memory::PAGE_TOKENS as usize;
        let full = len / page;
        if pages.len() != len.div_ceil(page) {
            return Err(ModelError::Request(format!("snapshot {snap}: {} pages for {len} tokens", pages.len())));
        }
        self.tables.adopt_shared(slot, &pages[..full]);
        self.table_dirty = true;
        let run = (|| -> Result<(), ModelError> {
            if len % page != 0 {
                let (src, dst) = match self.tables.alloc_block(slot) {
                    Ok(b) => (pages[full] as usize, b as usize),
                    Err(KvError::OutOfPages { .. }) => {
                        return Err(ModelError::Request(format!(
                            "slot {slot}: the KV pool has no page for the restored prefix's last page"
                        )))
                    }
                    Err(e) => {
                        return Err(ModelError::Request(format!(
                            "slot {slot}: no page for the restored prefix's last page: {e:?}"
                        )))
                    }
                };
                for v in 0..self.d.visits {
                    if let Some(kv) = self.vs.pages_mut(v) {
                        let pb = kv.shape.page_bytes();
                        kv.k.copy_within(dst * pb, src * pb, pb, &self.st)?;
                        kv.v.copy_within(dst * pb, src * pb, pb, &self.st)?;
                    }
                }
                if let Some(sd) = self.draft.as_mut().and_then(|dr| dr.dspark.as_mut()) {
                    sd.d.copy_plane_page(src as u32, dst as u32, &self.st).map_err(draft_err)?;
                }
            }
            self.move_state(slot, snap as usize, false, book).map(|_| ())?;
            if let Some((lo, n)) = window {
                let (p, st) = (self.snaps.as_ref().expect("enabled"), &self.st);
                let f = self.draft.as_mut().and_then(|dr| dr.dflash2.as_mut()).ok_or_else(|| {
                    ModelError::Request("a snapshot holds the DFlash2 draft's window and this rank has no DFlash2 draft".into())
                })?;
                f.d.load_window(slot, lo, n, &p.dk, &p.dv, snap as usize, st)?;
                f.end[slot] = len;
            } else if let Some(f) = self.draft.as_mut().and_then(|dr| dr.dflash2.as_mut()) {
                // the snapshot holds no draft state (the draft was not at its length): this slot drafts nothing from it until its next
                // sequence, rather than drafting on a ring no snapshot carried
                eprintln!(
                    "rexl3 level=warn event=inkling2_loop_restore_no_draft_state slot={slot} snapshot={snap} len={len}"
                );
                f.end[slot] = 0;
            }
            Ok(())
        })();
        if let Err(e) = run {
            self.end_slot(slot);
            return Err(e);
        }
        self.len[slot] = len;
        self.live[slot] = true;
        Ok(())
    }

    /// Lets go of snapshot `snap` and its page references. A snapshot this rank does not hold has nothing to let go.
    pub fn release_prefix(&mut self, snap: u32, pages: &[u32]) {
        let Some(pool) = self.snaps.as_mut() else { return };
        match pool.held.get_mut(snap as usize) {
            Some(h @ Some(_)) if h.as_ref().is_some_and(|m| m.pages == pages) => {
                *h = None;
                self.tables.release_pages(pages);
            }
            _ => eprintln!(
                "rexl3 level=warn event=inkling2_loop_release_not_held snapshot={snap} pages={} (nothing let go)",
                pages.len()
            ),
        }
    }

    /// The state of `slot` as a later row depends on it, read back (diagnostics and the equality tests: a restored slot's state equals the
    /// state a cold prefill of the same tokens leaves). The commits of the last window are applied first.
    pub fn read_slot_state(&mut self, slot: usize) -> Result<SlotState, ModelError> {
        self.check_slot(slot)?;
        self.apply_pending()?;
        if !self.live[slot] {
            return Err(ModelError::Request(format!("slot {slot} was not begun")));
        }
        self.st.sync()?;
        let len = self.len[slot];
        let lay = self.snap_layout();
        let (mut kv, mut rings) = (Vec::new(), Vec::new());
        let page = memory::PAGE_TOKENS as usize;
        let blocks = self.tables.blocks_of(slot).to_vec();
        for v in 0..lay.visits {
            match self.vs.kind(v) {
                LayerKind::Global => {
                    let p = self.vs.pages(v).expect("a global visit has pages");
                    let (pb, exp) = (p.shape.page_bytes(), p.shape.page_exp_offset());
                    let (vals, exps) = (exp / page, (pb - exp) / page);
                    let mut out = Vec::with_capacity(2 * len * (vals + exps));
                    for pool in [&p.k, &p.v] {
                        let (mut vbytes, mut ebytes) = (Vec::with_capacity(len * vals), Vec::with_capacity(len * exps));
                        for (i, &b) in blocks.iter().enumerate() {
                            let rows = page.min(len.saturating_sub(i * page));
                            if rows == 0 {
                                break;
                            }
                            let mut a = vec![0u8; rows * vals];
                            pool.download_range(b as usize * pb, &mut a)?;
                            vbytes.extend(a);
                            let mut e = vec![0u8; rows * exps];
                            pool.download_range(b as usize * pb + exp, &mut e)?;
                            ebytes.extend(e);
                        }
                        out.extend(vbytes);
                        out.extend(ebytes);
                    }
                    kv.push(out);
                }
                LayerKind::Local => {
                    let r = self.vs.ring(v).expect("a sliding visit has a ring");
                    let row = r.shape.kv_row() * 2;
                    let mut out = Vec::new();
                    for pos in len.saturating_sub(WINDOW)..len {
                        let mut a = vec![0u8; row];
                        r.buf.download_range((slot * r.rows + pos % r.rows) * row, &mut a)?;
                        out.extend(a);
                    }
                    rings.push(out);
                }
            }
        }
        let mut conv = Vec::new();
        for v in 0..lay.visits {
            for (buf, per) in
                [(&self.vs.conv(v).buf, lay.kv_conv), (&self.attn_state[v], lay.out_conv), (&self.mlp_state[v], lay.out_conv)]
            {
                let mut a = vec![0u8; per];
                buf.download_range(slot * per, &mut a)?;
                conv.extend(a);
            }
        }
        Ok(SlotState { len, kv, rings, conv })
    }
}
