//! The prefix cache through the real engine on a simulated rank (the host half of cached == uncached): the engine's index, cut planner,
//! budget and eviction drive [`Inkling2LoopBackend`], whose rank here keeps the Mini's state with the same structure and none of its
//! arithmetic:
//!
//! * the pages: a token per position in a pool of 256-token pages shared by reference (a real [`KvTables`], so the reference counts
//!   are the engine's), read by every row for every earlier position;
//! * the ring: the token at position `p` in row `p mod 1031`, read for the 1,024 positions before a row, never cleared at `begin_slot`
//!   and started from stale garbage, as the device's is;
//! * the conv state: a chain hash of every row the slot has seen.
//!
//! A row's candidates are a hash of all three, so a reply is the same bytes only when the restored state is exactly the state the
//! prefill leaves. Every part of the restore has a mutant ([`Mutant`]) that breaks it, and the scenario must then fail.

use super::*;
use crate::kvtables::KvTables;
use gb_engine::{CutPolicy, Engine, EngineConfig, NoDrafts, Output, PrefixConfig, Request};
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};
use std::cell::RefCell;
use std::rc::Rc;

const VOCAB: usize = 200_064;
const PAGE: usize = 256;
const RING: usize = 1031;
const WINDOW: usize = 1024;
const SLOTS: usize = 4;
const SNAP_BYTES: u64 = 170_835_968;
const TAIL: usize = 8;

fn mix(a: u64, b: u64) -> u64 {
    let mut x = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 29)
}

/// What the rank gets wrong, to prove each part of the restore is load-bearing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mutant {
    None,
    /// The ring is not copied back.
    SkipRing,
    /// The partial last page is not copied into the fresh page.
    SkipPartialPage,
    /// The conv state (the chain) is not copied back.
    SkipChain,
    /// Every restore fails (the engine must prefill cold).
    FailRestore,
    /// Every snapshot fails recoverably (nothing is cached).
    FailSnapshot,
}

struct Snap {
    len: usize,
    chain: u64,
    ring: Vec<u32>,
    pages: Vec<u32>,
}

struct Sim {
    mutant: Mutant,
    live: Vec<bool>,
    len: Vec<usize>,
    chain: Vec<u64>,
    ring: Vec<Vec<u32>>,
    page_tokens: Vec<Vec<u32>>,
    tables: KvTables,
    snaps: Vec<Option<Snap>>,
    /// The window in flight per slot: the chain after each of its rows.
    windows: Vec<Option<Vec<u64>>>,
    partial_page_copies: usize,
    restores: usize,
}

#[derive(Clone)]
struct SimRank(Rc<RefCell<Sim>>);

impl Sim {
    fn new(mutant: Mutant, pages: usize) -> Self {
        // stale garbage in every ring row and page token: nothing is read before it is written, so a rank that does is wrong
        let stale = |seed: u64, n: usize| (0..n).map(|i| 1000 + (mix(seed, i as u64) % 9000) as u32).collect::<Vec<u32>>();
        Sim {
            mutant,
            live: vec![false; SLOTS],
            len: vec![0; SLOTS],
            chain: vec![0; SLOTS],
            ring: (0..SLOTS).map(|s| stale(s as u64, RING)).collect(),
            page_tokens: (0..pages).map(|p| stale(100 + p as u64, PAGE)).collect(),
            tables: KvTables::new(pages, SLOTS, 64),
            snaps: Vec::new(),
            windows: vec![None; SLOTS],
            partial_page_copies: 0,
            restores: 0,
        }
    }

    /// The row at `pos`'s candidates: every earlier position through the pages (the global visits), the window through the ring (the
    /// sliding ones), and the conv chain.
    fn candidates_of(&self, slot: usize, chain: u64, pos: usize) -> (Vec<i32>, Vec<f32>) {
        let blocks = self.tables.blocks_of(slot);
        let mut h = mix(chain, 0xC0FFEE);
        for p in 0..=pos {
            h = mix(h, self.page_tokens[blocks[p / PAGE] as usize][p % PAGE] as u64);
        }
        for p in (pos + 1).saturating_sub(WINDOW)..=pos {
            h = mix(h, 0x1234 ^ self.ring[slot][p % RING] as u64);
        }
        let ids = (0..64).map(|i| (((h >> 7) as usize + i * 239) % VOCAB) as i32).collect();
        (ids, (0..64).map(|i| 64.0 - i as f32).collect())
    }

    fn write_row(&mut self, slot: usize, pos: usize, token: u32) -> Result<(), ModelError> {
        self.tables.ensure(slot, pos + 1).map_err(|e| ModelError::Request(format!("{e:?}")))?;
        let block = self.tables.blocks_of(slot)[pos / PAGE] as usize;
        self.page_tokens[block][pos % PAGE] = token;
        self.ring[slot][pos % RING] = token;
        Ok(())
    }
}

impl SimRank {
    /// One prefill chunk whose rows `over` (chunk-relative row, token) take another token than the batch's id.
    fn chunk(&mut self, b: &RowBatch, want: Option<usize>, over: &[(usize, u32)]) -> Result<Option<Candidates>, ModelError> {
        let mut s = self.0.borrow_mut();
        let slot = b.row_slot[0] as usize;
        if !s.live[slot] || b.positions[0] as usize != s.len[slot] {
            return Err(ModelError::Request(format!("slot {slot}: rows start at {}, it holds {}", b.positions[0], s.len[slot])));
        }
        for r in 0..b.rows {
            let t = over.iter().find(|o| o.0 == r).map_or(b.ids[r] as u32, |o| o.1);
            s.write_row(slot, b.positions[r] as usize, t)?;
            s.chain[slot] = mix(s.chain[slot], t as u64);
        }
        s.len[slot] += b.rows;
        Ok(want.map(|r| {
            let (ids, vals) = s.candidates_of(slot, s.chain[slot], b.positions[r] as usize);
            Candidates { rows: 1, count: 64, ids, vals }
        }))
    }
}

impl LoopRank for SimRank {
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        let mut s = self.0.borrow_mut();
        if s.live[slot] {
            return Err(ModelError::Request(format!("slot {slot} is already begun")));
        }
        s.tables.release(slot);
        (s.live[slot], s.len[slot], s.chain[slot]) = (true, 0, 0);
        Ok(())
    }
    fn end_slot(&mut self, slot: usize) {
        let mut s = self.0.borrow_mut();
        s.tables.release(slot);
        (s.live[slot], s.len[slot], s.windows[slot]) = (false, 0, None);
    }
    fn enable_snapshots(&mut self, slots: usize) -> Result<u64, ModelError> {
        self.0.borrow_mut().snaps = (0..slots).map(|_| None).collect();
        Ok(SNAP_BYTES)
    }
    fn free_snapshots(&self) -> usize {
        self.0.borrow().snaps.iter().filter(|x| x.is_none()).count()
    }
    fn take_snapshot(&mut self, slot: usize, len: usize) -> Result<Option<(u32, Vec<u32>)>, ModelError> {
        let mut s = self.0.borrow_mut();
        if s.mutant == Mutant::FailSnapshot {
            return Err(ModelError::Request("a copy failed".into()));
        }
        if !s.live[slot] || s.len[slot] != len || len == 0 {
            return Err(ModelError::Request(format!("a snapshot of slot {slot} at {len}: it holds {}", s.len[slot])));
        }
        let Some(i) = s.snaps.iter().position(|x| x.is_none()) else { return Ok(None) };
        let pages = s.tables.retain_prefix(slot, len.div_ceil(PAGE));
        s.snaps[i] = Some(Snap { len, chain: s.chain[slot], ring: s.ring[slot].clone(), pages: pages.clone() });
        Ok(Some((i as u32, pages)))
    }
    fn restore_prefix(&mut self, slot: usize, snap: u32, pages: &[u32], len: usize) -> Result<(), ModelError> {
        let mut s = self.0.borrow_mut();
        if s.mutant == Mutant::FailRestore {
            return Err(ModelError::Request("a copy failed".into()));
        }
        let Some(Some(held)) = s.snaps.get(snap as usize) else {
            return Err(ModelError::Request(format!("snapshot {snap} is not held")));
        };
        if held.len != len || held.pages != pages {
            return Err(ModelError::Request(format!("snapshot {snap} holds {} tokens, not {len}", held.len)));
        }
        let (chain, ring) = (held.chain, held.ring.clone());
        s.tables.release(slot);
        s.windows[slot] = None;
        let full = len / PAGE;
        s.tables.adopt_shared(slot, &pages[..full]);
        if len % PAGE != 0 {
            let dst = s.tables.alloc_block(slot).map_err(|e| ModelError::Request(format!("{e:?}")))? as usize;
            if s.mutant != Mutant::SkipPartialPage {
                let src = pages[full] as usize;
                let copy = s.page_tokens[src].clone();
                s.page_tokens[dst] = copy;
                s.partial_page_copies += 1;
            }
        }
        if s.mutant != Mutant::SkipRing {
            s.ring[slot] = ring;
        }
        s.chain[slot] = if s.mutant == Mutant::SkipChain { 0 } else { chain };
        s.len[slot] = len;
        s.live[slot] = true;
        s.restores += 1;
        Ok(())
    }
    fn release_prefix(&mut self, snap: u32, pages: &[u32]) {
        let mut s = self.0.borrow_mut();
        let held = s.snaps[snap as usize].take().expect("a snapshot is released once");
        assert_eq!(held.pages, pages);
        s.tables.release_pages(pages);
    }
    fn prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        self.chunk(b, want, &[])
    }
    fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        want: Option<usize>,
        splices: &[LoopSplice],
    ) -> Result<Option<Candidates>, ModelError> {
        let ids: Vec<u32> = b.ids.iter().map(|&t| t as u32).collect();
        for s in splices {
            s.check_ids(&ids)?;
        }
        // an image row's "token" is a hash of its feature row: a wrong source offset or the wrong image changes the state
        let h = 2304;
        let over: Vec<(usize, u32)> = splices
            .iter()
            .flat_map(|s| {
                (0..s.n).map(move |j| {
                    let row = &s.rows()[j * h..(j + 1) * h];
                    (s.dst + j, 20_000 + (row.iter().fold(0u64, |a, &x| mix(a, x as u64)) % 100_000) as u32)
                })
            })
            .collect();
        self.chunk(b, want, &over)
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        let mut s = self.0.borrow_mut();
        let (mut ids, mut vals) = (Vec::new(), Vec::new());
        for i in 0..b.n_seq() {
            let slot = b.seq_slot[i] as usize;
            let mut chain = s.chain[slot];
            let mut chains = Vec::new();
            for r in b.seq_rows(i) {
                if b.positions[r] as usize != s.len[slot] + chains.len() {
                    return Err(ModelError::Request(format!("slot {slot}: a window row at {}", b.positions[r])));
                }
                s.write_row(slot, b.positions[r] as usize, b.ids[r] as u32)?;
                chain = mix(chain, b.ids[r] as u64);
                chains.push(chain);
                let (i2, v2) = s.candidates_of(slot, chain, b.positions[r] as usize);
                ids.extend(i2);
                vals.extend(v2);
            }
            s.windows[slot] = Some(chains);
        }
        let _ = count;
        Ok(Candidates { rows: b.rows, count: 64, ids, vals })
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        let mut s = self.0.borrow_mut();
        let chains = s.windows[slot].take().expect("a window to commit");
        s.chain[slot] = chains[keep - 1];
        s.len[slot] += keep;
    }
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
}

// ---- images: a prompt with image rows through the same engine and cache (the generic key and cut rules, the backend's splices)

use crate::families::inkling2_loop::config::IMAGE_PAD_ID;
use crate::families::inkling2_loop::vision::LoopImageFeatures;
use gb_engine::ImageSpan;

/// An image of `merged.0 x merged.1` placeholder rows starting at prompt row `start`; its feature rows and key follow from `seed`.
fn image(seed: u64, start: usize, merged: (usize, usize)) -> ImageSpan {
    let tokens = merged.0 * merged.1;
    let rows: Vec<u16> = (0..tokens * 2304).map(|i| (mix(seed, i as u64) & 0xffff) as u16).collect();
    let key = mix(seed, 0x1CE) | 1;
    let f = LoopImageFeatures::from_rows(rows, merged, 2304, key).unwrap();
    ImageSpan { start, tokens, merged, features: std::sync::Arc::new(f), key }
}

/// `runs[0]`, image 0, `runs[1]`, image 1, ...: the prompt (placeholders where the images go) and the spans.
fn with_images(runs: &[Vec<u32>], imgs: &[(u64, (usize, usize))]) -> (Vec<u32>, Vec<ImageSpan>) {
    let (mut prompt, mut spans) = (runs[0].clone(), Vec::new());
    for (i, &(seed, merged)) in imgs.iter().enumerate() {
        let sp = image(seed, prompt.len(), merged);
        prompt.extend(std::iter::repeat(IMAGE_PAD_ID).take(sp.tokens));
        spans.push(sp);
        prompt.extend(&runs[i + 1]);
    }
    (prompt, spans)
}

fn img_request(prompt: &[u32], images: &[ImageSpan], cache: bool) -> Request {
    Request { images: images.to_vec(), ..request(prompt.to_vec(), cache, 0.0) }
}

fn img_reference(prompt: &[u32], images: &[ImageSpan], chunk: usize) -> Output {
    let (mut e, _) = engine(Mutant::None, 0, chunk, false);
    run(&mut e, vec![img_request(prompt, images, false)]).remove(0)
}

#[test]
fn an_image_prompt_is_cached_and_exact_with_the_image_before_the_cut() {
    let (a, imgs) = with_images(&[toks(1, 500), toks(2, 700)], &[(11, (8, 8))]);
    let mut b = a[..a.len() - TAIL].to_vec();
    b.extend(toks(3, 20));
    let (mut e, _) = engine(Mutant::None, 4, 300, true);
    let cold = run(&mut e, vec![img_request(&a, &imgs, true)]).remove(0);
    assert!(same(&cold, &img_reference(&a, &imgs, 300)) && cold.cached_tokens == 0);
    let hit = run(&mut e, vec![img_request(&b, &imgs, true)]).remove(0);
    assert_eq!(hit.cached_tokens, a.len() - TAIL, "the second prompt resumes after the image, from the end cut");
    assert!(same(&hit, &img_reference(&b, &imgs, 300)), "the cached reply differs");
    let warm = run(&mut e, vec![img_request(&a, &imgs, true)]).remove(0);
    assert!(same(&warm, &cold) && warm.cached_tokens > 0);
}

#[test]
fn a_cut_inside_an_image_moves_to_the_image_start() {
    // the end cut (404 - 8 = 396) falls inside the image's rows 300..400: it moves to 300, and no entry ends inside the image
    let (a, imgs) = with_images(&[toks(4, 300), toks(5, 4)], &[(15, (10, 10))]);
    let (mut e, _) = engine(Mutant::None, 4, 128, true);
    run(&mut e, vec![img_request(&a, &imgs, true)]);
    let warm = run(&mut e, vec![img_request(&a, &imgs, true)]).remove(0);
    assert_eq!(warm.cached_tokens, 300, "the entry ends where the image starts");
    assert!(same(&warm, &img_reference(&a, &imgs, 128)));
}

#[test]
fn the_same_text_with_another_image_does_not_share_the_image_and_equals_its_own_reply() {
    let runs = [toks(6, 600), toks(7, 300)];
    let (a, ia) = with_images(&runs, &[(21, (8, 8))]);
    let (b, ib) = with_images(&runs, &[(22, (8, 8))]);
    assert_ne!(ia[0].key, ib[0].key);
    let (mut e, _) = engine(Mutant::None, 4, 300, true);
    let ra = run(&mut e, vec![img_request(&a, &ia, true)]).remove(0);
    let rb = run(&mut e, vec![img_request(&b, &ib, true)]).remove(0);
    assert!(rb.cached_tokens <= 600, "only the text before the image can be shared: {}", rb.cached_tokens);
    assert!(same(&rb, &img_reference(&b, &ib, 300)), "the other image's reply differs from its own uncached one");
    assert!(!same(&ra, &rb), "another image under the same text must change the reply");
}

#[test]
fn an_image_prompt_after_a_cached_text_only_prefix_restores_the_text() {
    let t = toks(8, 1000);
    let (mut e, _) = engine(Mutant::None, 4, 300, true);
    run(&mut e, vec![request(t.clone(), true, 0.0)]);
    let (p, imgs) = with_images(&[t[..1000 - TAIL].to_vec(), toks(9, 30)], &[(31, (8, 8))]);
    let hit = run(&mut e, vec![img_request(&p, &imgs, true)]).remove(0);
    assert_eq!(hit.cached_tokens, 1000 - TAIL);
    assert!(same(&hit, &img_reference(&p, &imgs, 300)));
}

#[test]
fn a_restore_off_the_chunk_grid_skips_the_earlier_image_and_splices_the_later_one_at_the_right_rows() {
    // chunks of 128: the first prompt leaves its end cut at 856 (856 = 6 x 128 + 88: off the grid), image 1 (rows 100..164) is before
    // it; the second prompt shares those 856 rows and brings image 2 at rows 856..920, which meets chunks [768, 896) from row 88 on
    let (a, ia) = with_images(&[toks(10, 100), toks(11, 700)], &[(41, (8, 8))]);
    assert_eq!(a.len(), 864);
    let mut b = a[..a.len() - TAIL].to_vec();
    let sp = image(42, b.len(), (8, 8));
    b.extend(std::iter::repeat(IMAGE_PAD_ID).take(sp.tokens));
    b.extend(toks(12, 30));
    let ib = vec![ia[0].clone(), sp];
    let (mut e, _) = engine(Mutant::None, 4, 128, true);
    run(&mut e, vec![img_request(&a, &ia, true)]);
    let hit = run(&mut e, vec![img_request(&b, &ib, true)]).remove(0);
    assert_eq!(hit.cached_tokens, 856);
    assert!(same(&hit, &img_reference(&b, &ib, 128)), "the later image was spliced at the wrong rows after the restore");
    // and on every grid
    for chunk in [7usize, 129, 300, 4096] {
        let (mut e, _) = engine(Mutant::None, 4, chunk, true);
        run(&mut e, vec![img_request(&a, &ia, true)]);
        let hit = run(&mut e, vec![img_request(&b, &ib, true)]).remove(0);
        assert!(hit.cached_tokens > 0 && same(&hit, &img_reference(&b, &ib, 4096)), "chunk {chunk}");
    }
}

fn admission() -> Admission {
    let mm = ModelMemory {
        weights_bytes: 14 << 30,
        kv_bytes_per_token: 16_512,
        state_bytes_per_slot: 166 << 20,
        activation_reserve: 5 << 30,
    };
    Admission::new(100 << 30, 8 << 30, mm, SLOTS).unwrap()
}

/// An engine over the simulated rank: `units` snapshot slots and `8 x units` cache pages when `cache`, prefill chunks of `chunk` rows.
fn engine(mutant: Mutant, units: usize, chunk: usize, cache: bool) -> (Engine<Inkling2LoopBackend<SimRank>>, Rc<RefCell<Sim>>) {
    let pages = SLOTS * 16 + if cache { units * 8 } else { 0 };
    let sim = Rc::new(RefCell::new(Sim::new(mutant, pages)));
    let mut backend = Inkling2LoopBackend::new(SimRank(sim.clone()), chunk, SLOTS, 8).unwrap();
    if cache {
        let budget =
            CacheBudget { snapshot_slots: units, page_blocks: units * 8, snapshot_bytes: SNAP_BYTES, page_bytes: 4_227_072 };
        backend = backend.with_prefix_cache(11, budget).unwrap();
    }
    let cfg = EngineConfig { max_rows: 8, max_drafts: 7, cost: CostModel::from_table(vec![(1, 1.0), (8, 1.0)]), drafting: false };
    let e = Engine::new(backend, admission(), cfg, Box::new(|| Box::new(NoDrafts)));
    let e = if cache {
        e.with_prefix_cache(PrefixConfig {
            policy: CutPolicy { min_cut: 64, tail: TAIL, ghost_min_gain: 256, min_gap: 0 },
            ghost_blocks: 1 << 12,
            ..Default::default()
        })
    } else {
        e
    };
    (e, sim)
}

fn toks(seed: u64, n: usize) -> Vec<u32> {
    (0..n).map(|i| 1 + (mix(seed, i as u64) % 150_000) as u32).collect()
}

fn request(prompt: Vec<u32>, cache: bool, temperature: f64) -> Request {
    Request {
        prompt,
        sampling: Sampling { seed: 7, temperature, top_k: 20, top_p: 0.95, min_p: 0.0 },
        max_new: 12,
        stop: vec![],
        draft: false,
        images: vec![],
        cache,
    }
}

fn run(e: &mut Engine<Inkling2LoopBackend<SimRank>>, reqs: Vec<Request>) -> Vec<Output> {
    let ids: Vec<u64> = reqs.into_iter().map(|r| e.submit(r).unwrap()).collect();
    e.run().unwrap();
    let outs = e.take_outputs();
    ids.iter().map(|id| outs.iter().find(|o| o.id == *id).expect("an output").clone()).collect()
}

/// The reply of `prompt` with no cache in the engine at all.
fn reference(prompt: &[u32], chunk: usize, temperature: f64) -> Output {
    let (mut e, _) = engine(Mutant::None, 0, chunk, false);
    run(&mut e, vec![request(prompt.to_vec(), false, temperature)]).remove(0)
}

fn same(a: &Output, b: &Output) -> bool {
    a.tokens == b.tokens && (a.finish, a.stopped) == (b.finish, b.stopped)
}

/// A prompt of `n` tokens and a second one that shares its first `n - TAIL` (the end cut the first leaves behind) and differs after.
fn pair(seed: u64, n: usize) -> (Vec<u32>, Vec<u32>) {
    let a = toks(seed, n);
    let mut b = a[..n - TAIL].to_vec();
    b.extend(toks(seed + 1000, 20));
    (a, b)
}

#[test]
fn a_cached_reply_equals_the_uncached_one_below_at_and_above_the_window_and_at_the_ring_wraps() {
    // cuts at 292, 512 (a page boundary), 1,024 (the window), 1,031 (the ring's first wrap), 1,032, 1,092, 2,048, 2,062 (its second wrap)
    // and 2,592, on prefill chunks of 700 rows (the slices end at the cuts, not on the grid)
    for n in [300usize, 520, 1032, 1039, 1040, 1100, 2056, 2070, 2600] {
        let (a, b) = pair(n as u64, n);
        let (mut e, sim) = engine(Mutant::None, 4, 700, true);
        let cold = run(&mut e, vec![request(a.clone(), true, 0.0)]).remove(0);
        assert!(same(&cold, &reference(&a, 700, 0.0)), "n={n}: the cold reply (a snapshot was taken inside its prefill) differs");
        assert_eq!(cold.cached_tokens, 0);
        let first = run(&mut e, vec![request(b.clone(), true, 0.0)]).remove(0);
        assert_eq!(first.cached_tokens, n - TAIL, "n={n}: the second prompt resumes from the end cut");
        assert!(same(&first, &reference(&b, 700, 0.0)), "n={n}: the cached reply differs");
        // a partial page is copied exactly when the cut is not a page boundary
        let copies = sim.borrow().partial_page_copies;
        assert_eq!(copies > 0, (n - TAIL) % PAGE != 0, "n={n}: {copies} partial page copies");
        // the same prompt sampled: its own end cut is stored by now, so it resumes from there (or the shared one)
        let sampled = run(&mut e, vec![request(b.clone(), true, 0.8)]).remove(0);
        assert!(
            sampled.cached_tokens >= n - TAIL && same(&sampled, &reference(&b, 700, 0.8)),
            "n={n}: the sampled cached reply differs"
        );
        let again = run(&mut e, vec![request(a.clone(), true, 0.0)]).remove(0);
        assert!(same(&again, &cold) && again.cached_tokens > 0, "n={n}: a warm repeat");
        let st = e.prefix_stats();
        assert!(st.enabled && st.hits >= 2 && st.inserts >= 1, "n={n}: {st:?}");
    }
}

#[test]
fn the_chunk_grid_moves_no_cached_byte() {
    let (a, b) = pair(5, 1500);
    let want = reference(&b, 4096, 0.0);
    for chunk in [1usize, 7, 129, 300, 700, 4096] {
        let (mut e, _) = engine(Mutant::None, 4, chunk, true);
        run(&mut e, vec![request(a.clone(), true, 0.0)]);
        let hit = run(&mut e, vec![request(b.clone(), true, 0.0)]).remove(0);
        assert_eq!(hit.cached_tokens, 1500 - TAIL, "chunk {chunk}");
        assert!(same(&hit, &want), "chunk {chunk}: the cached reply differs from the 4,096-row uncached one");
    }
}

#[test]
fn every_part_of_a_restore_is_load_bearing() {
    // a cut at 1,092 (inside a page, past the window): the ring, the partial page and the conv state all matter. A third prompt runs
    // between the two, so the slot the restore lands in holds another sequence's ring, as a busy server's does.
    let (a, b) = pair(9, 1100);
    let other = toks(123, 1100);
    let want = reference(&b, 700, 0.0);
    for m in [Mutant::None, Mutant::SkipRing, Mutant::SkipPartialPage, Mutant::SkipChain] {
        let (mut e, _) = engine(m, 4, 700, true);
        run(&mut e, vec![request(a.clone(), true, 0.0)]);
        run(&mut e, vec![request(other.clone(), true, 0.0)]);
        let hit = run(&mut e, vec![request(b.clone(), true, 0.0)]).remove(0);
        assert_eq!(hit.cached_tokens, 1092, "{m:?}: the hit");
        assert_eq!(same(&hit, &want), m == Mutant::None, "{m:?}: a broken restore must change the reply, a sound one must not");
    }
    // a cut on a page boundary has no partial page to copy: skipping the copy is harmless there
    let (a, b) = pair(3, 264);
    let want = reference(&b, 700, 0.0);
    let (mut e, sim) = engine(Mutant::SkipPartialPage, 4, 700, true);
    run(&mut e, vec![request(a.clone(), true, 0.0)]);
    let hit = run(&mut e, vec![request(b.clone(), true, 0.0)]).remove(0);
    assert_eq!(hit.cached_tokens, 256);
    assert!(same(&hit, &want) && sim.borrow().restores == 1);
}

#[test]
fn a_failed_snapshot_or_restore_leaves_the_replies_exact() {
    let (a, b) = pair(2, 1100);
    let want = reference(&b, 700, 0.0);
    // snapshots that fail: nothing is stored, every reply is cold and exact
    let (mut e, _) = engine(Mutant::FailSnapshot, 4, 700, true);
    run(&mut e, vec![request(a.clone(), true, 0.0)]);
    let r = run(&mut e, vec![request(b.clone(), true, 0.0)]).remove(0);
    assert!(same(&r, &want) && r.cached_tokens == 0);
    assert_eq!(e.prefix_stats().inserts, 0);
    // restores that fail: the entry is dropped (and released), the prompt prefills cold, the reply is exact
    let (mut e, sim) = engine(Mutant::FailRestore, 4, 700, true);
    run(&mut e, vec![request(a.clone(), true, 0.0)]);
    let r = run(&mut e, vec![request(b.clone(), true, 0.0)]).remove(0);
    let st = e.prefix_stats();
    assert!(same(&r, &want) && r.cached_tokens == 0, "{st:?}");
    assert_eq!(st.restore_failures, 1);
    assert_eq!(sim.borrow().restores, 0);
}

#[test]
fn eviction_releases_every_snapshot_and_page_exactly_once() {
    // two snapshot slots and sixteen cache pages: six prompts of 600 to 900 tokens, asked again after the others, evict each other
    let (mut e, sim) = engine(Mutant::None, 2, 300, true);
    let prompts: Vec<Vec<u32>> = (0..6).map(|i| toks(40 + i, 600 + 60 * i as usize)).collect();
    for round in 0..2 {
        for p in &prompts {
            let r = run(&mut e, vec![request(p.clone(), true, 0.0)]).remove(0);
            assert!(same(&r, &reference(p, 300, 0.0)), "round {round}: a reply differs");
        }
    }
    let st = e.prefix_stats();
    assert!(st.evictions > 0 && st.inserts > 2, "{st:?}");
    // idle: the slots are free, the entries hold the snapshot slots and the pages the engine says, and nothing else holds a page
    let s = sim.borrow();
    let held = s.snaps.iter().filter(|x| x.is_some()).count();
    assert_eq!(held as u64, st.entries);
    let total = s.tables.total_blocks();
    assert_eq!(total - s.tables.free_blocks(), st.pages_held as usize, "{st:?}");
    assert!(st.bytes_held <= st.bytes_budget);
}

#[test]
fn concurrent_streams_each_equal_their_solo_run_beside_a_restore() {
    let base = toks(77, 1500);
    let tails: Vec<Vec<u32>> = (0..3).map(|i| toks(500 + i, 30 + 10 * i as usize)).collect();
    let prompts: Vec<Vec<u32>> = tails.iter().map(|t| base.iter().copied().chain(t.iter().copied()).collect()).collect();
    let other = toks(90, 900);
    let (mut e, _) = engine(Mutant::None, 4, 300, true);
    // warm: the first prompt leaves its end cut (1,500 + 30 - 8)
    run(&mut e, vec![request(prompts[0].clone(), true, 0.0)]);
    // now three prompts sharing the 1,500-token base and an unrelated one, all in flight together
    let mut all = prompts.clone();
    all.push(other.clone());
    let outs = run(&mut e, all.iter().map(|p| request(p.clone(), true, 0.0)).collect());
    for (p, o) in all.iter().zip(&outs) {
        assert!(same(o, &reference(p, 300, 0.0)), "a concurrent reply differs from its solo run");
    }
    // the first of the three that shares the base leaves its 1,280-token shared cut in the step, the one behind it finds it
    let cached: Vec<usize> = outs.iter().map(|o| o.cached_tokens).collect();
    assert!(cached[0] > 0 && cached[2] == 1280 && cached[3] == 0, "{cached:?}");
}
