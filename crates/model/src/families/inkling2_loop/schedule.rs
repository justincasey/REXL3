//! The visit schedule: the order in which one token runs the 24 layers of weights (the port spec 3.2 in the lab notes).
//!
//! Layers `core_start..core_end` run `num_passes` times with the same weights, so a token makes `layers + (passes - 1) x core` = 48
//! **visits** `v`. A layer's weights, its AttnRes queries and its controllers are shared by its visits; everything that grows or
//! rolls with the context is **per visit**: a global visit owns a set of KV pages (its **global ordinal**, 0..8), a sliding visit
//! a ring (its **ring slot**, 0..40), and every visit its four short-convolution streams.
//!
//! ```text
//! visit v (0..48) -> layer l, pass p
//!   v < core_start                      : l = v,                              p = 0   prelude
//!   core_start <= v < core_start + P x C: p = (v - core_start) / C,  l = core_start + (v - core_start) % C   core, P passes of C layers
//!   v >= core_start + P x C             : l = v - (P - 1) x C,                p = 0   coda
//! ```
//!
//! The block attention residual's boundaries are layers (`l % block == 0`), so a boundary visit is a visit of such a layer, in
//! every pass. The drafter's taps are visit ids ([`Tap`]).

use super::config::Inkling2LoopConfig;

/// One visit of the schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    /// Position in time order, 0..[`Schedule::len`].
    pub visit: usize,
    /// The layer of weights this visit runs.
    pub layer: usize,
    /// The loop iteration: 0 in the prelude and the coda, `0..passes` in the core.
    pub pass: usize,
    /// Whether the layer is in the looped core.
    pub looped: bool,
    pub global: bool,
    /// Global visits only: which of the pages sets (0..8) this visit's K and V live in.
    pub global_ordinal: Option<usize>,
    /// Sliding visits only: which of the rings (0..40) this visit's window lives in.
    pub ring_slot: Option<usize>,
    /// The visit's layer opens a completed AttnRes block (`layer % block == 0`).
    pub block_boundary: bool,
    /// The visit reads the previous pass's loop messages (a core layer, pass 1 and later).
    pub messages: bool,
    /// The visit's cache layer in the Hugging Face reference: the layer itself for pass 0, then one extra copy of the core per
    /// further pass (`layers + (pass - 1) x core + (layer - core_start)`).
    pub hf_cache_layer: usize,
}

/// What a drafter tap reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tap {
    /// The partial block entering this visit, before its AttnRes mix.
    Visit(usize),
    /// The final norm's output (the id equal to the visit count).
    FinalNorm,
}

/// The 48-visit schedule of a config.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    visits: Vec<Visit>,
    core_start: usize,
    core_layers: usize,
    passes: usize,
}

impl Schedule {
    pub fn new(cfg: &Inkling2LoopConfig) -> Self {
        let lp = &cfg.loop_cfg;
        let (start, core, passes) = (lp.core_start, lp.core_layers(), lp.passes);
        let total = cfg.visits();
        let mut visits = Vec::with_capacity(total);
        let (mut globals, mut rings) = (0, 0);
        for v in 0..total {
            let (layer, pass) = if v < start {
                (v, 0)
            } else if v < start + passes * core {
                (start + (v - start) % core, (v - start) / core)
            } else {
                (v - (passes - 1) * core, 0)
            };
            let global = cfg.is_global(layer);
            let (global_ordinal, ring_slot) = if global {
                globals += 1;
                (Some(globals - 1), None)
            } else {
                rings += 1;
                (None, Some(rings - 1))
            };
            let looped = cfg.is_looped(layer);
            visits.push(Visit {
                visit: v,
                layer,
                pass,
                looped,
                global,
                global_ordinal,
                ring_slot,
                block_boundary: layer % cfg.attn_res.block == 0,
                messages: looped && pass >= 1,
                hf_cache_layer: if looped && pass >= 1 { cfg.layers + (pass - 1) * core + (layer - start) } else { layer },
            });
        }
        Self { visits, core_start: start, core_layers: core, passes }
    }

    /// Visits a token makes (48).
    pub fn len(&self) -> usize {
        self.visits.len()
    }

    pub fn is_empty(&self) -> bool {
        self.visits.is_empty()
    }

    pub fn visits(&self) -> &[Visit] {
        &self.visits
    }

    pub fn visit(&self, v: usize) -> Option<&Visit> {
        self.visits.get(v)
    }

    /// The global visits, in time order (8): the ones that own KV pages.
    pub fn global_visits(&self) -> impl Iterator<Item = &Visit> {
        self.visits.iter().filter(|v| v.global)
    }

    /// The sliding visits, in time order (40): the ones that own a ring.
    pub fn sliding_visits(&self) -> impl Iterator<Item = &Visit> {
        self.visits.iter().filter(|v| !v.global)
    }

    /// Global KV page sets (8).
    pub fn global_count(&self) -> usize {
        self.global_visits().count()
    }

    /// Sliding rings (40).
    pub fn ring_count(&self) -> usize {
        self.sliding_visits().count()
    }

    /// The visit that runs `layer` in loop iteration `pass` (`pass` 0 for a layer outside the core), or `None` when there is none.
    pub fn visit_of(&self, layer: usize, pass: usize) -> Option<usize> {
        self.visits.iter().find(|v| v.layer == layer && v.pass == pass).map(|v| v.visit)
    }

    /// Every visit of `layer` in time order (three for a core layer, one otherwise).
    pub fn visits_of_layer(&self, layer: usize) -> Vec<usize> {
        self.visits.iter().filter(|v| v.layer == layer).map(|v| v.visit).collect()
    }

    /// The loop iterations of the core (3).
    pub fn passes(&self) -> usize {
        self.passes
    }

    /// First visit of the core and one past its last.
    pub fn core_visits(&self) -> std::ops::Range<usize> {
        self.core_start..self.core_start + self.passes * self.core_layers
    }

    /// The drafter's taps as visits, in the order the config lists them. The last id must be the visit count (the final norm); every
    /// other must name a visit.
    pub fn taps(&self, ids: &[usize]) -> Result<Vec<Tap>, String> {
        let n = self.len();
        let (last, rest) = ids.split_last().ok_or("a drafter with no taps")?;
        if *last != n {
            return Err(format!("the last tap is {last}, the final norm is tap {n} (one past the {n} visits)"));
        }
        let mut taps: Vec<Tap> = Vec::with_capacity(ids.len());
        for &id in rest {
            if id >= n {
                return Err(format!("tap {id} is not one of the {n} visits"));
            }
            taps.push(Tap::Visit(id));
        }
        taps.push(Tap::FinalNorm);
        Ok(taps)
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::cfg;
    use super::*;

    /// The layer of each of the 48 visits, built by a different route than [`Schedule::new`]: the prelude, three copies of the core,
    /// the coda (the config's `loop_config` is core 6..18, 3 passes; the port spec 3.2).
    fn expected_layers() -> Vec<usize> {
        (0..6).chain((0..3).flat_map(|_| 6..18)).chain(18..24).collect()
    }

    fn expected_passes() -> Vec<usize> {
        (0..6).map(|_| 0).chain((0..3).flat_map(|p| (0..12).map(move |_| p))).chain((0..6).map(|_| 0)).collect()
    }

    #[test]
    fn schedule_has_48_visits_over_24_layers_with_the_loop_in_the_middle() {
        let c = cfg();
        let s = Schedule::new(&c);
        assert_eq!((s.len(), s.passes(), s.core_visits()), (48, 3, 6..42));
        let layers: Vec<usize> = s.visits().iter().map(|v| v.layer).collect();
        assert_eq!(layers, expected_layers());
        let passes: Vec<usize> = s.visits().iter().map(|v| v.pass).collect();
        assert_eq!(passes, expected_passes());
        assert!(s.visits().iter().enumerate().all(|(i, v)| v.visit == i));
        // every layer of weights is visited; the core three times, the rest once
        for l in 0..24 {
            let n = s.visits_of_layer(l).len();
            assert_eq!(n, if (6..18).contains(&l) { 3 } else { 1 }, "layer {l}");
        }
        // the three visits of a core layer are v, v + 12, v + 24
        assert_eq!(s.visits_of_layer(6), vec![6, 18, 30]);
        assert_eq!(s.visits_of_layer(11), vec![11, 23, 35]);
        assert_eq!(s.visits_of_layer(17), vec![17, 29, 41]);
        assert_eq!(s.visits_of_layer(23), vec![47]);
        assert_eq!(
            (s.visit_of(11, 1), s.visit_of(17, 2), s.visit_of(23, 0), s.visit_of(11, 3), s.visit_of(5, 1)),
            (Some(23), Some(41), Some(47), None, None)
        );
        assert!(s.visit(48).is_none());
    }

    #[test]
    fn schedule_has_8_global_and_40_sliding_visits_with_their_ordinals() {
        let c = cfg();
        let s = Schedule::new(&c);
        assert_eq!((s.global_count(), s.ring_count()), (8, 40));
        // the port spec 3.2: a visit is global iff v % 6 == 5, its ordinal v / 6; layers 5, 11 x3, 17 x3, 23
        let globals: Vec<(usize, usize)> = s.global_visits().map(|v| (v.visit, v.layer)).collect();
        assert_eq!(globals, vec![(5, 5), (11, 11), (17, 17), (23, 11), (29, 17), (35, 11), (41, 17), (47, 23)]);
        for v in s.visits() {
            assert_eq!(v.global, v.visit % 6 == 5, "visit {}", v.visit);
            // exactly one of the two is set, and the other counts the visits of its kind before this one
            match (v.global_ordinal, v.ring_slot) {
                (Some(g), None) => assert_eq!(g, v.visit / 6, "visit {}", v.visit),
                (None, Some(r)) => assert_eq!(r, v.visit - v.visit / 6, "visit {}", v.visit),
                other => panic!("visit {}: {other:?}", v.visit),
            }
        }
        let ords: Vec<usize> = s.global_visits().map(|v| v.global_ordinal.unwrap()).collect();
        assert_eq!(ords, (0..8).collect::<Vec<_>>());
        let rings: Vec<usize> = s.sliding_visits().map(|v| v.ring_slot.unwrap()).collect();
        assert_eq!(rings, (0..40).collect::<Vec<_>>());
        // the three visits of one looped layer own three different rings (or page sets)
        let r: Vec<_> = [6, 18, 30].iter().map(|&v| s.visit(v).unwrap().ring_slot.unwrap()).collect();
        assert_eq!(r, vec![5, 15, 25]);
        let g: Vec<_> = [11, 23, 35].iter().map(|&v| s.visit(v).unwrap().global_ordinal.unwrap()).collect();
        assert_eq!(g, vec![1, 3, 5]);
    }

    #[test]
    fn schedule_marks_blocks_messages_and_the_reference_cache_layers() {
        let c = cfg();
        let s = Schedule::new(&c);
        // AttnRes blocks close at layers 0, 6, 12, 18 (every pass: visits 0, 6, 12, 18, 24, 30, 36, 42)
        let boundaries: Vec<usize> = s.visits().iter().filter(|v| v.block_boundary).map(|v| v.visit).collect();
        assert_eq!(boundaries, vec![0, 6, 12, 18, 24, 30, 36, 42]);
        // messages flow into the core's second and third pass only: visits 18..42
        let msgs: Vec<usize> = s.visits().iter().filter(|v| v.messages).map(|v| v.visit).collect();
        assert_eq!(msgs, (18..42).collect::<Vec<_>>());
        // HF cache layer: l for pass 0; 24 + (p - 1) x 12 + (l - 6) for the core in pass >= 1
        let hf: Vec<usize> = s.visits().iter().map(|v| v.hf_cache_layer).collect();
        let want: Vec<usize> = (0..18).chain(24..36).chain(36..48).chain(18..24).collect();
        assert_eq!(hf, want);
        // the cache layers are a permutation of 0..48
        let mut sorted = hf.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..48).collect::<Vec<_>>());
    }

    #[test]
    fn schedule_follows_the_config_when_the_loop_changes() {
        // a two-pass loop over layers 6..12: 24 + 6 = 30 visits, taps then end at 30
        let mut v: serde_json::Value = serde_json::from_str(super::super::config::tests::MINI_CONFIG).unwrap();
        v["text_config"]["loop_config"]["core_end"] = serde_json::json!(12);
        v["text_config"]["loop_config"]["num_passes"] = serde_json::json!(2);
        v["mtp_config"]["target_layer_ids"] = serde_json::json!([5, 17, 30]);
        let c = super::super::config::Inkling2LoopConfig::from_json(&v).unwrap();
        let s = Schedule::new(&c);
        let layers: Vec<usize> = s.visits().iter().map(|v| v.layer).collect();
        let want: Vec<usize> = (0..6).chain(6..12).chain(6..12).chain(12..24).collect();
        assert_eq!((s.len(), layers), (30, want));
        assert_eq!(s.visits_of_layer(11), vec![11, 17]);
    }

    #[test]
    fn schedule_taps_are_visits_five_23_41_and_the_final_norm() {
        let c = cfg();
        let s = Schedule::new(&c);
        let taps = s.taps(&c.mtp.target_layer_ids).unwrap();
        assert_eq!(taps, vec![Tap::Visit(5), Tap::Visit(23), Tap::Visit(41), Tap::FinalNorm]);
        // what each tap reads: layer 5 pass 0, layer 11 pass 1, layer 17 pass 2 (all global visits), then the final norm
        let at = |t: &Tap| match t {
            Tap::Visit(v) => s.visit(*v).map(|x| (x.layer, x.pass, x.global)),
            Tap::FinalNorm => None,
        };
        assert_eq!(
            taps.iter().map(at).collect::<Vec<_>>(),
            vec![Some((5, 0, true)), Some((11, 1, true)), Some((17, 2, true)), None]
        );
        // the visit count is the final norm, anything beyond it is no tap at all
        assert!(s.taps(&[5, 23, 41, 47]).unwrap_err().contains("the final norm is tap 48"));
        for bad in [49usize, 50, 1000] {
            let e = s.taps(&[5, 23, 41, bad]).unwrap_err();
            assert!(e.contains(&format!("the last tap is {bad}")), "{e}");
            let e = s.taps(&[5, bad, 48]).unwrap_err();
            assert!(e.contains(&format!("tap {bad} is not one of the 48 visits")), "{e}");
        }
        assert!(s.taps(&[]).is_err());
        // a tap above the layer count (24) is a visit here
        assert_eq!(s.taps(&[30, 48]).unwrap(), vec![Tap::Visit(30), Tap::FinalNorm]);
    }
}
