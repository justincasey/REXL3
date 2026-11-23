//! The route log of the Mini (recipe gate 6.6): which experts consecutive tokens pick, from a real text prefilled with the oracle dump's
//! `router_idx` plane on. Whether a verify window of 8 rows pays depends on how many DISTINCT experts its 8 tokens touch at a visit (the
//! MoE reads each touched expert's weights once per window), so this measures, per visit class (prelude / core pass 0..2 / coda):
//!
//! * `ROUTE_CONSEC`: the overlap |S(t) ∩ S(t+1)| / topk of two consecutive tokens' picks at the same visit;
//! * `ROUTE_WINDOW`: the distinct experts in the union of the picks of w consecutive tokens (w = 1..8) against w x topk, and a random-pick reference;
//! * `ROUTE_PASS`: the overlap of one token's picks at two visits of the same core layer (passes 0/1, 1/2, 0/2);
//! * `ROUTE_BIT5`: the share of picks on 5-bit experts against the share of experts that are 5-bit (the K map is the bound weights' experts);
//! * `ROUTE_BYTES`: the expert-weight bytes a window of w tokens reads, relative to one token's (distinct experts weighted by their bytes);
//! * `ROUTE_SUMMARY`: the headline numbers of each text.
//!
//! The analysis functions are pure and tested on the host (`cargo test -p gb-model --test inkling2_loop_routelog host_`). The GPU test `route_log`
//! runs only with `LOOP_ROUTE=1`, a device, `REXL3_INKLING2_LOOP_DIR` (the pack) and `LOOP_ROUTE_IDS_FILES` (comma-separated JSON files, each a
//! list of token ids of one real text, at most 900 used); `LOOP_ROUTE_LABELS` (comma-separated, same count) names the texts.

use gb_cuda::device_available;
use gb_engine::RowRequest;
use gb_model::families::inkling2_loop::config::Inkling2LoopConfig;
use gb_model::families::inkling2_loop::model::{Inkling2LoopRank, ModelOptions};
use gb_model::families::inkling2_loop::schedule::Schedule;
use gb_model::families::inkling2_loop::{bind, device, inventory};
use gb_model::rows::RowBatch;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Rows of one text at most (one prefill chunk of the rank's 1024).
const MAX_ROWS: usize = 900;

// ---------------------------------------------------------------------------------------------------------------------------------------
// Pure analysis. `picks` is one visit's `[rows, topk]` plane, row-major: the experts each row picked.
// ---------------------------------------------------------------------------------------------------------------------------------------

/// Experts in both of two rows' pick sets.
fn shared(a: &[i32], b: &[i32]) -> usize {
    a.iter().filter(|x| b.contains(x)).count()
}

/// The mean over consecutive row pairs (t, t+1) of |S(t) ∩ S(t+1)| / topk.
fn consec_overlap(picks: &[i32], rows: usize, topk: usize) -> f64 {
    assert!(rows >= 2 && picks.len() == rows * topk);
    let sum: usize = (0..rows - 1).map(|t| shared(&picks[t * topk..(t + 1) * topk], &picks[(t + 1) * topk..(t + 2) * topk])).sum();
    sum as f64 / ((rows - 1) * topk) as f64
}

/// The mean over all windows of `w` consecutive rows of the summed `weight` of the experts in the union of the window's picks.
fn window_cost(picks: &[i32], rows: usize, topk: usize, w: usize, weight: &[f64]) -> f64 {
    assert!(w >= 1 && rows >= w && picks.len() == rows * topk);
    let mut stamp = vec![usize::MAX; weight.len()];
    let mut total = 0.0;
    for s in 0..=rows - w {
        for &e in &picks[s * topk..(s + w) * topk] {
            let e = e as usize;
            if stamp[e] != s {
                stamp[e] = s;
                total += weight[e];
            }
        }
    }
    total / (rows - w + 1) as f64
}

/// The mean over all windows of `w` consecutive rows of the number of distinct experts the window picks.
fn window_distinct(picks: &[i32], rows: usize, topk: usize, w: usize, experts: usize) -> f64 {
    window_cost(picks, rows, topk, w, &vec![1.0; experts])
}

/// The mean over rows of |A(t) ∩ B(t)| / topk: the same token's picks at two visits.
fn pass_overlap(a: &[i32], b: &[i32], rows: usize, topk: usize) -> f64 {
    assert!(a.len() == rows * topk && b.len() == rows * topk);
    let sum: usize = (0..rows).map(|t| shared(&a[t * topk..(t + 1) * topk], &b[t * topk..(t + 1) * topk])).sum();
    sum as f64 / (rows * topk) as f64
}

/// The fraction of picks that fall on experts flagged in `flag`.
fn pick_share(picks: &[i32], flag: &[bool]) -> f64 {
    picks.iter().filter(|&&e| flag[e as usize]).count() as f64 / picks.len() as f64
}

/// Expected distinct experts of `w` x `topk` uniform picks (without repeats inside a row) from `experts`.
fn random_distinct(experts: usize, topk: usize, w: usize) -> f64 {
    experts as f64 * (1.0 - (1.0 - topk as f64 / experts as f64).powi(w as i32))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Prelude,
    Core,
    Coda,
}

#[derive(Clone, Copy, Debug)]
struct VisitInfo {
    layer: usize,
    pass: usize,
    class: Class,
}

impl VisitInfo {
    fn fine(&self) -> String {
        match self.class {
            Class::Prelude => "prelude".into(),
            Class::Core => format!("core{}", self.pass),
            Class::Coda => "coda".into(),
        }
    }
    fn coarse(&self) -> &'static str {
        match self.class {
            Class::Prelude => "prelude",
            Class::Core => "core",
            Class::Coda => "coda",
        }
    }
}

/// What the analysis needs of the model: the visits, and per layer and expert the bytes and the 5-bit flag.
struct Geometry {
    topk: usize,
    experts: usize,
    visits: Vec<VisitInfo>,
    /// `bytes[layer][expert]`: the expert's weight bytes (all 1.0 when `weighted` is false).
    bytes: Vec<Vec<f64>>,
    weighted: bool,
    /// `is5[layer][expert]` when the K map is known.
    is5: Option<Vec<Vec<bool>>>,
}

fn mean(v: impl IntoIterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for x in v {
        s += x;
        n += 1;
    }
    if n == 0 { f64::NAN } else { s / n as f64 }
}

/// Every `ROUTE_` line of one text: `picks` is `[visits, rows, topk]`.
fn report(label: &str, g: &Geometry, picks: &[i32], rows: usize) -> Vec<String> {
    let (topk, experts) = (g.topk, g.experts);
    assert_eq!(picks.len(), g.visits.len() * rows * topk);
    let plane = |v: usize| &picks[v * rows * topk..(v + 1) * rows * topk];
    let mut out = Vec::new();
    let order = |names: Vec<String>| {
        let mut seen: Vec<String> = Vec::new();
        for n in names {
            if !seen.contains(&n) {
                seen.push(n);
            }
        }
        seen
    };
    let fine = order(g.visits.iter().map(|v| v.fine()).collect());
    let coarse = order(g.visits.iter().map(|v| v.coarse().to_string()).collect());
    let rand1 = topk as f64 / experts as f64;
    let wmax = rows.min(8);

    // 1. consecutive tokens
    let consec: Vec<f64> = (0..g.visits.len()).map(|v| if rows >= 2 { consec_overlap(plane(v), rows, topk) } else { f64::NAN }).collect();
    for c in &fine {
        let m = mean((0..consec.len()).filter(|&v| g.visits[v].fine() == *c).map(|v| consec[v]));
        out.push(format!("ROUTE_CONSEC label={label} layer_class={c} mean_overlap={m:.4} random={rand1:.4}"));
    }
    let consec_all = mean(consec.iter().copied());
    out.push(format!("ROUTE_CONSEC label={label} layer_class=all mean_overlap={consec_all:.4} random={rand1:.4}"));

    // 2. windows
    let mut distinct_w = vec![f64::NAN; 9];
    for w in 1..=wmax {
        let d: Vec<f64> = (0..g.visits.len()).map(|v| window_distinct(plane(v), rows, topk, w, experts)).collect();
        distinct_w[w] = mean(d.iter().copied());
        out.push(format!(
            "ROUTE_WINDOW label={label} w={w} distinct_per_visit={:.3} frac_of_wx8={:.4} random_distinct={:.3}",
            distinct_w[w],
            distinct_w[w] / (w * topk) as f64,
            random_distinct(experts, topk, w)
        ));
        if matches!(w, 1 | 2 | 4 | 8) {
            for c in &coarse {
                let m = mean((0..d.len()).filter(|&v| g.visits[v].coarse() == c).map(|v| d[v]));
                out.push(format!(
                    "ROUTE_WINDOW label={label} layer_class={c} w={w} distinct_per_visit={m:.3} frac_of_wx8={:.4} random_distinct={:.3}",
                    m / (w * topk) as f64,
                    random_distinct(experts, topk, w)
                ));
            }
        }
    }

    // 3. the three loop passes of the same token
    let at = |layer: usize, pass: usize| g.visits.iter().position(|v| v.class == Class::Core && v.layer == layer && v.pass == pass);
    let mut core_layers: Vec<usize> = g.visits.iter().filter(|v| v.class == Class::Core).map(|v| v.layer).collect();
    core_layers.sort_unstable();
    core_layers.dedup();
    let mut pass_core = f64::NAN;
    let mut pair_means = Vec::new();
    for (a, b) in [(0, 1), (1, 2), (0, 2)] {
        let mut per_layer = Vec::new();
        for &l in &core_layers {
            if let (Some(va), Some(vb)) = (at(l, a), at(l, b)) {
                let m = pass_overlap(plane(va), plane(vb), rows, topk);
                per_layer.push(m);
                out.push(format!("ROUTE_PASS label={label} layer={l} pass_a={a} pass_b={b} mean_overlap={m:.4}"));
            }
        }
        if !per_layer.is_empty() {
            let m = mean(per_layer);
            pair_means.push(m);
            out.push(format!("ROUTE_PASS label={label} layer=mean pass_a={a} pass_b={b} mean_overlap={m:.4} random={rand1:.4}"));
        }
    }
    if !pair_means.is_empty() {
        pass_core = mean(pair_means);
    }

    // 4. the 5-bit experts
    let mut share5 = f64::NAN;
    if let Some(is5) = &g.is5 {
        for c in &coarse {
            let vs: Vec<usize> = (0..g.visits.len()).filter(|&v| g.visits[v].coarse() == c).collect();
            let pick = mean(vs.iter().map(|&v| pick_share(plane(v), &is5[g.visits[v].layer])));
            let exp = mean(vs.iter().map(|&v| is5[g.visits[v].layer].iter().filter(|&&f| f).count() as f64 / experts as f64));
            out.push(format!("ROUTE_BIT5 label={label} layer_class={c} pick_share_5bit={pick:.4} expert_share_5bit={exp:.4}"));
        }
        let all: Vec<usize> = (0..g.visits.len()).collect();
        share5 = mean(all.iter().map(|&v| pick_share(plane(v), &is5[g.visits[v].layer])));
        let exp = mean(all.iter().map(|&v| is5[g.visits[v].layer].iter().filter(|&&f| f).count() as f64 / experts as f64));
        out.push(format!("ROUTE_BIT5 label={label} layer_class=all pick_share_5bit={share5:.4} expert_share_5bit={exp:.4}"));
    } else {
        out.push(format!("ROUTE_BIT5 label={label} unavailable=the expert-to-K map is not reachable"));
    }

    // 5. expert-weight bytes a window reads, relative to one token's
    let cost = |w: usize| -> f64 { (0..g.visits.len()).map(|v| window_cost(plane(v), rows, topk, w, &g.bytes[g.visits[v].layer])).sum() };
    let one = cost(1);
    let mut ratio8 = f64::NAN;
    for w in 1..=wmax {
        let r = cost(w) / one;
        if w == 8 {
            ratio8 = r;
        }
        out.push(format!(
            "ROUTE_BYTES label={label} w={w} expert_read_ratio={r:.4} per_token_ratio={:.4} weighted_by_bytes={}",
            r / w as f64,
            g.weighted
        ));
    }

    // 6. headline
    out.push(format!(
        "ROUTE_SUMMARY label={label} rows={rows} consec_overlap={consec_all:.4} distinct_w8={:.3} frac_of_wx8={:.4} pass_overlap_core={pass_core:.4} read_ratio_w8={ratio8:.4} pick_share_5bit={share5:.4}",
        distinct_w[wmax],
        distinct_w[wmax] / (wmax * topk) as f64
    ));
    out
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// The GPU side.
// ---------------------------------------------------------------------------------------------------------------------------------------

/// The `router_idx` plane (I32, `[visits, rows, topk]`) of a dump file, read by its byte range alone.
fn read_router_idx(path: &Path, visits: usize, rows: usize, topk: usize) -> Vec<i32> {
    let mut f = std::fs::File::open(path).unwrap();
    let mut len = [0u8; 8];
    f.read_exact(&mut len).unwrap();
    let n = u64::from_le_bytes(len) as usize;
    let mut head = vec![0u8; n];
    f.read_exact(&mut head).unwrap();
    let header: serde_json::Value = serde_json::from_slice(&head).unwrap();
    let e = &header["router_idx"];
    assert_eq!(e["dtype"], "I32", "plane router_idx");
    let shape: Vec<usize> = e["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    assert_eq!(shape, vec![visits, rows, topk], "the router_idx plane's shape");
    let (a, b) = (e["data_offsets"][0].as_u64().unwrap(), e["data_offsets"][1].as_u64().unwrap());
    assert_eq!((b - a) as usize, visits * rows * topk * 4, "the router_idx plane's bytes");
    f.seek(SeekFrom::Start(8 + n as u64 + a)).unwrap();
    let mut raw = vec![0u8; (b - a) as usize];
    f.read_exact(&mut raw).unwrap();
    raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn config(dir: &Path) -> Inkling2LoopConfig {
    Inkling2LoopConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()).unwrap()
}

#[test]
fn route_log() {
    if std::env::var("LOOP_ROUTE").as_deref() != Ok("1") {
        eprintln!("LOOP_ROUTE=1 unset: not run");
        return;
    }
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return;
    }
    let (Some(dir), Some(files)) = (std::env::var_os("REXL3_INKLING2_LOOP_DIR").map(PathBuf::from), std::env::var("LOOP_ROUTE_IDS_FILES").ok())
    else {
        eprintln!("REXL3_INKLING2_LOOP_DIR or LOOP_ROUTE_IDS_FILES unset: not run");
        return;
    };
    if !dir.join("config.json").exists() {
        eprintln!("{}: no config.json: not run", dir.display());
        return;
    }
    let files: Vec<&str> = files.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    let labels: Vec<String> = match std::env::var("LOOP_ROUTE_LABELS") {
        Ok(s) => s.split(',').map(|x| x.trim().to_string()).collect(),
        Err(_) => (0..files.len()).map(|i| format!("text{i}")).collect(),
    };
    assert_eq!(labels.len(), files.len(), "LOOP_ROUTE_LABELS must name every file of LOOP_ROUTE_IDS_FILES");

    let cfg = config(&dir);
    let sched = Schedule::new(&cfg);
    let (ck, inv) = inventory::scan(&dir).unwrap();
    let w = bind::bind(&cfg, &inv).unwrap();
    let topk = cfg.experts_per_tok;
    let visits = sched.len();
    let core_start = cfg.loop_cfg.core_start;
    let core_end = core_start + cfg.loop_cfg.core_layers();

    // The K map and the bytes of every expert of every layer, from the bound weights.
    let experts = cfg.experts;
    let mut bytes = Vec::new();
    let mut is5 = Vec::new();
    let mut classes = std::collections::BTreeMap::<(u8, u8, u8), usize>::new();
    for l in &w.layers {
        assert_eq!(l.experts.len(), experts, "layer {} binds {} experts, not {experts}", l.index, l.experts.len());
        let mut b = vec![0.0; experts];
        let mut f = vec![false; experts];
        for e in &l.experts {
            b[e.id as usize] = (e.gate.bytes() + e.up.bytes() + e.down.bytes()) as f64;
            let c = e.class();
            f[e.id as usize] = c.0.max(c.1).max(c.2) >= 5;
            *classes.entry(c).or_default() += 1;
        }
        bytes.push(b);
        is5.push(f);
    }
    println!("ROUTE_KMAP expert_classes(gate,up,down)->count over all layers: {classes:?}");
    let infos: Vec<_> = sched
        .visits()
        .iter()
        .map(|v| VisitInfo {
            layer: v.layer,
            pass: v.pass,
            class: if v.layer < core_start {
                Class::Prelude
            } else if v.layer < core_end {
                Class::Core
            } else {
                Class::Coda
            },
        })
        .collect();
    let geo = Geometry { topk, experts, visits: infos, bytes, weighted: true, is5: Some(is5) };

    let opts = ModelOptions { slots: 1, kv_pages: 32, max_context: 4096, prefill_rows: 1024, window_rows: 8 };
    let mut rank = Inkling2LoopRank::new(config(&dir), device::load(&cfg, &dir, &ck, &inv, &w).unwrap(), opts).unwrap();

    println!("ROUTE_TABLE columns: ROUTE_<kind> label=... then the keys of the kind; random 8-of-{experts} overlap = {:.4}", topk as f64 / experts as f64);
    for (i, (file, label)) in files.iter().zip(&labels).enumerate() {
        let mut ids: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
        ids.truncate(MAX_ROWS);
        let rows = ids.len();
        assert!(rows >= 8, "{file}: {rows} ids, need at least 8");
        let tmp = std::env::temp_dir().join(format!("loop_routelog_{}_{i}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);

        rank.begin_slot(0).unwrap();
        rank.set_dump(Some((tmp.clone(), true))).unwrap();
        let req = RowRequest { slot: 0, tokens: ids, first_position: 0 };
        let res = rank.prefill_chunk(&RowBatch::from_requests(&[req]), None).map(|_| ()).and_then(|_| rank.flush());
        let off = rank.set_dump(None);
        rank.end_slot(0);
        res.unwrap();
        off.unwrap();
        let picks = read_router_idx(&tmp.join("prefill00000.safetensors"), visits, rows, topk);
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(picks.iter().all(|&e| e >= 0 && (e as usize) < experts), "{label}: a pick outside 0..{experts}");

        println!("ROUTE_TEXT label={label} file={file} rows={rows}");
        for line in report(label, &geo, &picks, rows) {
            println!("{line}");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------
// Host tests of the analysis, on a hand-made plane: 3 rows, topk 2, 4 experts.
//   S(0) = {0,1}, S(1) = {1,2}, S(2) = {2,3}.
// ---------------------------------------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod host {
    use super::*;

    const P: [i32; 6] = [0, 1, 1, 2, 2, 3];

    #[test]
    fn host_consec_overlap() {
        // (0,1): {1} -> 1/2; (1,2): {2} -> 1/2; mean 1/2
        assert_eq!(consec_overlap(&P, 3, 2), 0.5);
    }

    #[test]
    fn host_window_distinct() {
        // w=1: 2 each; w=2: {0,1,2} and {1,2,3} -> 3 each; w=3: {0,1,2,3} -> 4
        assert_eq!(window_distinct(&P, 3, 2, 1, 4), 2.0);
        assert_eq!(window_distinct(&P, 3, 2, 2, 4), 3.0);
        assert_eq!(window_distinct(&P, 3, 2, 3, 4), 4.0);
    }

    #[test]
    fn host_window_cost() {
        // bytes [1,2,4,8]: w=1 rows cost 3, 6, 12 -> mean 7; w=2: {0,1,2} = 7, {1,2,3} = 14 -> mean 10.5; ratio 1.5
        let b = [1.0, 2.0, 4.0, 8.0];
        assert_eq!(window_cost(&P, 3, 2, 1, &b), 7.0);
        assert_eq!(window_cost(&P, 3, 2, 2, &b), 10.5);
    }

    #[test]
    fn host_pass_overlap_and_share() {
        // A = {0,1}, {1,2}, {2,3}; B = {0,1}, {2,3}, {2,3}: row 0 shares 2; row 1: {1,2} ∩ {2,3} = {2} -> 1; row 2 shares 2
        // -> (2 + 1 + 2) / (3 x 2) = 5/6
        let b = [0, 1, 2, 3, 2, 3];
        assert!((pass_overlap(&P, &b, 3, 2) - 5.0 / 6.0).abs() < 1e-12);
        // picks 0,1,1,2,2,3 with experts 2 and 3 flagged: 2, 2, 3 -> 3 of 6
        assert_eq!(pick_share(&P, &[false, false, true, true]), 0.5);
        // reference: 1 - (1 - 8/128)^1 of 128 experts is 8
        assert!((random_distinct(128, 8, 1) - 8.0).abs() < 1e-9);
    }

    #[test]
    fn host_report_lines() {
        // two visits (prelude layer 0, core layer 6 pass 0) of the same plane
        let g = Geometry {
            topk: 2,
            experts: 4,
            visits: vec![
                VisitInfo { layer: 0, pass: 0, class: Class::Prelude },
                VisitInfo { layer: 1, pass: 0, class: Class::Core },
            ],
            bytes: vec![vec![1.0, 2.0, 4.0, 8.0]; 2],
            weighted: true,
            is5: Some(vec![vec![false, false, true, true]; 2]),
        };
        let picks: Vec<i32> = P.iter().chain(P.iter()).copied().collect();
        let lines = report("t", &g, &picks, 3);
        let has = |s: &str| lines.iter().any(|l| l.contains(s));
        assert!(has("ROUTE_CONSEC label=t layer_class=all mean_overlap=0.5000"), "{lines:#?}");
        assert!(has("ROUTE_WINDOW label=t w=3 distinct_per_visit=4.000"), "{lines:#?}");
        assert!(has("ROUTE_BYTES label=t w=2 expert_read_ratio=1.5000"), "{lines:#?}");
        assert!(has("ROUTE_BIT5 label=t layer_class=all pick_share_5bit=0.5000 expert_share_5bit=0.5000"), "{lines:#?}");
        assert!(has("ROUTE_SUMMARY label=t rows=3"), "{lines:#?}");
    }
}
