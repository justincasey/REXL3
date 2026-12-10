//! Host tests for the completion-tracked n-gram warm worker. Every test builds a real, small
//! n-gram safetensors sidecar in a temp directory and mmaps it through [`NgramTable::open`] —
//! no mocks of the behavior under test.

use super::*;
use gb_cuda::ple::ROW;
use std::path::PathBuf;
use std::sync::Arc;

/// Rows for the "large" warm file: 64 MiB of real trellis payload at K=8.
const LARGE_ROWS: usize = 414_000;
/// Small table for success/idempotence/failure tests.
const SMALL_ROWS: usize = 64;
const K: usize = 8;
const HEADS_PER_NGRAM: usize = 8;

fn cfg_for_test() -> FlashNextConfig {
    let root: serde_json::Value =
        serde_json::from_str(include_str!("../../../../../testdata/qwen_flash_next/config.json")).unwrap();
    let mut cfg = FlashNextConfig::from_json(&root).unwrap();
    cfg.heads_per_ngram = HEADS_PER_NGRAM;
    cfg
}

fn unique_dir(tag: &str) -> PathBuf {
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rexl3-fn-ngram-warm-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Write a real safetensors sidecar with `rows` trellis rows. Returns the dir, the config the
/// table opens with, and the total file length the warm worker must fault.
fn write_ngram_file(rows: usize, tag: &str) -> (PathBuf, FlashNextConfig, u64) {
    let cfg = cfg_for_test();
    let dir = unique_dir(tag);
    let layer = cfg.ple_layer_ids.first().copied().unwrap() - 1;
    let p = format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding");
    let words = inventory::ngram_row_words(K);
    let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;

    let trellis_len = rows * words * 2;
    let offsets_len = heads * 8;
    let sizes_len = heads * 8;
    let mult_len = 3 * 8;
    let bias_len = heads * ROW * 2;
    let mut at = 0usize;
    let mut span = |len: usize| -> (usize, usize) {
        let s = at;
        at += len;
        (s, s + len)
    };
    let (t0, t1) = span(trellis_len);
    let (o0, o1) = span(offsets_len);
    let (s0, s1) = span(sizes_len);
    let (m0, m1) = span(mult_len);
    let (b0, b1) = span(bias_len);

    let mut tensors = serde_json::Map::new();
    tensors.insert(
        format!("{p}.shard_0.trellis"),
        serde_json::json!({"dtype": "I16", "shape": [rows, words], "data_offsets": [t0, t1]}),
    );
    tensors.insert(format!("{p}.head_offsets"), serde_json::json!({"dtype": "I64", "shape": [heads], "data_offsets": [o0, o1]}));
    tensors
        .insert(format!("{p}.head_vocab_sizes"), serde_json::json!({"dtype": "I64", "shape": [heads], "data_offsets": [s0, s1]}));
    tensors.insert(format!("{p}.layer_multipliers"), serde_json::json!({"dtype": "I64", "shape": [3], "data_offsets": [m0, m1]}));
    tensors
        .insert(format!("{p}.head_bias"), serde_json::json!({"dtype": "F16", "shape": [heads, ROW], "data_offsets": [b0, b1]}));
    let mut meta = serde_json::Map::new();
    meta.insert("format".into(), serde_json::Value::String("exl3_ngram_trellis".into()));
    meta.insert("codebook".into(), serde_json::Value::String("mul1".into()));
    meta.insert("K".into(), serde_json::Value::String(K.to_string()));
    meta.insert("rows".into(), serde_json::Value::String(rows.to_string()));
    meta.insert("shard_rows".into(), serde_json::Value::String(rows.to_string()));
    meta.insert("row_dim".into(), serde_json::Value::String("160".into()));
    let mut root = serde_json::Map::new();
    root.insert("__metadata__".into(), serde_json::Value::Object(meta));
    for (name, t) in tensors {
        root.insert(name, t);
    }
    let header = serde_json::Value::Object(root).to_string();
    let header_len = header.len();

    let path = dir.join(inventory::NGRAM_FILE);
    let mut file = std::fs::File::create(&path).unwrap();
    use std::io::Write;
    file.write_all(&(header_len as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();

    // trellis: deterministic pattern, not zeros (a sparse-cache fast path must not hide the read)
    let mut chunk = vec![0u8; 1 << 20];
    for (i, b) in chunk.iter_mut().enumerate() {
        *b = (i.wrapping_mul(31) % 251) as u8;
    }
    let mut left = trellis_len;
    while left > 0 {
        let n = left.min(chunk.len());
        file.write_all(&chunk[..n]).unwrap();
        left -= n;
    }
    for _ in 0..heads {
        file.write_all(&0i64.to_le_bytes()).unwrap();
    }
    for _ in 0..heads {
        file.write_all(&(rows as i64).to_le_bytes()).unwrap();
    }
    for m in [101i64, 1009, 10007] {
        file.write_all(&m.to_le_bytes()).unwrap();
    }
    let bias = vec![0u16; heads * ROW];
    for w in bias {
        file.write_all(&w.to_le_bytes()).unwrap();
    }
    file.flush().unwrap();
    drop(file);
    (dir, cfg, path.metadata().unwrap().len())
}

fn open_large() -> (PathBuf, Arc<NgramTable>, u64) {
    let (dir, cfg, len) = write_ngram_file(LARGE_ROWS, "large");
    let table = Arc::new(NgramTable::open(&dir, &cfg).unwrap());
    (dir, table, len)
}

fn open_small(tag: &str) -> (PathBuf, Arc<NgramTable>, u64) {
    let (dir, cfg, len) = write_ngram_file(SMALL_ROWS, tag);
    let table = Arc::new(NgramTable::open(&dir, &cfg).unwrap());
    (dir, table, len)
}

#[test]
fn the_test_fixture_opens_a_real_small_ngram_table() {
    let (dir, table, len) = open_small("open");
    assert_eq!(table.rows, SMALL_ROWS);
    assert_eq!(table.words, inventory::ngram_row_words(K));
    assert!(len > (SMALL_ROWS * inventory::ngram_row_words(K) * 2) as u64);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn warm_reports_completion_only_after_every_byte_is_read() {
    let (dir, table, len) = open_large();
    let h = table.warm();
    // 64 MiB of real data through 1 MiB chunks: the worker cannot have finished this fast.
    assert!(h.done().is_none(), "warm worker finished before the test could observe it running");
    h.wait().unwrap();
    assert_eq!(h.done(), Some(Ok(())));
    assert_eq!(h.bytes_read(), len, "every byte of the mmap file must be faulted");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn finish_warm_blocks_until_the_worker_completes() {
    let (dir, table, len) = open_large();
    let h = table.warm();
    // the readiness gate: finish must not return before the worker's final byte is read
    finish_warm(Some(h.clone())).unwrap();
    assert_eq!(h.bytes_read(), len);
    assert_eq!(h.done(), Some(Ok(())));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn warm_failure_propagates_an_explicit_error_naming_the_file() {
    let (dir, table, _len) = open_small("fail");
    // the map stays valid (it owns its fd), but the worker's own open now fails: a real I/O failure
    std::fs::remove_file(dir.join(inventory::NGRAM_FILE)).unwrap();
    let h = table.warm();
    let err = finish_warm(Some(h.clone())).unwrap_err();
    assert!(err.contains(inventory::NGRAM_FILE), "{err}");
    assert!(err.contains("warm"), "{err}");
    assert_eq!(h.done(), Some(Err(err.clone())));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn disabled_warm_starts_no_worker_and_finishes_immediately() {
    let (dir, table, _len) = open_small("off");
    assert!(warm_if(false, &table).is_none());
    assert!(finish_warm(None).is_ok());
    assert!(warm_preflight(false, Some(&table)).is_ok(), "off bypass must not touch the table");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn repeated_warm_shares_one_worker_and_stays_idempotent() {
    let (dir, table, _len) = open_small("idem");
    let h1 = table.warm();
    let h2 = table.warm();
    assert!(Arc::ptr_eq(&h1, &h2), "a second warm must reuse the first worker's handle");
    h1.wait().unwrap();
    let h3 = table.warm();
    assert!(Arc::ptr_eq(&h1, &h3));
    assert_eq!(h3.done(), Some(Ok(())));
    assert!(warm_preflight(true, Some(&table)).is_ok());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_long_gather_on_several_threads_equals_the_one_thread_gather() {
    let (dir, table, _) = open_large();
    let per = table.heads * table.words;
    // a prompt chunk of 1,000 positions after 2 context tokens, with varied ids (the rows land all over the table)
    let history: Vec<u32> = (0..1002u32).map(|i| i.wrapping_mul(2_654_435_761) % 151_000 + 3).collect();
    let n = history.len() - 2;
    assert!(n >= GATHER_PARALLEL_FROM);
    let mut threaded = vec![0u16; n * per];
    table.gather(&history, 2, &mut threaded).unwrap();
    let mut serial = vec![0u16; n * per];
    table.gather_rows(&history, 2, 0, &mut serial).unwrap();
    assert_eq!(threaded, serial, "the threaded gather differs from the one-thread gather");
    assert!(serial.iter().any(|&w| w != 0), "the rows read are not all zeros (the comparison is not vacuous)");
    // a short gather (a decode window) stays on one thread and is the same rows
    let mut short = vec![0u16; 10 * per];
    table.gather(&history[..12], 2, &mut short).unwrap();
    assert_eq!(short, serial[..10 * per]);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_read_ahead_returns_at_once_touches_only_pages_and_drops_a_second_call_or_a_short_history() {
    let (dir, table, _) = open_large();
    let per = table.heads * table.words;
    let history: Vec<u32> = (0..1002u32).map(|i| i.wrapping_mul(2_654_435_761) % 151_000 + 3).collect();
    let n = history.len() - 2;
    let mut serial = vec![0u16; n * per];
    table.gather_rows(&history, 2, 0, &mut serial).unwrap();
    // a history shorter than a threaded gather's is not read ahead
    table.readahead(history[..2 + GATHER_PARALLEL_FROM - 1].to_vec());
    assert!(!READAHEAD_BUSY.load(Ordering::Acquire), "a short history started a read-ahead");
    table.readahead(history.clone());
    // a second read-ahead while the first runs is dropped (the flag stays the first's), and a gather that runs meanwhile
    // reads the same rows
    table.readahead(history.clone());
    let mut during = vec![0u16; n * per];
    table.gather(&history, 2, &mut during).unwrap();
    assert_eq!(during, serial, "a gather beside a read-ahead differs from the one-thread gather");
    let start = std::time::Instant::now();
    while READAHEAD_BUSY.load(Ordering::Acquire) {
        assert!(start.elapsed() < std::time::Duration::from_secs(60), "the read-ahead worker never finished");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let mut after = vec![0u16; n * per];
    table.gather(&history, 2, &mut after).unwrap();
    assert_eq!(after, serial, "a gather after a read-ahead differs from the one-thread gather");
    assert!(serial.iter().any(|&w| w != 0));
    let _ = std::fs::remove_dir_all(dir);
}

/// Rows, per-shard rows and row width of the synthetic `qwen4_ngram_bf16` table (two shards: 4 rows, then 2).
const BF16_ROWS: usize = 6;
const BF16_SHARD_ROWS: usize = 4;
const BF16_DIM: usize = 8;

/// [`cfg_for_test`] at the stage width a `BF16_DIM`-wide table feeds: `heads * row_dim`.
fn bf16_cfg() -> FlashNextConfig {
    let mut cfg = cfg_for_test();
    cfg.ple_embed_dim = ((cfg.ngram_size - 1) * cfg.heads_per_ngram) * BF16_DIM;
    cfg
}

/// Write a real `qwen4_ngram_bf16` sidecar whose BF16 values are distinct normals, with the small parameter tensors
/// between the two shards (so the shards are not contiguous). The header claims `meta_shard_rows` rows a shard and names
/// the head spans `offsets_name`; the shard shapes are always 4 and 2 rows. Returns the dir, the config the table opens
/// with, and every row's BF16 values in file order.
fn write_bf16_ngram_file(
    tag: &str,
    rows: usize,
    shard_rows: usize,
    meta_shard_rows: usize,
    offsets_name: &str,
) -> (PathBuf, FlashNextConfig, Vec<u16>) {
    /// Append one tensor's bytes and its header entry.
    fn add(
        tensors: &mut serde_json::Map<String, serde_json::Value>,
        data: &mut Vec<u8>,
        name: String,
        dtype: &str,
        shape: Vec<usize>,
        bytes: &[u8],
    ) {
        let start = data.len();
        data.extend_from_slice(bytes);
        tensors.insert(name, serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}));
    }

    let cfg = bf16_cfg();
    let dir = unique_dir(tag);
    let layer = cfg.ple_layer_ids.first().copied().unwrap() - 1;
    let embed = format!("model.language_model.layers.{layer}.ple.ple_embedding");
    let p = format!("{embed}.ngram_embedding");
    let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    // 0x3F80 is 1.0; the low bits walk the mantissa, so every value is a distinct f16-representable bf16
    let values: Vec<u16> = (0..rows * BF16_DIM).map(|i| 0x3F80u16.wrapping_add((i as u16) * 3)).collect();
    let i64s = |v: Vec<i64>| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let params: [(String, Vec<usize>, Vec<u8>); 3] = [
        (format!("{embed}.{offsets_name}"), vec![heads], i64s(vec![0i64; heads])),
        (format!("{embed}.ngram_heads_vocab_sizes"), vec![heads], i64s(vec![rows as i64; heads])),
        (format!("{embed}.layer_multipliers"), vec![3], i64s(vec![1, 1, 1])),
    ];

    let mut tensors = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (s, first) in (0..rows).step_by(shard_rows).enumerate() {
        let count = shard_rows.min(rows - first);
        let bytes: Vec<u8> = values[first * BF16_DIM..(first + count) * BF16_DIM].iter().flat_map(|v| v.to_le_bytes()).collect();
        add(&mut tensors, &mut data, format!("{p}.shard_{s}.weight"), "BF16", vec![count, BF16_DIM], &bytes);
        if s == 0 {
            for (name, shape, bytes) in &params {
                add(&mut tensors, &mut data, name.clone(), "I64", shape.clone(), bytes);
            }
        }
    }
    let mut root = serde_json::Map::new();
    root.insert(
        "__metadata__".into(),
        serde_json::json!({
            "format": "qwen4_ngram_bf16", "dtype": "BF16",
            "rows": rows.to_string(), "shard_rows": meta_shard_rows.to_string(),
            "row_dim": BF16_DIM.to_string()
        }),
    );
    for (name, t) in tensors {
        root.insert(name, t);
    }
    let header = serde_json::Value::Object(root).to_string();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&data);
    std::fs::write(dir.join(inventory::NGRAM_FILE), file).unwrap();
    (dir, cfg, values)
}

/// A `qwen4_ngram_bf16` sidecar opens as [`RowFormat::Bf16`], with no code width and no bias, and its gather returns the
/// table rows themselves, widened to the f16 values the PLE stage consumes.
#[test]
fn the_bf16_sidecar_opens_and_gathers_its_rows_as_f16_values() {
    let (dir, cfg, values) =
        write_bf16_ngram_file("bf16-open", BF16_ROWS, BF16_SHARD_ROWS, BF16_SHARD_ROWS, "ngram_heads_offsets");
    let table = NgramTable::open(&dir, &cfg).unwrap();
    let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    assert_eq!(table.format, RowFormat::Bf16);
    assert_eq!((table.rows, table.row, table.words, table.k, table.heads), (BF16_ROWS, BF16_DIM, BF16_DIM, 0, heads));
    assert!(table.head_bias.is_empty(), "a BF16 table adds no bias");
    assert_eq!(table.packed_words(), 0, "a BF16 gather output is the embedding, not decoder input");
    // the fixture's parameters sit between the shards, so the second is not a stride away: the table reads every row
    // through its shard's own extent
    assert_ne!(table.shard_bases[1], table.shard_bases[0] + BF16_SHARD_ROWS * BF16_DIM * 2);

    // with multipliers 1 the three n-grams are t0 ^ t1 ^ t2, 0 ^ 5 ^ 1 = 4 ...: the positions land on rows 5, 4 and 1,
    // so the gather reads both shards (rows 0..3 are the first, 4 and 5 the second)
    let history = [0u32, 0, 5, 1, 3];
    let n = history.len() - 2;
    let per = table.heads * table.words;
    let mut got = vec![0u16; n * per];
    table.gather(&history, 2, &mut got).unwrap();
    let mut ids = vec![0i64; table.heads];
    let mut from_second_shard = false;
    for p in 0..n {
        table.row_ids(history[p + 2], history[p + 1], history[p], &mut ids).unwrap();
        for (j, &id) in ids.iter().enumerate() {
            from_second_shard |= id as usize >= BF16_SHARD_ROWS;
            let row = &values[id as usize * BF16_DIM..(id as usize + 1) * BF16_DIM];
            let want: Vec<u16> = row.iter().map(|&b| widen_bf16(b)).collect();
            assert_eq!(&got[(p * table.heads + j) * BF16_DIM..(p * table.heads + j + 1) * BF16_DIM], &want[..]);
        }
    }
    // the conversion is the f32 value rounded to f16: 1.0, 1.0 + 3 ulp of the bf16 mantissa, ...
    assert_eq!(widen_bf16(0x3F80), 0x3C00);
    assert_eq!(widen_bf16(0xBF80), 0xBC00);
    assert_eq!(gb_cuda::dsv4_kvq4::half_value(widen_bf16(values[3])), f32::from_bits((values[3] as u32) << 16));
    assert!(from_second_shard, "the gather read only the first shard");
    assert!(got.iter().any(|&w| w != got[0]), "every gathered word is the same (the comparison is not vacuous)");
    let _ = std::fs::remove_dir_all(dir);
}

/// The BF16 table's row width, shard shapes and plural head names are each checked by naming the tensor that broke them.
#[test]
fn a_bf16_sidecar_that_disagrees_with_its_config_or_metadata_is_refused_by_name() {
    // a stage wider than heads * row_dim
    let (dir, cfg, _) = write_bf16_ngram_file("bf16-wide", BF16_ROWS, BF16_SHARD_ROWS, BF16_SHARD_ROWS, "ngram_heads_offsets");
    let mut wider = cfg.clone();
    wider.ple_embed_dim += 1;
    let e = NgramTable::open(&dir, &wider).err().expect("a stage wider than heads * row_dim must be refused");
    assert!(e.contains("ple_embed_dim"), "{e}");
    let _ = std::fs::remove_dir_all(dir);

    // metadata says 3 rows a shard, the shapes hold 4
    let (dir, cfg, _) = write_bf16_ngram_file("bf16-shards", BF16_ROWS, BF16_SHARD_ROWS, 3, "ngram_heads_offsets");
    let e = NgramTable::open(&dir, &cfg).err().expect("the sidecar must be refused");
    assert!(e.contains("shard_0.weight"), "{e}");
    let _ = std::fs::remove_dir_all(dir);

    // the packed layout's singular head names instead of the BF16 layout's plural ones
    let (dir, cfg, _) = write_bf16_ngram_file("bf16-names", BF16_ROWS, BF16_SHARD_ROWS, BF16_SHARD_ROWS, "head_offsets");
    let e = NgramTable::open(&dir, &cfg).err().expect("the sidecar must be refused");
    assert!(e.contains("ngram_heads_offsets"), "{e}");
    let _ = std::fs::remove_dir_all(dir);
}

/// A prompt-length gather of a BF16 table spread over several shards: the threaded gather equals the one-thread one,
/// every position is its hashed rows widened, and rows past the first shard are read (each through its own extent).
#[test]
fn a_long_bf16_gather_over_several_shards_equals_each_position_gathered_on_its_own() {
    let (rows, shard_rows) = (256usize, 64usize);
    let (dir, cfg, values) = write_bf16_ngram_file("bf16-long", rows, shard_rows, shard_rows, "ngram_heads_offsets");
    let table = NgramTable::open(&dir, &cfg).unwrap();
    let per = table.heads * table.words;
    // hashed ids spread over all 256 rows, i.e. over all four shards
    let history: Vec<u32> = (0..130u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let n = history.len() - 2;
    assert!(n >= GATHER_PARALLEL_FROM, "the gather must take the threaded path");
    let mut threaded = vec![0u16; n * per];
    table.gather(&history, 2, &mut threaded).unwrap();
    let mut serial = vec![0u16; n * per];
    table.gather_rows(&history, 2, 0, &mut serial).unwrap();
    assert_eq!(threaded, serial, "the threaded gather differs from the one-thread gather");

    let mut ids = vec![0i64; table.heads];
    let mut last_shard_read = false;
    for p in 0..n {
        table.row_ids(history[p + 2], history[p + 1], history[p], &mut ids).unwrap();
        for (j, &id) in ids.iter().enumerate() {
            last_shard_read |= id as usize >= rows - shard_rows;
            let row = &values[id as usize * BF16_DIM..(id as usize + 1) * BF16_DIM];
            let want: Vec<u16> = row.iter().map(|&b| widen_bf16(b)).collect();
            assert_eq!(&serial[(p * table.heads + j) * BF16_DIM..(p * table.heads + j + 1) * BF16_DIM], &want[..]);
        }
    }
    assert!(last_shard_read, "the gather never read the last shard");
    assert!(serial.iter().any(|&w| w != serial[0]));
    let _ = std::fs::remove_dir_all(dir);
}
