## New features and improvements

- Inkling 2 layer partials cross the ranks as bf16 (a rank partial is a bf16 held as f32, so the sums are the same bits at half the
  bytes; `REXL3_INKLING2_PART_BF16=0` turns it off), prefill reduce-scatters and all-gathers large layer sums in bf16
  (`REXL3_INKLING2_RS_BF16`, `REXL3_INKLING2_AG_BF16`, default on), and decode collectives run over a RoCE mesh (one kernel stages the
  operand, writes it to the three peers by RDMA and sums in rank order: 33.7 us against NCCL's 61.6 us for 8 rows on four nodes with no
  compute; NCCL stays for larger messages and as the fallback every rank takes together).

## Bug fixes

- The choice between the f32 and the bf16 gather of a layer sum no longer depends on rank 0 alone: a dump-ops run took the f32 path on
  rank 0 and the bf16 path on ranks 1 to 3, a size mismatch inside one NCCL group.
