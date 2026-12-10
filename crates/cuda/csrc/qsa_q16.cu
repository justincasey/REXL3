// gb-nvcc: --fmad=false
// The QSA sparse-attention kernels of qsa.cu, built for 16 query heads over 2 KV heads (groups of 8: the full-attention
// layers of the qwen4_moe trunk of Cyber-Frost-35B, head dim 256). One source: this file only sets the layer shape and
// suffixes the two launchers that touch it `_q16` (`gb_qsa_attend_q16`, `gb_qsa_merge_q16`); the indexer stage, pool,
// scores and selection read no query-head count and are qsa.cu's shared exports.
#define GB_QSA_NQ 16
#define GB_QSA_NS qsa_q16
#define GB_QSA_SKIP_SHARED
#define GB_QSA_EXPORT(name) name##_q16
#include "qsa.cu"
