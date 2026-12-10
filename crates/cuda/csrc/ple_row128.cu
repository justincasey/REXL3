// gb-nvcc: --fmad=false
// The PLE n-gram row decoder of ple.cu, built for 128-element table rows (qwen4_moe: ple_embed_dim 2,048 over 16 heads). One
// source: this file only sets the row width and suffixes the one launcher that touches it `_r128` (`gb_ple_rows_r128`); the
// stage's projections, gate, conv and ring kernels read no row width and are ple.cu's shared exports.
#define GB_PLE_ROW 128
#define GB_PLE_SKIP_SHARED
#define GB_PLE_EXPORT(name) name##_r128
#include "ple.cu"
