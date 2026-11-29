//! Element dtype conversions the draft's quantised projections need: the fp8 and fp4 weight kernels accumulate in fp32 and write
//! fp16, while the draft's pipeline holds bf16 between layers. One element per thread, round to nearest even, no state between
//! elements (`csrc/draft_quant.cu`).

use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_f16_to_bf16(inp: *const c_void, out: *mut c_void, n: i32, stream: *mut c_void) -> i32;
    }
}

/// `out` (bf16 `[n]`) = `src` (fp16 `[n]`), asynchronous on `stream`.
pub fn f16_to_bf16(src: &DevBuf, out: &mut DevBuf, n: usize, stream: &Stream) -> Result<(), CudaError> {
    if out.bytes() < n * 2 || src.bytes() < n * 2 {
        return Err(CudaError(1));
    }
    if n == 0 {
        return Ok(());
    }
    unsafe { CudaError::check(ffi::gb_f16_to_bf16(src.ptr(), out.ptr(), n as i32, stream.raw())) }
}
