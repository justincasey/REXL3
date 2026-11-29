## New features and improvements

- Added Inkling 2's vision path on rank 0: image decoding with the checkerboard alpha composite (PNG and WebP, no resize, whole 40-px
  cell padding, a refusal over the image-token cap), the 23-layer PE-style tower and the 2x2 merge projector (`gb_cuda::inkling2::vision`),
  the encoder and the splice of the feature rows into the prefill. Preprocessing matches Hugging Face's `pixel_values` and vLLM's
  normalisation bit for bit; the tower against Hugging Face's fp32 tower has per-token cosine at least 0.9954 (mean at least 0.99966);
  a row's bits depend on its image alone. Encode on one GB10: 1024x1024 in 142 ms, 2048x1536 in 853 ms.
