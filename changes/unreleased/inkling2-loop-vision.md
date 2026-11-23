## New features and improvements

- Added the vision path of the Inkling 2 Mini family (`inkling2_loop`): the image tower runs its 6-bit EXL3 attention, MLP and projector
  linears through the dense EXL3 launch path and ends at the text width, the tower's BF16 biases are added exactly as stored, and the
  family has its own image encoder and prefill splice. The tests compare the tower with a reference built from the pinned Hugging Face
  tower on the pack's own weights, and the image preprocessing with Hugging Face's image processor byte for byte. The family does not
  serve yet: connecting the encoder to its engine is a separate change.
