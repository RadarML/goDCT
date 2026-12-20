# goDCT

goDCT ("Good Old DCT") is a codec for sparse signed distance fields. It codes a field in independent chunks, each a box of blocks of 8 x 8 x 8 voxels: blocks along the surface are stored as a few quantized DCT coefficients, and every other block is marked empty or unknown. The format is specified in [`docs/spec.md`](docs/spec.md).
