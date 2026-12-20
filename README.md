# goDCT

goDCT ("Good Old DCT") is a codec for sparse signed distance fields. It stores the field as DCT-coded blocks of 8 x 8 x 8 voxels along the surface, plus a block layer that labels every other block as seen empty or unknown.

The format is specified in [`docs/spec.md`](docs/spec.md).
