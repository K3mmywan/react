# REACT implementation

`offline_compress.py` is the paper-facing offline compiler. It emits the
default unpruned `react` package used by both tables, the TABLE VI Video-only and Texture-only (BC1) variants, or the optional pruned `paper_10pct` package. The
decoder and renderer are invoked by `methods/react_worker.py` under the same
CSL/Memory/FPS contract as every baseline.

The custom CUDA rasterizer, NVDEC loader, BC texture loaders, and codec Python
package are installed as `third_party/REACT` by the release bundle. NVIDIA
Video Codec SDK and Texture Tools binaries remain external dependencies.
