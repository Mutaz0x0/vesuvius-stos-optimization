# STOS | Bounded-memory probability finalization on PHerc1667

The patch reuses the private float32 sum buffer after blending instead of allocating a third full volume. A dense block uses in-place NumPy operations. A partially covered block gathers only within a 1,048,576-element window and restores uncovered voxels to zero. NPZ output skips unnecessary uint8 conversion. Zarr quantization reuses the probability buffer after its last float use.

## Observed results

Windows, Python 3.14.3, NumPy 2.5.4, PyTorch 2.16.0 CPU, four threads, teacher checkpoint, float32, batch 1, step 64, output stride 1. Four uncompressed Zarr chunks from PHerc1667, scan 20251217075048, level 0, global ZYX origin (18432, 7552, 7552), shape (128, 256, 256). Three boxes include two disjoint crops and a larger overlapping crop. All have full coverage.

| Local ZYX origin | Shape | Original finalization | Patched finalization | Original / patched peak extra MiB |
|---|---|---:|---:|---:|
| 0,0,0 | 125 x 125 x 125 | 36.80 ms | 10.25 ms | 31.67 / <0.01 |
| 0,128,128 | 125 x 125 x 125 | 40.01 ms | 9.83 ms | 31.67 / <0.01 |
| 0,0,0 | 125 x 245 x 245 | 164.00 ms | 47.74 ms | 121.64 / <0.01 |

Both implementations ran the full infer_bbox path. Float32 outputs matched byte for byte on this machine. The uint8 arrays also matched. Times in the table are medians of five replays of the finalization code on actual accumulated model outputs. tracemalloc starts after input allocation. These figures exclude model execution and existing buffers. See v2.log.

Separate Windows processes on the largest crop recorded peak working sets of 777.92 and 746.06 MiB, respectively. One inference per process took 16.01 and 15.74 seconds. This is a single observation per variant, insufficient to claim a general end-to-end speedup. See base.log and fast.log. No GPU, disk writer, downstream pyramid, or accuracy comparison against hand labels was tested. This change targets memory usage. It does not establish better ink detection. Additional sparse synthetic tests exercise zero weights and block boundaries.

## Reproduce

Use a fresh directory with Git, Python, NumPy and CPU PyTorch installed. The run used the versions above. preparation downloads roughly 111 MB of model weights, scroll data and upstream code from the URLs in sources.txt and verifies SHA-256 hashes. No private account is required for these public files.

    python prepare.py
    python edge.py
    python compare.py
    python compare.py base
    python compare.py fast

The last two commands measure peak working set on Windows only. The comparison uses an in-memory NumPy read_regions adapter for the four raw chunks. It bypasses the remote vc_reader opener and retains the original padding, crop selection, validity checks, model, interpolation and blending. Do not disable Python assertions. The patch can also be applied with git apply low-memory.patch at the root of ScrollPrize/villa revision 4aedfb25892acd8f2b662b6e6d50cc845df5335c. The code and tests were developed with AI assistance. No model weights or CT scans are redistributed in this archive.
