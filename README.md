# Strict Lower Bound $C_{1b} > 0.3807800$ for Erdős's Minimum Overlap Constant

**Author:** J. P. Samar (`@jsamar`)  
**Date:** 30 December 2026  
**Result:** $C_{1b} > 0.3807800$ (`+19.69 ppm` above the prior record `0.38076031*` `[NW2026-1b-lb5]`, certified global `min_margin = +1.827e-10`).

## Summary of Proof & Dual Independent Verification

This repository contains the cryptographic checksum manifest and **two completely independent, zero-shared-code verifiers** certifying $C_{1b} > 0.3807800$ over the full continuous domain $L^2(0,1)$ (the search engine is private):

- **Proof Tree:** `267 / 267` closed canonical subtrees from the exact root domain (`root_frontier.npz`), `92,662` total certified leaves, `0` open boxes.
- **Method:** Continuous-$L^2(0,1)$ Diamond-X + Theorem 2 (diagonal interval) & Theorem 4 (cross-interval) SDP dual certificates with exact dyadic Woodbury domain contractions (`impB`, `impE`) and RLT cuts.
- **Verifier #1 (Python 120-bit Clean-Room Replay — `replay_diamond_proof.py`):**
  - `267 / 267` subtrees **PASSED**, `0` failures, `0` open boxes.
  - Global certified `min_margin = +1.827e-10` above `T = 0.3807800`.
- **Verifier #2 (Standalone C++17 80-bit Hardware-Interval Verifier — `independent_interval_verifier.cpp`):**
  - Zero external `.npz` tables — builds all quadrature/Fourier enclosures from first principles in 80-bit extended precision (`long double`) with `-frounding-math -fno-fast-math`.
  - `267 / 267` subtrees **PASSED**, `0` failures.

## Cryptographic Digests (SHA-256)

- `diamond_proof_03807800.bin` (`3,930.4 MB`, split into `<= 1.9 GB` release assets):  
  `b543e63bf15abd63ed2e9d6df55a899da8031b9ca0d2c4c91fabd4cdedfaefd0`
- `root_frontier.npz`:  
  `1988c74c8384d104a4cd3ce8fe9b699e67238810a8c59fda32c776e5c78019bf`
- Full 269-file checksum manifest: see [`SHA256SUMS_03807800_COMPLETE.txt`](SHA256SUMS_03807800_COMPLETE.txt).

## One-Command Independent C++17 Verification

Download the release chunks (`diamond_proof_03807800.bin.part00`, `diamond_proof_03807800.bin.part01`, `diamond_proof_03807800.bin.part02`) from the pinned GitHub Release and run:

```bash
# 1. Reassemble and verify SHA-256
cat diamond_proof_03807800.bin.part* > diamond_proof_03807800.bin
echo "b543e63bf15abd63ed2e9d6df55a899da8031b9ca0d2c4c91fabd4cdedfaefd0  diamond_proof_03807800.bin" | sha256sum -c -

# 2. Compile standalone C++17 80-bit hardware-interval verifier
g++ -O3 -std=c++17 -frounding-math -fno-fast-math -fopenmp \
    independent_interval_verifier.cpp -lopenblas -o independent_interval_verifier

# 3. Verify all 267 subtrees (supports --start-idx / --end-idx for parallel sharding)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=$(nproc) \
    ./independent_interval_verifier diamond_proof_03807800.bin 0.3807800
```

## License

Apache-2.0.
