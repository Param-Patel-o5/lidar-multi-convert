# LAZ Compression Verification (`lazrs` via `laspy[lazrs]>=2.6.0`)

- Backend: `laspy` `2.6.1` with `LazBackend.LazrsParallel`
- Every output verified `header.are_points_compressed == True` and **bit-identical** decoded `x, y, z, intensity` vs. uncompressed LAS.

| Workload | Points | LAS (MiB) | LAZ (MiB) | LAS (MiB/Mpts) | LAZ (MiB/Mpts) | Ratio vs LAS | Space Saved | LAZ Conv Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ouster` | 1,080,865 | 28.86 | 2.77 | 26.70 | 2.56 | 0.096 | 90.4% | 0.75 |
| `velodyne` | 1,127,124 | 30.10 | 5.73 | 26.70 | 5.09 | 0.190 | 81.0% | 0.87 |
| `hesai_pandar128` | 1,174,534 | 31.36 | 6.34 | 26.70 | 5.40 | 0.202 | 79.8% | 15.56 |
| `hesai_xt32m1x` | 998,506 | 26.66 | 4.92 | 26.70 | 4.93 | 0.185 | 81.5% | 10.95 |
| `livox_pcap` | 1,000,025 | 26.70 | 5.57 | 26.70 | 5.57 | 0.209 | 79.1% | 1.06 |
| `livox_lvx2` | 1,000,000 | 26.70 | 4.13 | 26.70 | 4.13 | 0.155 | 84.5% | 1.35 |
