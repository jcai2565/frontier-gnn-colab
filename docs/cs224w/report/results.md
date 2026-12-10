# Results

### 2-D floor plans, mock VLM (noise 0.1)

| policy | VLM | n | success [95% CI] | SPL [95% CI] | path (m) | VLM calls/ep |
|---|---|---|---|---|---|---|
| Expert (sees the map) · full graph | none | 200 | 0.990 [0.975, 1.000] | 0.860 [0.844, 0.877] | 18.4 | 0.0 |
| Expert (sees the map) · rarefied | none | 200 | 0.970 [0.945, 0.990] | 0.842 [0.817, 0.864] | 20.3 | 0.0 |
| GATv2 · rarefied | mock | 200 | 0.945 [0.910, 0.975] | 0.616 [0.574, 0.656] | 34.8 | 28.5 |
| GCN · rarefied | mock | 200 | 0.930 [0.895, 0.965] | 0.588 [0.545, 0.629] | 38.6 | 29.8 |
| GCN (round 0) · full graph | mock | 200 | 0.920 [0.880, 0.955] | 0.586 [0.542, 0.629] | 38.6 | 30.8 |
| GraphSAGE · full graph | mock | 200 | 0.935 [0.900, 0.965] | 0.583 [0.542, 0.625] | 39.4 | 31.0 |
| GATv2 (round 0) · rarefied | mock | 200 | 0.930 [0.895, 0.965] | 0.582 [0.538, 0.627] | 38.7 | 32.1 |
| MLP (no graph) · rarefied | mock | 200 | 0.920 [0.880, 0.955] | 0.571 [0.529, 0.613] | 40.1 | 30.9 |
| GCN · full graph | mock | 200 | 0.930 [0.895, 0.965] | 0.569 [0.527, 0.610] | 40.4 | 31.5 |
| GATv2 · full graph | mock | 200 | 0.925 [0.885, 0.960] | 0.567 [0.524, 0.609] | 38.1 | 30.6 |
| MLP (no graph) · full graph | mock | 200 | 0.900 [0.860, 0.940] | 0.563 [0.518, 0.608] | 41.5 | 30.6 |
| GraphSAGE · rarefied | mock | 200 | 0.900 [0.855, 0.940] | 0.557 [0.512, 0.601] | 40.9 | 31.5 |
| GATv2, no VLM · full graph | mock | 200 | 0.900 [0.860, 0.940] | 0.526 [0.483, 0.570] | 43.4 | 32.6 |
| Library frontier score · full graph | none | 200 | 0.975 [0.950, 0.995] | 0.517 [0.478, 0.561] | 45.9 | 0.0 |
| Library frontier score · rarefied | none | 200 | 0.975 [0.950, 0.995] | 0.511 [0.473, 0.549] | 44.1 | 0.0 |
| GATv2, no VLM · rarefied | mock | 200 | 0.900 [0.860, 0.940] | 0.506 [0.464, 0.550] | 47.7 | 34.9 |
| Library score + VLM · full graph | mock | 200 | 0.935 [0.900, 0.965] | 0.483 [0.452, 0.515] | 42.4 | 35.0 |
| Library score + VLM · rarefied | mock | 200 | 0.950 [0.920, 0.975] | 0.480 [0.449, 0.513] | 43.8 | 36.5 |
| Nearest frontier · full graph | none | 200 | 0.790 [0.735, 0.845] | 0.409 [0.369, 0.449] | 55.3 | 0.0 |
| Nearest frontier · rarefied | none | 200 | 0.770 [0.710, 0.825] | 0.398 [0.357, 0.439] | 56.2 | 0.0 |

### Habitat MP3D, mock VLM (noise 0.1)

| policy | VLM | n | success [95% CI] | SPL [95% CI] | path (m) | VLM calls/ep |
|---|---|---|---|---|---|---|
| Expert (sees the map) · full graph | none | 250 | 0.984 [0.968, 0.996] | 0.695 [0.671, 0.718] | 9.2 | 0.0 |
| Expert (sees the map) · rarefied | none | 250 | 0.964 [0.940, 0.984] | 0.678 [0.650, 0.705] | 9.6 | 0.0 |
| Library score + VLM · full graph | mock | 250 | 0.928 [0.892, 0.956] | 0.607 [0.574, 0.639] | 11.8 | 14.7 |
| GraphSAGE · rarefied | mock | 250 | 0.940 [0.908, 0.968] | 0.606 [0.574, 0.636] | 11.9 | 14.2 |
| GATv2 · rarefied | mock | 250 | 0.940 [0.908, 0.968] | 0.585 [0.553, 0.614] | 12.6 | 14.5 |
| Library score + VLM · rarefied | mock | 250 | 0.948 [0.920, 0.972] | 0.579 [0.547, 0.608] | 12.5 | 14.9 |
| MLP (no graph) · full graph | mock | 250 | 0.956 [0.928, 0.980] | 0.574 [0.544, 0.604] | 12.2 | 15.6 |
| MLP (no graph) · rarefied | mock | 250 | 0.940 [0.912, 0.968] | 0.545 [0.512, 0.579] | 14.9 | 17.7 |
| GATv2 · full graph | mock | 250 | 0.924 [0.892, 0.956] | 0.534 [0.503, 0.563] | 16.6 | 19.4 |
| Library frontier score · full graph | none | 250 | 0.948 [0.920, 0.976] | 0.531 [0.497, 0.566] | 14.3 | 0.0 |
| Library frontier score · rarefied | none | 250 | 0.920 [0.884, 0.952] | 0.522 [0.488, 0.555] | 14.2 | 0.0 |
| Nearest frontier · full graph | none | 250 | 0.888 [0.848, 0.924] | 0.481 [0.450, 0.514] | 18.1 | 0.0 |
| Nearest frontier · rarefied | none | 250 | 0.904 [0.864, 0.936] | 0.475 [0.439, 0.509] | 19.9 | 0.0 |
| GATv2, no VLM · rarefied | mock | 250 | 0.880 [0.840, 0.920] | 0.462 [0.426, 0.495] | 19.5 | 22.9 |
| GATv2, no VLM · full graph | mock | 250 | 0.896 [0.856, 0.932] | 0.428 [0.394, 0.462] | 22.1 | 21.6 |

### Habitat MP3D, Claude scores

| policy | VLM | n | success [95% CI] | SPL [95% CI] | path (m) | VLM calls/ep |
|---|---|---|---|---|---|---|
| Expert (sees the map) · full graph | none | 250 | 0.984 [0.968, 0.996] | 0.695 [0.671, 0.718] | 9.2 | 0.0 |
| Expert (sees the map) · rarefied | none | 250 | 0.964 [0.940, 0.984] | 0.678 [0.650, 0.705] | 9.6 | 0.0 |
| Library score + VLM · full graph | prescored | 250 | 0.960 [0.932, 0.984] | 0.576 [0.548, 0.603] | 12.3 | 16.0 |
| GraphSAGE · rarefied | prescored | 250 | 0.936 [0.904, 0.964] | 0.570 [0.540, 0.598] | 12.5 | 15.4 |
| Library score + VLM · rarefied | prescored | 250 | 0.936 [0.904, 0.964] | 0.547 [0.515, 0.579] | 14.4 | 17.6 |
| GATv2 · rarefied | prescored | 250 | 0.908 [0.868, 0.940] | 0.544 [0.509, 0.579] | 16.1 | 18.3 |
| Library frontier score · full graph | none | 250 | 0.948 [0.920, 0.976] | 0.531 [0.497, 0.566] | 14.3 | 0.0 |
| MLP (no graph) · full graph | prescored | 250 | 0.932 [0.900, 0.960] | 0.524 [0.493, 0.556] | 14.0 | 19.2 |
| Library frontier score · rarefied | none | 250 | 0.920 [0.884, 0.952] | 0.522 [0.488, 0.555] | 14.2 | 0.0 |
| MLP (no graph) · rarefied | prescored | 250 | 0.932 [0.896, 0.960] | 0.519 [0.487, 0.548] | 13.8 | 19.4 |
| GATv2 · full graph | prescored | 250 | 0.892 [0.852, 0.932] | 0.502 [0.467, 0.537] | 19.6 | 18.9 |
| Nearest frontier · full graph | none | 250 | 0.888 [0.848, 0.924] | 0.481 [0.450, 0.514] | 18.1 | 0.0 |
| Nearest frontier · rarefied | none | 250 | 0.904 [0.864, 0.936] | 0.475 [0.439, 0.509] | 19.9 | 0.0 |

### Habitat MP3D, SigLIP scores

| policy | VLM | n | success [95% CI] | SPL [95% CI] | path (m) | VLM calls/ep |
|---|---|---|---|---|---|---|
| Expert (sees the map) · full graph | none | 250 | 0.984 [0.968, 0.996] | 0.695 [0.671, 0.718] | 9.2 | 0.0 |
| Expert (sees the map) · rarefied | none | 250 | 0.964 [0.940, 0.984] | 0.678 [0.650, 0.705] | 9.6 | 0.0 |
| Library frontier score · full graph | none | 250 | 0.948 [0.920, 0.976] | 0.531 [0.497, 0.566] | 14.3 | 0.0 |
| Library frontier score · rarefied | none | 250 | 0.920 [0.884, 0.952] | 0.522 [0.488, 0.555] | 14.2 | 0.0 |
| GraphSAGE · rarefied | prescored-siglip | 250 | 0.928 [0.896, 0.956] | 0.516 [0.485, 0.547] | 15.2 | 17.7 |
| Library score + VLM · full graph | prescored-siglip | 250 | 0.888 [0.844, 0.928] | 0.507 [0.472, 0.540] | 15.7 | 18.1 |
| Library score + VLM · rarefied | prescored-siglip | 250 | 0.928 [0.896, 0.956] | 0.494 [0.461, 0.526] | 16.5 | 21.0 |
| Nearest frontier · full graph | none | 250 | 0.888 [0.848, 0.924] | 0.481 [0.450, 0.514] | 18.1 | 0.0 |
| Nearest frontier · rarefied | none | 250 | 0.904 [0.864, 0.936] | 0.475 [0.439, 0.509] | 19.9 | 0.0 |
| GATv2 · rarefied | prescored-siglip | 250 | 0.896 [0.856, 0.932] | 0.464 [0.431, 0.496] | 18.9 | 21.0 |
| GATv2 · full graph | prescored-siglip | 250 | 0.904 [0.868, 0.936] | 0.456 [0.424, 0.487] | 19.3 | 20.2 |
| MLP (no graph) · rarefied | prescored-siglip | 250 | 0.868 [0.824, 0.908] | 0.443 [0.410, 0.476] | 17.6 | 18.8 |
| MLP (no graph) · full graph | prescored-siglip | 250 | 0.876 [0.832, 0.916] | 0.428 [0.395, 0.460] | 19.8 | 19.9 |

### 2-D, round 1 with vs without the per-episode cap (noise 0.1)

| policy | VLM | n | success [95% CI] | SPL [95% CI] | path (m) | VLM calls/ep |
|---|---|---|---|---|---|---|
| GCN (round 1, capped) · rarefied | mock | 200 | 0.940 [0.905, 0.970] | 0.617 [0.575, 0.660] | 36.1 | 30.0 |
| GATv2 · rarefied | mock | 200 | 0.945 [0.910, 0.975] | 0.616 [0.574, 0.656] | 34.8 | 28.5 |
| GraphSAGE (round 1, capped) · full graph | mock | 200 | 0.940 [0.905, 0.970] | 0.606 [0.564, 0.648] | 36.2 | 28.7 |
| GraphSAGE (round 1, capped) · rarefied | mock | 200 | 0.930 [0.890, 0.965] | 0.602 [0.561, 0.642] | 37.2 | 29.3 |
| GCN · rarefied | mock | 200 | 0.930 [0.895, 0.965] | 0.588 [0.545, 0.629] | 38.6 | 29.8 |
| GATv2 (round 1, capped) · rarefied | mock | 200 | 0.940 [0.905, 0.970] | 0.586 [0.545, 0.627] | 37.2 | 30.4 |
| GraphSAGE · full graph | mock | 200 | 0.935 [0.900, 0.965] | 0.583 [0.542, 0.625] | 39.4 | 31.0 |
| GATv2, no VLM (round 1, capped) · full graph | mock | 200 | 0.920 [0.880, 0.955] | 0.572 [0.529, 0.616] | 40.8 | 32.1 |
| MLP (no graph) · rarefied | mock | 200 | 0.920 [0.880, 0.955] | 0.571 [0.529, 0.613] | 40.1 | 30.9 |
| GATv2 (round 1, capped) · full graph | mock | 200 | 0.945 [0.910, 0.975] | 0.569 [0.529, 0.609] | 38.6 | 32.4 |
| GCN · full graph | mock | 200 | 0.930 [0.895, 0.965] | 0.569 [0.527, 0.610] | 40.4 | 31.5 |
| GATv2 · full graph | mock | 200 | 0.925 [0.885, 0.960] | 0.567 [0.524, 0.609] | 38.1 | 30.6 |
| GCN (round 1, capped) · full graph | mock | 200 | 0.930 [0.895, 0.965] | 0.564 [0.522, 0.604] | 38.1 | 31.6 |
| MLP (no graph) · full graph | mock | 200 | 0.900 [0.860, 0.940] | 0.563 [0.518, 0.608] | 41.5 | 30.6 |
| GraphSAGE · rarefied | mock | 200 | 0.900 [0.855, 0.940] | 0.557 [0.512, 0.601] | 40.9 | 31.5 |
| GATv2, no VLM (round 1, capped) · rarefied | mock | 200 | 0.920 [0.880, 0.955] | 0.546 [0.503, 0.589] | 41.5 | 32.8 |
| GATv2, no VLM · full graph | mock | 200 | 0.900 [0.860, 0.940] | 0.526 [0.483, 0.570] | 43.4 | 32.6 |
| GATv2, no VLM · rarefied | mock | 200 | 0.900 [0.860, 0.940] | 0.506 [0.464, 0.550] | 47.7 | 34.9 |

### Habitat SPL per goal

| goal | Library score + VLM · full graph [mock] | Library score + VLM · rarefied [mock] | GATv2 · full graph [mock] | GATv2 · rarefied [mock] | GATv2, no VLM · full graph [mock] | GATv2, no VLM · rarefied [mock] | MLP (no graph) · full graph [mock] | MLP (no graph) · rarefied [mock] | GraphSAGE · rarefied [mock] | Expert (sees the map) · full graph [none] | Expert (sees the map) · rarefied [none] | Library frontier score · full graph [none] | Library frontier score · rarefied [none] | Nearest frontier · full graph [none] | Nearest frontier · rarefied [none] | Library score + VLM · full graph [prescored] | Library score + VLM · rarefied [prescored] | GATv2 · full graph [prescored] | GATv2 · rarefied [prescored] | MLP (no graph) · full graph [prescored] | MLP (no graph) · rarefied [prescored] | GraphSAGE · rarefied [prescored] | Library score + VLM · full graph [prescored-siglip] | Library score + VLM · rarefied [prescored-siglip] | GATv2 · full graph [prescored-siglip] | GATv2 · rarefied [prescored-siglip] | MLP (no graph) · full graph [prescored-siglip] | MLP (no graph) · rarefied [prescored-siglip] | GraphSAGE · rarefied [prescored-siglip] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bed | 0.68 (n=50) | 0.63 (n=50) | 0.48 (n=50) | 0.66 (n=50) | 0.21 (n=50) | 0.33 (n=50) | 0.58 (n=50) | 0.56 (n=50) | 0.70 (n=50) | 0.77 (n=50) | 0.75 (n=50) | 0.58 (n=50) | 0.48 (n=50) | 0.31 (n=50) | 0.31 (n=50) | 0.53 (n=50) | 0.54 (n=50) | 0.28 (n=50) | 0.37 (n=50) | 0.40 (n=50) | 0.47 (n=50) | 0.49 (n=50) | 0.38 (n=50) | 0.40 (n=50) | 0.23 (n=50) | 0.27 (n=50) | 0.24 (n=50) | 0.28 (n=50) | 0.39 (n=50) |
| sink | 0.47 (n=50) | 0.50 (n=50) | 0.52 (n=50) | 0.48 (n=50) | 0.35 (n=50) | 0.39 (n=50) | 0.48 (n=50) | 0.37 (n=50) | 0.48 (n=50) | 0.59 (n=50) | 0.58 (n=50) | 0.46 (n=50) | 0.47 (n=50) | 0.46 (n=50) | 0.40 (n=50) | 0.51 (n=50) | 0.50 (n=50) | 0.47 (n=50) | 0.50 (n=50) | 0.48 (n=50) | 0.45 (n=50) | 0.51 (n=50) | 0.43 (n=50) | 0.47 (n=50) | 0.41 (n=50) | 0.41 (n=50) | 0.39 (n=50) | 0.44 (n=50) | 0.40 (n=50) |
| sofa | 0.63 (n=50) | 0.61 (n=50) | 0.53 (n=50) | 0.57 (n=50) | 0.57 (n=50) | 0.54 (n=50) | 0.62 (n=50) | 0.60 (n=50) | 0.63 (n=50) | 0.68 (n=50) | 0.72 (n=50) | 0.57 (n=50) | 0.57 (n=50) | 0.60 (n=50) | 0.56 (n=50) | 0.61 (n=50) | 0.61 (n=50) | 0.60 (n=50) | 0.62 (n=50) | 0.52 (n=50) | 0.58 (n=50) | 0.60 (n=50) | 0.61 (n=50) | 0.50 (n=50) | 0.57 (n=50) | 0.58 (n=50) | 0.54 (n=50) | 0.55 (n=50) | 0.64 (n=50) |
| toilet | 0.51 (n=50) | 0.48 (n=50) | 0.46 (n=50) | 0.47 (n=50) | 0.38 (n=50) | 0.36 (n=50) | 0.48 (n=50) | 0.46 (n=50) | 0.47 (n=50) | 0.62 (n=50) | 0.54 (n=50) | 0.35 (n=50) | 0.37 (n=50) | 0.41 (n=50) | 0.39 (n=50) | 0.48 (n=50) | 0.36 (n=50) | 0.47 (n=50) | 0.45 (n=50) | 0.47 (n=50) | 0.44 (n=50) | 0.51 (n=50) | 0.44 (n=50) | 0.43 (n=50) | 0.45 (n=50) | 0.43 (n=50) | 0.36 (n=50) | 0.38 (n=50) | 0.47 (n=50) |
| tv_monitor | 0.75 (n=50) | 0.68 (n=50) | 0.68 (n=50) | 0.74 (n=50) | 0.64 (n=50) | 0.70 (n=50) | 0.72 (n=50) | 0.73 (n=50) | 0.75 (n=50) | 0.82 (n=50) | 0.80 (n=50) | 0.69 (n=50) | 0.72 (n=50) | 0.63 (n=50) | 0.71 (n=50) | 0.75 (n=50) | 0.72 (n=50) | 0.69 (n=50) | 0.78 (n=50) | 0.75 (n=50) | 0.66 (n=50) | 0.73 (n=50) | 0.68 (n=50) | 0.67 (n=50) | 0.62 (n=50) | 0.63 (n=50) | 0.62 (n=50) | 0.57 (n=50) | 0.68 (n=50) |

### Imitation learning, round r0

| model | params | train decisions | best val regret (m) | best val top-1 |
|---|---|---|---|---|
| GATv2 (round 0) | 35393 | 51129 | 0.528 | 0.567 |
| GATv2 (round 0) | 35393 | 51622 | 0.490 | 0.733 |
| GATv2, no VLM (round 0) | 34945 | 51129 | 0.561 | 0.549 |
| GATv2, no VLM (round 0) | 34945 | 51622 | 0.509 | 0.740 |
| GCN (round 0) | 22337 | 51129 | 0.528 | 0.560 |
| GCN (round 0) | 22337 | 51622 | 0.521 | 0.716 |
| MLP (no graph) (round 0) | 9473 | 51129 | 0.640 | 0.525 |
| MLP (no graph) (round 0) | 9473 | 51622 | 0.563 | 0.694 |
| GraphSAGE (round 0) | 34625 | 51129 | 0.537 | 0.564 |
| GraphSAGE (round 0) | 34625 | 51622 | 0.513 | 0.723 |

### Imitation learning, round r1

| model | params | train decisions | best val regret (m) | best val top-1 |
|---|---|---|---|---|
| GATv2 | 35393 | 109492 | 1.377 | 0.403 |
| GATv2 | 35393 | 109725 | 1.304 | 0.613 |
| GATv2, no VLM | 34945 | 109492 | 1.393 | 0.434 |
| GATv2, no VLM | 34945 | 109725 | 1.395 | 0.607 |
| GCN | 22337 | 109492 | 1.499 | 0.414 |
| GCN | 22337 | 109725 | 1.258 | 0.595 |
| MLP (no graph) | 9473 | 109492 | 1.405 | 0.403 |
| MLP (no graph) | 9473 | 109725 | 1.187 | 0.591 |
| GraphSAGE | 34625 | 109492 | 1.493 | 0.436 |
| GraphSAGE | 34625 | 109725 | 1.164 | 0.581 |

### Imitation learning, round r1cap

| model | params | train decisions | best val regret (m) | best val top-1 |
|---|---|---|---|---|
| GATv2 (round 1, capped) | 35393 | 75426 | 1.001 | 0.477 |
| GATv2 (round 1, capped) | 35393 | 75038 | 0.871 | 0.659 |
| GATv2, no VLM (round 1, capped) | 34945 | 75426 | 1.002 | 0.490 |
| GATv2, no VLM (round 1, capped) | 34945 | 75038 | 0.873 | 0.655 |
| GCN (round 1, capped) | 22337 | 75426 | 1.021 | 0.483 |
| GCN (round 1, capped) | 22337 | 75038 | 0.866 | 0.649 |
| GraphSAGE (round 1, capped) | 34625 | 75426 | 1.012 | 0.496 |
| GraphSAGE (round 1, capped) | 34625 | 75038 | 0.831 | 0.656 |

### Does Claude's score track distance to the goal?

| goal | viewpoints | Spearman ρ (score vs distance) |
|---|---|---|
| bed | 198 | -0.75 |
| toilet | 198 | -0.62 |
| sofa | 198 | -0.43 |
| tv_monitor | 198 | -0.19 |
| sink | 198 | -0.62 |

### Does SigLIP's score track distance to the goal?

| goal | viewpoints | Spearman ρ (score vs distance) |
|---|---|---|
| bed | 198 | -0.57 |
| toilet | 198 | -0.55 |
| sofa | 198 | -0.59 |
| tv_monitor | 198 | -0.42 |
| sink | 198 | -0.55 |

Pre-scoring cost (Batches API): ~$6.65
