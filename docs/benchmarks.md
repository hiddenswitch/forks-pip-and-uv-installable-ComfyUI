# INT8 ConvRot benchmarks

## Iterations per second

Each stage runs two steps. Throughput is measured on the second step.

| Model                                                                                                                     | RX 7600 | RTX 3060 | RTX 3090 | 1x GB10 | 2x GB10 |
| ------------------------------------------------------------------------------------------------------------------------- | ------: | -------: | -------: | ------: | ------: |
| PAN 2<br><sub>1248x704, 241 frames at 24 fps</sub>                                                                        |  0.0032 |   0.0083 |   0.0181 |  0.0089 |  0.0139 |
| MAGI-2 Preview<br><sub>896x512, 125 frames at 12.5 fps, 44.1 kHz stereo</sub>                                             |  0.0009 |   0.0016 |   0.0041 |  0.0019 |  0.0012 |
| MAGI-2 Preview + Refiner<br><sub>896x512, 125 frames at 12.5 fps → 1920x1088, 249 frames at 25 fps, 44.1 kHz stereo</sub> |       — |   0.0008 |   0.0011 |  0.0015 |  0.0004 |
| MiniMax H3 Image                                                                                                          |  0.0881 |   0.7332 |   3.0191 |  2.1201 |  1.2980 |
| Fibo 2.0 Dev                                                                                                              |  0.1500 |   0.3848 |   0.7410 |  0.3754 |       — |
| MOSS-Image SFT                                                                                                            |  0.2535 |   0.6259 |   1.3060 |  0.6251 |       — |
| Flux.3 Klein 4B                                                                                                           |  0.6079 |   1.4568 |   2.9381 |  1.5043 |       — |
| Ming-Image 0.1 Design                                                                                                     |  0.3811 |   0.9527 |   2.1273 |  0.9208 |       — |
| Qwen-Image 2.1                                                                                                            |  0.1383 |   0.4444 |   1.0137 |  0.4592 |       — |
| YuE2 3B                                                                                                                   |  5.8440 |  15.5329 |  21.1258 | 22.7245 |       — |
| Marigold V2 Depth                                                                                                         |  0.0363 |   0.3119 |   1.4433 |  0.6347 |       — |
| MiniMax Music 3                                                                                                           |  0.8107 |   4.0794 |   2.8680 |  2.6691 |       — |
| MiniMax H3 Video+Audio<br><sub>1280x704, 124 frames at 24 fps, 32 kHz stereo</sub>                                        |  0.0010 |   0.0154 |   0.0468 |  0.0167 |  0.0306 |
| Mage-Flow                                                                                                                 |  0.5444 |   1.3895 |   3.7536 |  1.6922 |       — |
| JoyAI Image Edit                                                                                                          |  0.0273 |   0.1077 |   0.3015 |  0.1084 |       — |
| Boogu Image Edit                                                                                                          |  0.2257 |   0.5908 |   1.3499 |  0.6431 |       — |
| Krea 2 Turbo                                                                                                              |  0.1724 |   0.4178 |   1.0603 |  0.4188 |  0.5363 |
| Wan 2.1 SCAIL-2<br><sub>832x480, 81 frames at 8 fps</sub>                                                                 |  0.0010 |   0.0129 |   0.0371 |  0.0185 |       — |
| Ideogram 4                                                                                                                |  0.0670 |   0.2330 |   0.5441 |  0.2941 |  0.3425 |
| Qwen-Image Layered<br><sub>640x640, 2 layers</sub>                                                                        |  0.0550 |   0.1225 |   0.4352 |  0.1951 |  0.1876 |
| Z-Image Turbo 6B                                                                                                          |  0.3800 |   0.9267 |   2.1045 |  0.9776 |       — |
| Flux.2 Dev 32B                                                                                                            |  0.0224 |   0.1481 |   0.3068 |  0.1848 |  0.2695 |
| SeedVR2 3B                                                                                                                |  0.2105 |   0.4911 |   0.9772 |  0.3916 |       — |

## Timing breakdown

Times are in seconds. Loading includes prompt encoding and excludes downloads. A dash means no measurement is available.

### Model loading (s)

| Model                                                         |  RX 7600 | RTX 3060 | RTX 3090 | 1x GB10 | 2x GB10 |
| ------------------------------------------------------------- | -------: | -------: | -------: | ------: | ------: |
| PAN 2                                                         |   103.92 |     9.17 |    34.98 |   66.85 |   56.59 |
| MAGI-2 Preview                                                |   377.10 |    43.91 |    44.43 |  186.87 |  445.38 |
| MAGI-2 Preview + Refiner                                      |        — |   252.94 |   235.92 |  184.60 |  442.83 |
| MiniMax H3 Image                                              |    47.73 |   758.37 |   840.30 |   78.19 |   84.41 |
| Fibo 2.0 Dev                                                  |    73.13 |   218.55 |   286.11 |   24.36 |       — |
| MOSS-Image SFT                                                |    26.14 |   238.74 |    11.81 |       — |       — |
| Flux.3 Klein 4B                                               |   361.48 |   482.49 |   824.92 |       — |       — |
| Ming-Image 0.1 Design<br><sub>RX 7600 CPU text encoding</sub> |   208.39 |   453.61 | 1,044.58 |       — |       — |
| Qwen-Image 2.1                                                |   109.12 |   186.04 |   192.84 |   30.58 |       — |
| YuE2 3B                                                       |   477.13 |    94.55 |    64.07 |   25.10 |       — |
| Marigold V2 Depth                                             |   367.82 |    16.27 |    17.95 |   44.79 |       — |
| MiniMax Music 3                                               |   260.95 |   274.41 |   243.71 |   70.27 |       — |
| MiniMax H3 Video+Audio                                        |    28.76 |     4.70 |     3.66 |  100.93 |   66.07 |
| Mage-Flow                                                     | 1,043.57 |   203.18 |   859.37 |   23.18 |       — |
| JoyAI Image Edit                                              |   486.34 |    11.99 |     8.41 |   44.73 |       — |
| Boogu Image Edit                                              |   110.01 |     6.30 |   259.56 |       — |       — |
| Krea 2 Turbo                                                  |    70.51 |   136.33 |   187.47 |       — |   30.71 |
| Wan 2.1 SCAIL-2                                               |    40.94 |   188.65 |   142.19 |       — |       — |
| Ideogram 4                                                    |   151.80 |   194.16 |   157.75 |   43.41 |   36.76 |
| Qwen-Image Layered                                            |    83.36 |   302.60 |   365.78 |       — |   49.56 |
| Z-Image Turbo 6B                                              |    28.58 |   242.90 | 1,013.30 |       — |       — |
| Flux.2 Dev 32B                                                |    39.28 |    13.77 |    10.95 |       — |       — |
| SeedVR2 3B                                                    |   150.17 |     9.89 |    28.25 |    9.14 |       — |

### Estimated sampling (s)

Each estimate multiplies the workflow step count by the synchronized second-step time. The refiner uses its own step time. [Timing data](convrot-benchmark-timings.csv)

| Model                    |   Steps |   RX 7600 | RTX 3060 | RTX 3090 |  1x GB10 |  2x GB10 |
| ------------------------ | ------: | --------: | -------: | -------: | -------: | -------: |
| PAN 2                    |      50 |  15,429.1 |  6,025.0 |  2,759.2 |  5,594.2 |  3,603.5 |
| MAGI-2 Preview           |     100 | 113,784.0 | 64,301.4 | 24,104.3 | 53,114.6 | 82,607.4 |
| MAGI-2 Preview + Refiner | 100 + 5 |         — | 73,050.9 | 48,876.5 | 60,821.1 | 75,338.9 |
| MiniMax H3 Image         |       6 |      68.1 |      8.2 |      2.0 |      2.8 |      4.6 |
| Fibo 2.0 Dev             |      50 |     333.4 |    129.9 |     67.5 |    133.2 |        — |
| MOSS-Image SFT           |      25 |      98.6 |     39.9 |     19.1 |     40.0 |        — |
| Flux.3 Klein 4B          |      16 |      26.3 |     11.0 |      5.4 |     10.6 |        — |
| Ming-Image 0.1 Design    |      12 |      31.5 |     12.6 |      5.6 |     13.0 |        — |
| Qwen-Image 2.1           |      25 |     180.8 |     56.3 |     24.7 |     54.4 |        — |
| YuE2 3B                  |      32 |       5.5 |      2.1 |      1.5 |      1.4 |        — |
| Marigold V2 Depth        |       1 |      27.5 |      3.2 |      0.7 |      1.6 |        — |
| MiniMax Music 3          |      30 |      37.0 |      7.4 |     10.5 |     11.2 |        — |
| MiniMax H3 Video+Audio   |      20 |  19,781.5 |  1,301.3 |    427.2 |  1,196.1 |    654.2 |
| Mage-Flow                |      30 |      55.1 |     21.6 |      8.0 |     17.7 |        — |
| JoyAI Image Edit         |      40 |   1,467.0 |    371.5 |    132.7 |    369.0 |        — |
| Boogu Image Edit         |      25 |     110.8 |     42.3 |     18.5 |     38.9 |        — |
| Krea 2 Turbo             |       8 |      46.4 |     19.1 |      7.5 |     19.1 |     14.9 |
| Wan 2.1 SCAIL-2          |      40 |  39,115.1 |  3,098.4 |  1,077.8 |  2,161.9 |        — |
| Ideogram 4               |      20 |     298.5 |     85.8 |     36.8 |     68.0 |     58.4 |
| Qwen-Image Layered       |      20 |     363.5 |    163.2 |     46.0 |    102.5 |    106.6 |
| Z-Image Turbo 6B         |       8 |      21.1 |      8.6 |      3.8 |      8.2 |        — |
| Flux.2 Dev 32B           |      20 |     893.0 |    135.0 |     65.2 |    108.2 |     74.2 |
| SeedVR2 3B               |       1 |       4.8 |      2.0 |      1.0 |      2.6 |        — |

### Decode (s)

| Model                                                    |   RX 7600 | RTX 3060 | RTX 3090 | 1x GB10 | 2x GB10 |
| -------------------------------------------------------- | --------: | -------: | -------: | ------: | ------: |
| PAN 2<br><sub>RX 7600 CPU decode with swap</sub>         | 14,996.96 |   208.04 |    90.99 |  150.05 |  171.05 |
| MAGI-2 Preview                                           |     48.73 |    22.47 |     7.25 |   16.25 |   68.05 |
| MAGI-2 Preview + Refiner                                 |         — |   288.93 |   105.44 |  128.08 |  422.19 |
| MiniMax H3 Image                                         |      3.58 |    28.51 |    16.11 |    0.74 |    1.15 |
| Fibo 2.0 Dev<br><sub>RX 7600 CPU decode</sub>            |     19.68 |     9.31 |     0.68 |    0.68 |       — |
| MOSS-Image SFT                                           |     30.65 |     3.44 |    20.34 |    1.02 |       — |
| Flux.3 Klein 4B                                          |     19.81 |     5.09 |    23.64 |    0.75 |       — |
| Ming-Image 0.1 Design<br><sub>RX 7600 CPU decode</sub>   |     14.83 |     3.48 |     4.31 |    1.23 |       — |
| Qwen-Image 2.1<br><sub>RX 7600 CPU decode</sub>          |     58.32 |    12.20 |    10.12 |    2.13 |       — |
| YuE2 3B                                                  |      1.39 |     0.56 |     0.42 |    1.16 |       — |
| Marigold V2 Depth                                        |      0.00 |     0.69 |     0.22 |    0.79 |       — |
| MiniMax Music 3                                          |      4.68 |     1.08 |     0.60 |    3.96 |       — |
| MiniMax H3 Video+Audio<br><sub>RX 7600 FP16 decode</sub> |    119.44 |    96.27 |    29.74 |   40.23 |   41.22 |
| Mage-Flow                                                |      0.50 |     3.87 |     3.95 |    0.52 |       — |
| JoyAI Image Edit<br><sub>RX 7600 CPU decode</sub>        |     14.62 |     0.46 |     0.21 |    1.34 |       — |
| Boogu Image Edit<br><sub>RX 7600 CPU decode</sub>        |     20.10 |     1.15 |     2.34 |    1.74 |       — |
| Krea 2 Turbo<br><sub>RX 7600 CPU decode</sub>            |     14.32 |    12.35 |     3.55 |    1.30 |    1.25 |
| Wan 2.1 SCAIL-2<br><sub>RX 7600 CPU decode</sub>         |  1,303.34 |    45.39 |    18.36 |   27.30 |       — |
| Ideogram 4<br><sub>RX 7600 CPU decode</sub>              |     20.68 |    11.23 |     4.87 |    0.98 |    0.77 |
| Qwen-Image Layered<br><sub>RX 7600 CPU decode</sub>      |     16.02 |     5.02 |     1.02 |    1.21 |    1.17 |
| Z-Image Turbo 6B                                         |     31.47 |     4.90 |     7.75 |    1.83 |       — |
| Flux.2 Dev 32B                                           |     20.75 |     1.26 |     0.82 |    0.83 |    0.73 |
| SeedVR2 3B                                               |    435.18 |    15.28 |    31.71 |    2.47 |       — |

### Estimated total (s)

Includes loading, prompt encoding, sampling and decode. The measured two-step sampler time includes first-use overhead. Each additional step uses the measured second-step time. One-step workflows subtract that second step. Downloads are excluded.

| Model                    |   Steps |   RX 7600 | RTX 3060 | RTX 3090 |  1x GB10 |  2x GB10 |
| ------------------------ | ------: | --------: | -------: | -------: | -------: | -------: |
| PAN 2                    |      50 |  30,529.2 |  6,252.0 |  3,478.7 |  5,827.4 |  3,835.3 |
| MAGI-2 Preview           |     100 | 114,244.6 | 64,359.9 | 24,158.2 | 53,453.1 | 83,139.5 |
| MAGI-2 Preview + Refiner | 100 + 5 |         — | 73,636.2 | 49,251.2 | 61,289.7 | 76,256.3 |
| MiniMax H3 Image         |       6 |     124.1 |  1,288.8 |  1,243.0 |     82.5 |     91.0 |
| Fibo 2.0 Dev             |      50 |     427.9 |    590.6 |    539.4 |    160.0 |        — |
| MOSS-Image SFT           |      25 |     156.4 |    403.3 |    620.4 |        — |        — |
| Flux.3 Klein 4B          |      16 |     408.5 |    619.3 |  1,555.5 |        — |        — |
| Ming-Image 0.1 Design    |      12 |     255.7 |    611.9 |  1,277.8 |        — |        — |
| Qwen-Image 2.1           |      25 |     351.9 |    439.4 |    373.1 |     88.6 |        — |
| YuE2 3B                  |      32 |     484.7 |    137.8 |    101.7 |     28.0 |        — |
| Marigold V2 Depth        |       1 |     392.8 |     25.7 |     22.1 |     48.1 |        — |
| MiniMax Music 3          |      30 |     303.3 |    351.2 |    309.6 |     86.0 |        — |
| MiniMax H3 Video+Audio   |      20 |  19,927.6 |  1,411.9 |    463.7 |  1,333.3 |    765.7 |
| Mage-Flow                |      30 |   1,099.6 |    332.2 |  1,167.5 |     42.6 |        — |
| JoyAI Image Edit         |      40 |   1,974.0 |    389.1 |    144.3 |    416.0 |        — |
| Boogu Image Edit         |      25 |     243.4 |     53.0 |    462.3 |        — |        — |
| Krea 2 Turbo             |       8 |     134.9 |    547.3 |    547.7 |        — |     51.3 |
| Wan 2.1 SCAIL-2          |      40 |  40,475.0 |  3,756.4 |  1,604.4 |        — |        — |
| Ideogram 4               |      20 |     480.1 |    747.4 |    616.2 |    113.9 |    100.4 |
| Qwen-Image Layered       |      20 |     472.1 |  1,390.4 |    964.4 |        — |    159.3 |
| Z-Image Turbo 6B         |       8 |      82.4 |    380.4 |  1,470.4 |        — |        — |
| Flux.2 Dev 32B           |      20 |     953.0 |    160.8 |     86.6 |        — |        — |
| SeedVR2 3B               |       1 |     592.0 |    105.2 |    344.2 |     16.5 |        — |
