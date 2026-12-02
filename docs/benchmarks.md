# INT8 ConvRot benchmarks

## Iterations per second

Measured on the second of two sampling steps per stage. Images are 1024x1024 unless specified. [Settings and timings](convrot-benchmark-timings.csv)

| Model                                                                                                                                                                                     | RX 7600 | RTX 3060 | RTX 3090 | 1x GB10 | 2x GB10 |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------: | -------: | -------: | ------: | ------: |
| PAN 2<br><sub>1248x704, 241 frames at 24 fps, CFG 5, Euler / simple</sub>                                                                                                                 |       — |   0.0083 |   0.0181 |  0.0089 |  0.0139 |
| MAGI-2 Preview<br><sub>Text to video, 896x512, 125 frames at 12.5 fps, 44.1 kHz stereo, video CFG 5, audio CFG 7, UniPC Flow</sub>                                                        |  0.0009 |   0.0016 |   0.0041 |  0.0019 |  0.0012 |
| MAGI-2 Preview + Refiner<br><sub>Image to video, 896x512, 125 frames at 12.5 fps (video CFG 5, audio CFG 7) to 1920x1088, 249 frames at 25 fps (CFG 2), 44.1 kHz stereo, UniPC Flow</sub> |       — |   0.0008 |   0.0011 |  0.0015 |  0.0004 |
| MiniMax H3 Image<br><sub>4096x4096, CFG 1, Euler / simple</sub>                                                                                                                           |       — |        — |   0.1281 |       — |       — |
| Fibo 2.0 Dev<br><sub>CFG 5, Euler / Fibo2</sub>                                                                                                                                           |  0.1500 |   0.3848 |   0.8162 |  0.3754 |       — |
| MOSS-Image SFT<br><sub>CFG 3, Euler / sgm_uniform</sub>                                                                                                                                   |  0.2535 |   0.6259 |   1.2812 |  0.6251 |       — |
| Flux.3 Klein 4B<br><sub>CFG 1, er_sde / simple</sub>                                                                                                                                      |  0.6079 |   1.4568 |   3.1971 |  1.5043 |       — |
| Ming-Image 0.1 Design<br><sub>CFG 1, Euler / simple</sub>                                                                                                                                 |  0.3811 |   0.9527 |   2.1083 |  0.9208 |       — |
| Qwen-Image 2.1<br><sub>CFG 4, Euler / simple</sub>                                                                                                                                        |  0.1383 |   0.4444 |   1.0029 |  0.4592 |       — |
| YuE2 3B<br><sub>30 s, 48 kHz stereo, CFG 1, Euler / simple</sub>                                                                                                                          |  5.8440 |  15.5329 |  21.1258 | 22.7245 |       — |
| Marigold V2 Depth<br><sub>Euler, sigma 0.5 to 0.25 to 0</sub>                                                                                                                             |  0.0363 |   0.3119 |   1.4460 |  0.6347 |       — |
| MiniMax Music 3<br><sub>30 s cap, 44.1 kHz stereo, AR CFG 1.5, sampler CFG 1, res_multistep / simple</sub>                                                                                |  0.8107 |   4.0794 |   2.8680 |  2.6691 |       — |
| MiniMax H3 Video+Audio<br><sub>1280x704, 124 frames at 24 fps, 32 kHz stereo, CFG 1, res_multistep / simple</sub>                                                                         |  0.0010 |   0.0154 |   0.0468 |  0.0167 |  0.0306 |
| Mage-Flow<br><sub>CFG 5, Euler / simple</sub>                                                                                                                                             |  0.5444 |   1.3895 |   3.7105 |  1.6922 |       — |
| JoyAI Image Edit<br><sub>CFG 4, Euler / simple</sub>                                                                                                                                      |  0.0273 |   0.1077 |   0.2922 |  0.1084 |       — |
| Boogu Image Edit<br><sub>CFG 1, res_multistep / normal</sub>                                                                                                                              |  0.2257 |   0.5908 |   1.4180 |  0.6431 |       — |
| Krea 2 Turbo<br><sub>CFG 1, res_multistep / normal</sub>                                                                                                                                  |  0.1724 |   0.4178 |   1.0793 |  0.4188 |  0.5363 |
| Wan 2.1 SCAIL-2<br><sub>832x480, 81 frames at 8 fps, CFG 6, Euler / normal</sub>                                                                                                          |  0.0010 |   0.0129 |   0.0371 |  0.0185 |       — |
| Ideogram 4<br><sub>CFG 7 with late CFG 3, res_multistep / Ideogram4 Turbo</sub>                                                                                                           |  0.0670 |   0.2330 |   0.5615 |  0.2941 |  0.3425 |
| Qwen-Image Layered<br><sub>640x640, 2 layers, CFG 2.5, Euler / simple</sub>                                                                                                               |  0.0550 |   0.1225 |   0.4312 |  0.1951 |  0.1876 |
| Z-Image Turbo 6B<br><sub>CFG 1, Euler / simple</sub>                                                                                                                                      |  0.3800 |   0.9267 |   2.2293 |  0.9776 |       — |
| Flux.2 Dev 32B<br><sub>CFG 1, guidance 4, Euler / Flux2</sub>                                                                                                                             |  0.0224 |   0.1481 |   0.3392 |  0.1848 |  0.2695 |
| SeedVR2 3B<br><sub>512x512 to 2048x2048, CFG 1, Euler / simple</sub>                                                                                                                      |  0.2105 |   0.4911 |   0.9772 |  0.3916 |       — |

## Timing breakdown

### Estimated sampling (s)

Workflow steps multiplied by the synchronized second-step time, calculated separately for each stage.

| Model                    |   Steps |   RX 7600 | RTX 3060 | RTX 3090 |  1x GB10 |  2x GB10 |
| ------------------------ | ------: | --------: | -------: | -------: | -------: | -------: |
| PAN 2                    |      50 |         — |  6,025.0 |  2,759.2 |  5,594.2 |  3,603.5 |
| MAGI-2 Preview           |     100 | 113,784.0 | 64,301.4 | 24,104.3 | 53,114.6 | 82,607.4 |
| MAGI-2 Preview + Refiner | 100 + 5 |         — | 73,050.9 | 48,876.5 | 60,821.1 | 75,338.9 |
| MiniMax H3 Image         |       6 |         — |        — |     46.8 |        — |        — |
| Fibo 2.0 Dev             |      50 |     333.4 |    129.9 |     61.3 |    133.2 |        — |
| MOSS-Image SFT           |      50 |     197.2 |     79.9 |     39.0 |     80.0 |        — |
| Flux.3 Klein 4B          |      16 |      26.3 |     11.0 |      5.0 |     10.6 |        — |
| Ming-Image 0.1 Design    |      12 |      31.5 |     12.6 |      5.7 |     13.0 |        — |
| Qwen-Image 2.1           |      25 |     180.8 |     56.3 |     24.9 |     54.4 |        — |
| YuE2 3B                  |      32 |       5.5 |      2.1 |      1.5 |      1.4 |        — |
| Marigold V2 Depth        |       1 |      27.5 |      3.2 |      0.7 |      1.6 |        — |
| MiniMax Music 3          |      30 |      37.0 |      7.4 |     10.5 |     11.2 |        — |
| MiniMax H3 Video+Audio   |      20 |  19,781.5 |  1,301.3 |    427.2 |  1,196.1 |    654.2 |
| Mage-Flow                |      30 |      55.1 |     21.6 |      8.1 |     17.7 |        — |
| JoyAI Image Edit         |      40 |   1,467.0 |    371.5 |    136.9 |    369.0 |        — |
| Boogu Image Edit         |      25 |     110.8 |     42.3 |     17.6 |     38.9 |        — |
| Krea 2 Turbo             |       8 |      46.4 |     19.1 |      7.4 |     19.1 |     14.9 |
| Wan 2.1 SCAIL-2          |      40 |  39,115.1 |  3,098.4 |  1,077.8 |  2,161.9 |        — |
| Ideogram 4               |      12 |     179.1 |     51.5 |     21.4 |     40.8 |     35.0 |
| Qwen-Image Layered       |      20 |     363.5 |    163.2 |     46.4 |    102.5 |    106.6 |
| Z-Image Turbo 6B         |       8 |      21.1 |      8.6 |      3.6 |      8.2 |        — |
| Flux.2 Dev 32B           |      20 |     893.0 |    135.0 |     59.0 |    108.2 |     74.2 |
| SeedVR2 3B               |       1 |       4.8 |      2.0 |      1.0 |      2.6 |        — |

### Model loading (s)

Includes prompt encoding. Loading, decode and total times require a completed run with local weights and local trace output. Runs that downloaded weights are excluded. A dash marks an unavailable timing.

| Model                  | RTX 3090 | 1x GB10 | 2x GB10 |
| ---------------------- | -------: | ------: | ------: |
| PAN 2                  |        — |    66.8 |    56.6 |
| MAGI-2 Preview         |        — |   186.9 |       — |
| MiniMax H3 Image       |      8.9 |       — |       — |
| Fibo 2.0 Dev           |      3.3 |    24.4 |       — |
| MOSS-Image SFT         |      5.0 |       — |       — |
| Flux.3 Klein 4B        |      3.3 |       — |       — |
| Ming-Image 0.1 Design  |      4.6 |       — |       — |
| Qwen-Image 2.1         |      2.7 |    30.6 |       — |
| YuE2 3B                |        — |    25.1 |       — |
| Marigold V2 Depth      |     15.4 |    44.8 |       — |
| MiniMax Music 3        |        — |    70.3 |       — |
| MiniMax H3 Video+Audio |        — |   100.9 |    66.1 |
| Mage-Flow              |      2.9 |    23.2 |       — |
| JoyAI Image Edit       |      5.6 |    44.7 |       — |
| Boogu Image Edit       |      3.6 |       — |       — |
| Krea 2 Turbo           |      2.5 |       — |       — |
| Ideogram 4             |      3.5 |    43.4 |    36.8 |
| Qwen-Image Layered     |      3.5 |       — |       — |
| Z-Image Turbo 6B       |      5.4 |       — |       — |
| Flux.2 Dev 32B         |      6.3 |       — |       — |
| SeedVR2 3B             |        — |     9.1 |       — |

### Decode (s)

| Model                  | RTX 3090 | 1x GB10 | 2x GB10 |
| ---------------------- | -------: | ------: | ------: |
| PAN 2                  |        — |   150.1 |   171.1 |
| MAGI-2 Preview         |        — |    16.2 |       — |
| MiniMax H3 Image       |      2.7 |       — |       — |
| Fibo 2.0 Dev           |      0.4 |     0.7 |       — |
| MOSS-Image SFT         |      0.4 |       — |       — |
| Flux.3 Klein 4B        |      0.5 |       — |       — |
| Ming-Image 0.1 Design  |      0.3 |       — |       — |
| Qwen-Image 2.1         |      0.5 |     2.1 |       — |
| YuE2 3B                |        — |     1.2 |       — |
| Marigold V2 Depth      |      0.2 |     0.8 |       — |
| MiniMax Music 3        |        — |     4.0 |       — |
| MiniMax H3 Video+Audio |        — |    40.2 |    41.2 |
| Mage-Flow              |      0.2 |     0.5 |       — |
| JoyAI Image Edit       |      0.2 |     1.3 |       — |
| Boogu Image Edit       |      0.4 |       — |       — |
| Krea 2 Turbo           |      0.2 |       — |       — |
| Ideogram 4             |      0.4 |     1.0 |     0.8 |
| Qwen-Image Layered     |      0.2 |       — |       — |
| Z-Image Turbo 6B       |      0.3 |       — |       — |
| Flux.2 Dev 32B         |      0.4 |       — |       — |
| SeedVR2 3B             |        — |     2.5 |       — |

### Estimated total (s)

Measured two-step workflow time, adjusted by one measured second-step duration for each step added or removed. Includes first-use overhead, encoding and decode.

| Model                  | Steps | RTX 3090 |  1x GB10 | 2x GB10 |
| ---------------------- | ----: | -------: | -------: | ------: |
| PAN 2                  |    50 |        — |  5,837.6 | 3,845.4 |
| MAGI-2 Preview         |   100 |        — | 53,455.5 |       — |
| MiniMax H3 Image       |     6 |     63.5 |        — |       — |
| Fibo 2.0 Dev           |    50 |     67.2 |    160.4 |       — |
| MOSS-Image SFT         |    50 |     46.0 |        — |       — |
| Flux.3 Klein 4B        |    16 |     10.5 |        — |       — |
| Ming-Image 0.1 Design  |    12 |     12.5 |        — |       — |
| Qwen-Image 2.1         |    25 |     29.3 |     88.9 |       — |
| YuE2 3B                |    32 |        — |     28.2 |       — |
| Marigold V2 Depth      |     1 |     19.7 |     48.3 |       — |
| MiniMax Music 3        |    30 |        — |     86.2 |       — |
| MiniMax H3 Video+Audio |    20 |        — |  1,343.0 |   775.7 |
| Mage-Flow              |    30 |     12.2 |     42.9 |       — |
| JoyAI Image Edit       |    40 |    145.9 |    416.3 |       — |
| Boogu Image Edit       |    25 |     24.5 |        — |       — |
| Krea 2 Turbo           |     8 |     12.2 |        — |       — |
| Ideogram 4             |    12 |     29.5 |     87.0 |    77.3 |
| Qwen-Image Layered     |    20 |     54.6 |        — |       — |
| Z-Image Turbo 6B       |     8 |     11.2 |        — |       — |
| Flux.2 Dev 32B         |    20 |     72.4 |        — |       — |
| SeedVR2 3B             |     1 |        — |     17.2 |       — |
