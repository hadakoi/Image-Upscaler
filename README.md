# PCAP-Project

**Build**
```bash
nvcc project.cu -o run
```

**Convert an Image to PPM**
```bash
magick photo.jpg input.ppm
```
If `magick` is not available, try:
```bash
convert photo.jpg input.ppm
```

**Run**
```bash
./run
```
The program will prompt for:
- a `.ppm` input file path
- a scale value from `1` to `8`

Output is written to `output.ppm`.

## Recent Gaussian Benchmark

| Scale | GPU time (ms) | CPU time (ms) | Speedup (CPU/GPU) |
| ----- | -------------: | ------------: | ----------------: |
| 2 (warmup) | 3.470 | 1,369.399 | 394.68 |
| 2 | 2.713 | 1,341.731 | 494.51 |
| 4 | 10.595 | 5,676.931 | 535.83 |
| 8 | 42.182 | 23,772.319 | 563.56 |

These runs all used the Gaussian smoothing option after the initial warmup execution.

## Recent Mean Benchmark

| Scale | GPU time (ms) | CPU time (ms) | Speedup (CPU/GPU) |
| ----- | -------------: | ------------: | ----------------: |
| 2 (warmup) | 2.812 | 1,843.092 | 655.48 |
| 2 (steady) | 2.714 | 1,380.042 | 508.51 |
| 4 | 10.816 | 7,647.641 | 707.04 |
| 8 | 42.203 | 21,684.037 | 513.80 |
| 8 (repeat) | 42.220 | 21,708.360 | 514.17 |

The second scale-2 measurement follows the initial warmup, and the duplicate 8× runs show stable GPU timing for the Mean filter.
