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
