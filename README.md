<div align="center">
  <h1>CUDA Median Filter</h1>
  <p><strong>🖼️ Explore how a CUDA kernel chooses the median of a 3 × 3 grayscale neighbourhood.</strong></p>
  <p>
    <a href="#algorithm">🧮 Algorithm</a> ·
    <a href="#build-requirements">🧰 Build requirements</a> ·
    <a href="#current-demo-behaviour">⚠️ Demo behaviour</a> ·
    <a href="https://github.com/Sunagatov/MedianFilter/issues">🐛 Issues</a>
  </p>
  <p>
    <a href="kernel.cu"><img alt="CUDA" src="https://img.shields.io/badge/CUDA-357A38?style=flat-square"></a>
    <a href="kernel.cu"><img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-245CA6?style=flat-square"></a>
  </p>
  <p>
    <a href="https://buymeacoffee.com/lucky_1uck">
      <img src="https://img.shields.io/badge/Support_the_project-FFDD00?style=for-the-badge&amp;logo=buymeacoffee&amp;logoColor=black" alt="Support the project" width="260" height="40">
    </a>
  </p>
</div>

> 🕰️ **2019 project.** The instructions use the original toolchain. Use an isolated local environment.

## 🔬 A single noisy pixel

Consider a bright centre pixel surrounded by darker neighbours.

```text
10   11   12
11  255   10
12   10   11
```

Sorting the nine intensities gives `10, 10, 10, 11, 11, 11, 12, 12, 255`. The fifth value is **11**, so the filter replaces 255 with 11.

> ⚠️ The [demo entry point](kernel.cu) currently writes a copy of the input. The example above illustrates the filter calculation. See [how to enable it](#current-demo-behaviour) before comparing the two files.

## Algorithm

For each pixel, the CUDA kernel collects a 3 × 3 neighbourhood, sorts its nine
values and writes the middle value to the output image. The host code copies
image data to the GPU and reports elapsed GPU time with CUDA events.

## Source and samples

| File | Purpose |
| --- | --- |
| [kernel.cu](kernel.cu) | CUDA kernel, host-side filter and demonstration entry point |
| [image.bmp](image.bmp) | Sample input image |
| [result.bmp](result.bmp) | Checked-in sample output |

## Build requirements

- An NVIDIA GPU and a compatible CUDA driver/toolkit.
- A C++ compiler supported by that CUDA toolkit.
- OpenCV headers and libraries configured in the compiler's include/link paths.

The source uses legacy CUDA texture references (`texture<>` and
`cudaBindTexture2D`). It needs a compatible older toolkit or a texture-object
migration for toolkits that removed those APIs. No CMake or IDE build project
is included; compile `kernel.cu` with `nvcc` and your OpenCV include/link options.

## Current demo behaviour

`main()` reads `image.bmp` as grayscale and writes it to `result.bmp`.
The allocation of the filtered output and call to `medianFilter` are commented
out. Enable those lines and write the filtered matrix to exercise the GPU
filter; running the unchanged demo only copies the input image.
