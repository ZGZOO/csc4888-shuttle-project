# Badminton Court Detection
[![License](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)

Fully automatic algorithm for badminton court line detection. Implementation based on Farin
D. et al. "Robust Camera Calibration for Sports Videos using Court Models", *Storage and
Retrieval Methods and Applications for Multimedia 2004*, 2003. 

![AlgorithmResult](badminton-court-detection.png)

# Installation instructions

Requires a system OpenCV install (Homebrew `opencv` is fine). The build links that library instead of compiling OpenCV from source.

```
mkdir build && cd build
cmake ..
make
```
Note: A video codec is required for the executable to read videos. Homebrew OpenCV built with FFmpeg is enough. The binary is `build/bin/detect`.

# Usage

The detection algorithm is started for the middle frame of the input video file (in avi
format).

```
Usage: ./build/bin/detect video_path [output_path]
       video_path:  path to an input avi file.
       output_path: path to an output file where the xy court point coordinates will be written.
                    This argument is optional. If not present, then a window with the result will be opened.
```

## Output file

The output file contains one point per line. The XY coordinates are separated by a
semicolon ";".  The points are in the following order:

```
1.  Intersection of the upper base line with the left side line
2.  Intersection of the lower base line with the left side line
3.  Intersection of the lower base line with the right side line
4.  Intersection of the upper base line with the right side line
5.  Top of the left net pole
6.  Top of the right net pole
```

In the court model, the upper base line is the far baseline (y = 0) and the lower base line is the near baseline (y = 13.41 m). `read_court()` in `python/ai-badminton` reads these six points in this order.

## Known issues

- (073021) When compiling on arch linux (x86_64 gcc 11.1), libtiff defaults to static
library build. Passing in
```
[options]
Shared=True
```
to conanfile does not work). However, the error seems to just be missing these two files:
`/usr/lib/libjpeg.a` and `/usr/lib/libturbojpeg.a`. A hack around this issue is to symlink the so
version of the two libraries to the static ones, and that somehow tricked the compiler and conan. It
builds everything fine afterwards, and it seems that the runtime does not use those either so runs
fine.

## Acknowledgements

Original implementation based on the code of [Grzegorz Chlebus](https://github.com/gchlebus/tennis-court-detection.git).