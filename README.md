# Sweat-pore fingerprint

A whole palmar print from a seed, plus the earlier fingerprint generator and pore tool this work grew out of.

The palm generator draws five fingers, the palm, pores, and a 16-bit height map for a 3D hand. It needs OpenCV and Visual Studio. It does not need CUDA.

<p align="center">
  <img src="docs/images/palm.jpg" width="32%" alt="Right hand, whole palm">
  <img src="docs/images/palm-close.jpg" width="32%" alt="Palm and the base of the fingers">
  <img src="docs/images/finger.jpg" width="32%" alt="Fingertips and finger segments">
</p>

<p align="center">
  Right hand. The height map drives a bump of 0.1 mm. Left to right: the whole palm, the palm and finger roots, the fingertips and segments.
</p>

## Quick start

From the repository root, on Windows, with Visual Studio 2017 or newer (x64 C++ tools):

```powershell
powershell -ExecutionPolicy Bypass -File palmprint_generator\fetch_opencv.ps1
cmd /c palmprint_generator\build.bat
cd palmprint_generator\deployment
.\palmprint.exe -o output\palm_left.jpg -seed 1
.\palmprint.exe -o output\height.png -dpi 1000 -seed 1 -height output\height.png
```

`fetch_opencv.ps1` downloads the official OpenCV 4.5.4 Windows pack and keeps the headers, import library, and `opencv_world454.dll`. `build.bat` writes `palmprint.exe` and puts that DLL beside it. Run the executable from `palmprint_generator/deployment/`.

`-dpi` defaults to 250. Use 1000 for the height map. Below about 265 dpi, ridges are drawn at 5 px and come out wider than life. Pore density needs about 600 dpi or more.

The height image is 16-bit grey. 32768 is flat, including everything outside the hand. In Blender, set the image to Non-Color and connect it to a Bump node. Distance `0.0002` m matches the default crest-to-furrow height of 0.1 mm.

## What's in the repo

| Directory | Role |
| --- | --- |
| [`palmprint_generator/`](palmprint_generator) | Whole-hand print and height map. This is the program to build. |
| [`gpu_fingerprint_generator/`](gpu_fingerprint_generator) | SFinGe-style master fingerprint (one distal pad). CPU and CUDA. |
| [`add_pore_scratch/`](add_pore_scratch) | Adds pores and scratches to fingerprint images that already exist. |

Day-to-day notes — current art values, which seeds are on the hand model, what has not been rebaked — are in [`palmprint_generator/HANDOFF.md`](palmprint_generator/HANDOFF.md).

## Palm print

One seed is one left hand. `-right` mirrors it. Pattern and size come from a population preset: `han` (default), `european`, `japanese`, or `generic`.

Distal pads use a fingerprint pattern (arch, loop, or whorl). The middle and proximal segments are parallel ridges, the same width as the palm, with an irregular crosshatch of horizontal and vertical lines on the height map. Ridges get coarser only in a band on each joint fold.

```powershell
.\palmprint.exe -o output\palm_right.jpg -seed 1 -right
.\palmprint.exe -o output\palm.jpg -seed 1 -population japanese -layers output\layers
```

`-layers` writes `regions.png`, `orientation.png`, `period.png`, `ridges.png`, `creases.png`, and `palmprint.jpg`.

| Flag | What it changes |
| --- | --- |
| `-population <name>` | `han`, `european`, `japanese`, `generic` |
| `-ridge-scale <f>` | Ridge period. Default 0.8, range 0.4–1.5 |
| `-crease-scale <f>` | Crease width. Default 0.5, range 0.2–1.5 |
| `-no-pores` | Leave pores out of the image and the height map |
| `-no-creases` | Leave creases out, for a model that has its own |
| `-finger-fit <json>` | Phalanx proportions and length, matched to a 3D hand |
| `-guides <json>` | Crease lines the ridges follow when they already run within 45° |
| `-dump-geometry <json>` | Joints, tips, and outline, in output pixels |
| `-relief <mm>` | Printed crest-to-furrow height only. Default 0.1. Does not change the file |

Stdout prints hand shape, principal lines, finger patterns, and pore count. Pick a seed from those lines.

### Onto a hand model

[`palmprint_generator/model_fit/`](palmprint_generator/model_fit) warps a height map onto the palmar UV island of a UDIM body (tile 1003 is the right hand, 1023 the left) and cuts in that model's flexion creases. Both tiles take a right-hand image, because 1023's UVs are mirrored with the mesh. The body file is not in git.

```powershell
blender -b --factory-startup --python palmprint_generator\model_fit\blender_dump.py
python palmprint_generator\model_fit\prepare_tile.py 1003
python palmprint_generator\model_fit\fit_seed.py 1003 5
python palmprint_generator\model_fit\guides.py 1003 <geo.json> <guides.json>
python palmprint_generator\model_fit\bake_tile.py 1003 <height.png> <geo.json> 16384 <out.png>
```

Generate `<height.png>` with `-right -no-creases -finger-fit <fit.json> -guides <guides.json> -dump-geometry <geo.json> -dpi 1000`. `prepare_tile.py` needs the export from `blender_dump.py`.

### Tests

```powershell
python palmprint_generator\tests\run_tests.py
```

Requires numpy and Pillow. The script rebuilds the executable, then checks the command line, determinism, mirroring, populations, pores, the height map, and `-finger-fit` / `-guides`. It takes several minutes. Exit code 0 means every check passed.

## Fingerprint generator

[`gpu_fingerprint_generator/`](gpu_fingerprint_generator) builds a master fingerprint from feature values edited in `main.cpp`. The GPU build needs CUDA. The distal-pad orientation formula in the palm generator comes from this code.

It is based on [sfinge](https://github.com/zikohcth/sfinge) by [zikohcth](https://github.com/zikohcth) and [giapngvan](https://github.com/giapngvan).

## Pores and scratches

[`add_pore_scratch/`](add_pore_scratch) adds pores and scratches to existing fingerprint images. Input and output are folders. The executable is portable.

```text
add_pore_scratch -i <folder> -o <folder>
add_pore_scratch -i <folder> -o <folder> -num <number> -dpi <number>
```

The palm generator does not call this program. It places its own pores.

## Background

The fingerprint generator and the pore/scratch tool were started in 2022, while pursuing a bachelor's degree in Jin Qi's AIML Lab at UESTC. The whole-hand palm generator was added later.
