# Video to 3D Gaussian Splat

<img src="docs/demo.gif" alt="Orbiting a Gaussian splat scene in the viewer" width="700">

An end-to-end pipeline that turns a phone video into an interactive, photorealistic 3D scene.

## How it works

1. **Video → frames.** Frames are pulled from a walk-around video and resized.
2. **Frames → camera poses.** [COLMAP](https://colmap.github.io/) runs Structure-from-Motion: it matches features across frames to recover where every camera was, along with a sparse 3D point cloud.
3. **Poses → Gaussian splat.** A 3D Gaussian Splatting model is trained on the dataset (with [Brush](https://github.com/ArthurBrussee/brush)), growing the sparse points into hundreds of thousands of small, colored, semi-transparent Gaussians.
4. **Splat → web.** The trained scene is cleaned up and compressed into a custom `.csplat` format, then rendered in the browser.

## Renderer

- **WebGL2** Each Gaussian is projected to a 2D ellipse on the GPU and alpha-blended front to back.
- **Depth sorting off the main thread.** A Web Worker re-sorts the splats for each new view with a 16-bit counting sort, so the camera stays smooth while it moves.
- **Over a million splats in real time.**
- **Reads** `.ply` (3DGS, gsplat, nerfstudio, Brush), `.splat` and `.csplat`, detected from the file's contents. Plain point clouds such as COLMAP's `points.ply` also render, as small dots.

## `.csplat` compression

Trained scenes are about **15× smaller** (266 MB → 18 MB for a million-splat scene):

- Floaters are removed first: nearly invisible splats, splats far outside the scene, and oversized splats.
- Splats are reordered along a Morton (Z-order) curve and grouped into chunks of 256, so each chunk covers a small region of space.
- Positions are quantized to 16 bits and scales to 8 bits (in log space) within each chunk's bounds; colors and rotations are 8 bits.
- Fields are stored as separate arrays, then gzipped, which lets gzip find far more repetition.

## Controls

| Input | Action |
|---|---|
| Drag | Orbit |
| Right-drag / Shift-drag | Pan |
| Scroll / pinch | Zoom |
| W A S D, Q E | Fly |
| Z X, R F | Roll, tilt |
| U | Cycle the up axis |
| C | Copy the current view as URL options |

## URL options

| Option | Meaning |
|---|---|
| `url=` | Scene to load |
| `cam=`, `up=` | Starting camera and up direction |
| `embed=1` | Hide the viewer's UI |
| `spin=1` | Orbit slowly until the user interacts |
| `idle=N` | Seconds without input before the orbit resumes (default 5) |

## Usage

```
npm install
npm run dev                                           # viewer; drop a file onto the page
pipeline/prepare.sh video.mov out/                    # video → COLMAP dataset for training
npm run compress -- export_30000.ply scene.csplat     # trained .ply → .csplat
```

## Built with

JavaScript, WebGL2, GLSL, Web Workers, Vite, COLMAP, Brush
