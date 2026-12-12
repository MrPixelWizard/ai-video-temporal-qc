# AI video temporal QC: find and rebuild held frames

Some AI video models hand back a clean 24 fps file that still stutters. Every few frames, one frame is a near-copy of the next: motion stalls for a frame, then jumps double to catch up. This repo **measures** that, **rebuilds only the broken frames** with RIFE 4.25 in ComfyUI, and **verifies** the result. Every other frame stays exactly as the model rendered it.

It also knows the difference between a defect and a style choice. Animation on 2s, 3s or 4s, mixed 1s/2s and long pose holds are detected and left alone.

![Model output vs repaired, frames 436 to 442](docs/images/before_after_flash.jpg)

*From QUOTA, a 45 s AI short rendered on HappyWan. Top: the model's output, with held frames at 437 and 441. Bottom: those two frames rebuilt from their neighbours.*

## Results on a real render

QUOTA (HappyWan, 1080p, 24 fps, 1081 frames, 11 cuts) held one frame in every four, in every shot: about 18 real moments per second.

| Position in the 4-frame cycle | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Step size, model output (1.0 = even motion) | 2.06 | 0.14 | 1.18 | 1.17 |
| Step size, repaired | 1.11 | 1.11 | 0.99 | 0.98 |

262 frames rebuilt, 819 untouched, audio in sync, no frame blended across a cut. About 3 minutes on an RTX 4090.

## How it works

```mermaid
flowchart LR
  A[Render] --> B["gen_qc.py analyze<br/>cuts, cadence, intent"]
  B -->|PASS| Z[Ship]
  B -->|ASK| Q[Decide intent<br/>rerun with --expect]
  B -->|RETIME| T[Fix breaks in the edit<br/>never interpolate animation]
  B -->|REPAIR| C["ComfyUI: even-frame plate<br/>RIFE 4.25 x2<br/>splice held indices only"]
  C --> D["gen_qc.py verify"]
  D --> E[Frame-by-frame check<br/>cuts, flashes, fast action]
```

The trick is the **even-frame plate**. When every held frame sits at an odd index, frames 0, 2, 4, 6... are all real and evenly spaced. Interpolating that plate 2x gives a new frame at every odd index, each the true midpoint of its two real neighbours. Only the ones that land on a held frame are kept.

## Quick start

**1. Analyze** (Python 3.9+, numpy, ffmpeg on PATH)

```
pip install -r requirements.txt
python gen_qc.py analyze your_render.mp4 --expect auto
```

`--expect` says what timing the project intends: `photoreal` (every frame should be new), `2`, `3` or `4` (animation on 2s/3s/4s), `mixed`, or `auto`. It writes `your_render_qc.json` and ends with a verdict:

| Verdict | Meaning | Next |
|---|---|---|
| PASS | Held frames on 1% of frames or fewer | Ship |
| REPAIR | A render defect: held frames to rebuild | Step 2 |
| RETIME | Intended animation timing with stray breaks | Fix those frames in your edit or re-render; never interpolate animation |
| ASK | Shots covering 5%+ of the footage could be a style choice or a defect | Decide, then rerun with `--expect` |

How each shot is read: a single repeating pattern such as one hold every 4 frames matches no animation convention, so it is a defect. One consistent on-2s cadence across every moving shot reads as intended. Anything in between is flagged for you to decide.

**2. Repair** (ComfyUI)

- Put `rife_v4.25.safetensors` in `ComfyUI/models/frame_interpolation/`. Get it from [Comfy-Org/frame_interpolation](https://huggingface.co/Comfy-Org/frame_interpolation) on Hugging Face.
- Install [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) and [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) (ComfyUI Manager can install both). The interpolation nodes are built into ComfyUI.
- Drag `workflows/held_frame_repair_rife.json` onto the ComfyUI canvas and follow the note in it:
  - set the same video path on both loaders;
  - paste the `repair_odd` list from the JSON into **Frames to rebuild**;
  - set the frame rate on both outputs;
  - queue.
- Out come an H.264 review copy and a ProRes master, with the original audio.
- `workflows/held_frame_repair_rife_api.json` is the same graph in API format, for scripts.

**3. Verify**

```
python gen_qc.py verify your_render.mp4 repaired.mp4 your_render_qc.json
```

It must report the same frame count and audio length, even motion, and zero rebuilt frames that blend two shots. Then step through every cut, flash and fast action by eye.

## Hardware

| | Analysis (`gen_qc.py`) | Repair (ComfyUI + RIFE) |
|---|---|---|
| GPU | None (CPU only) | Small: RIFE 4.25 is a 22 MB model. Any CUDA GPU that runs ComfyUI should do (tested on an RTX 4090) |
| Memory | Under 1 GB per minute of video (it works on a small greyscale proxy) | **System RAM is the real limit**: the graph holds every frame in memory as float32, about 25 GB per 1,000 frames at 1080p for each copy, and it holds several copies at once (full clip, plate, interpolated plate, output). See below |
| Speed | About 15 s for 45 s of 1080p | About 30 s for 10 s of 1080p on a 4090 |

**Long or high-resolution clips:** run them in chunks. Set `frame_load_cap` and `skip_first_frames` to the same values on both loaders (for example 240 frames at a time), use the matching slice of the index list, and join the pieces in your edit. Start each chunk on an even frame.

**Mac:**
- `gen_qc.py` runs anywhere Python and ffmpeg do, including macOS.
- ComfyUI runs on Apple Silicon (MPS), and these nodes are plain PyTorch, so the repair should work there. *Untested on Mac so far*: expect it to be slower than on a CUDA GPU, and mind unified memory (chunk your clips).
- Windows and Linux with NVIDIA are tested.

## Rules learned the hard way

- **Never interpolate across a hard cut.** A rebuilt frame between two shots becomes a double exposure. `gen_qc.py` skips any held frame whose neighbours straddle a cut. A one-frame hold on a shot's first frame is invisible.
- **Do rebuild held frames inside flashes.** A flash generated inside a shot is a brightness ramp, not a cut, and interpolates cleanly. Skipping it leaves the reveal visibly pausing.
- **Duplicate-frame filters miss these.** The held frames are not bit-exact copies, and a whole-clip retime would smear the good frames to fix the bad ones.
- **Fast action shows the limits.** Flying debris or an object wiping out of frame can ghost slightly on the rebuilt frames. It plays as motion blur at speed and shows on a freeze-frame.

## Tests

```
python tests/run_tests.py
```

Builds eight cadence cases from ffmpeg's test pattern (no footage needed) and checks each verdict: clean on 1s, a 3:1 render defect, intended on 2s, on 2s with a stray break, a long pose hold, unclear mixed timing, and two `--expect` overrides.

## Credits and licence

By Kevin Friel ([kevinfriel.com](https://www.kevinfriel.com)), filmmaker and VFX artist. MIT licence.
Interpolation by [RIFE](https://github.com/hzwer/Practical-RIFE) (MIT), packaged for ComfyUI by Comfy-Org.
