#!/usr/bin/env python3
"""Self-contained tests: build cadence cases from ffmpeg's moving test pattern, check each verdict.

    python tests/run_tests.py

Needs ffmpeg and numpy. Writes clips to a temp folder; no footage required.
"""
import os, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import gen_qc  # noqa: E402

W, H, FPS = 384, 216, 24

def source(n):
    """n frames of smooth motion: ffmpeg's testsrc2 pattern panning across a wider canvas."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size=1152x{H}:rate={FPS}",
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    wide = np.frombuffer(raw, np.uint8).reshape(H, 1152)
    return [np.ascontiguousarray(wide[:, (5 * i) % (1152 - W):(5 * i) % (1152 - W) + W]) for i in range(n)]

def write(path, frames):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", path],
                         stdin=subprocess.PIPE)
    p.stdin.write(np.stack(frames).tobytes()); p.stdin.close(); p.wait()

def hold(drawings, lengths):
    out = []
    for d, l in zip(drawings, lengths):
        out += [d] * l
    return out

def cases():
    src = source(240)
    real = src[::2]                                         # evenly spaced moments for animation cases
    n = len(real)
    uneven = [src[i + 1] if i % 4 == 1 else src[i] for i in range(240)]   # every 4th frame repeats the next
    return {
        "on1s (photoreal, clean)": (src, "auto", "PASS"),
        "uneven 3:1 hold (render defect)": (uneven, "auto", "REPAIR"),
        "on 2s (intended)": (hold(real, [2] * n), "auto", "PASS"),
        "on 2s with a stray 3-frame hold": (hold(real, [3 if k == 30 else 2 for k in range(n)]), "auto", "RETIME"),
        "on 2s with a long pose hold": (hold(real, [8 if k == 30 else 2 for k in range(n)]), "auto", "PASS"),
        "blocks of 1s and 2s (unclear)": (hold(real, [1 if (k // 10) % 2 == 0 else 2 for k in range(n)]), "auto", "ASK"),
        "blocks of 1s and 2s, --expect mixed": (hold(real, [1 if (k // 10) % 2 == 0 else 2 for k in range(n)]), "mixed", "PASS"),
        "on 2s, --expect photoreal": (hold(real, [2] * n), "1", "REPAIR"),
    }

def main():
    tmp = tempfile.mkdtemp(prefix="gen_qc_tests_")
    failed = 0
    for i, (name, (frames, expect, want)) in enumerate(cases().items()):
        path = os.path.join(tmp, f"case{i}.mp4")
        write(path, frames)
        with open(os.devnull, "w") as dn:
            old, sys.stdout = sys.stdout, dn
            try:
                got = gen_qc.analyze(path, expect)["verdict"]
            finally:
                sys.stdout = old
        ok = got == want
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:<40} expect={expect:<5} verdict {got} (want {want})")
    print("all passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)

if __name__ == "__main__":
    main()
