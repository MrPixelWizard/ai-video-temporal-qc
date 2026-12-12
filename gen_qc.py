#!/usr/bin/env python3
"""Generation QC pass: temporal cadence check for AI video renders.

  python gen_qc.py analyze  <render.mp4> [--expect auto|1|2|3|4|mixed] -> report + repair lists
  python gen_qc.py verify   <original.mp4> <repaired.mp4> [<original>_qc.json] -> before/after report

Finds hard cuts, the cadence period (2..8) and, per shot, the held-frame phase; lists every held
frame and which are safe to rebuild by interpolation. Shots with no cadence fall back to
per-frame hold detection in moving footage.
Writes <name>_qc.json next to the render, with:
  hold_frames     every frame i where frame i ~= frame i+1 inside a moving shot
  repair_odd      holds at odd indices  -> rebuilt from the EVEN plate (frames i-1, i+1)
  repair_even     holds at even indices -> rebuilt from the ODD plate
  skipped         holds left alone because frames i-1 and i+1 straddle a hard cut
Needs ffmpeg/ffprobe on PATH, numpy.  Runs on a 384x216 greyscale proxy (fast).
Brightness ramps (flashes, materialisations) are NOT skipped: only hard cuts are.

Cadence intent. Each shot is classed on1s / on2s / on3s / on4s / uneven N:M / mixed 1s-2s /
irregular / static. Intended animation cadences (on 2s, 3s, 4s, mixed) are RESPECTED: their holds
are kept, and only breaks in the cadence are reported, to be fixed by retiming to the grid,
never by interpolating in-betweens. Uneven cadences (one hold every 3+ frames, pulldown-style)
match no animation convention and are treated as render defects. When the shots' intent can't
be inferred and ambiguous shots cover >= 5% of the moving frames, the verdict is ASK.
Verdicts: PASS | REPAIR (interpolate holds) | RETIME (fix breaks in an intended cadence) | ASK.
"""
import json, os, subprocess, sys
import numpy as np

W, H = 384, 216

def frames(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H},format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.int16)

def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration",
                          "-of", "json", path], capture_output=True, check=True).stdout
    return json.loads(out)["streams"]

def diffs(F):
    return np.abs(np.diff(F, axis=0)).mean((1, 2))

def local_med(d, i, r=6):
    return float(np.median(d[max(0, i - r):i + r + 1]))

def hard_cuts(d):
    g = float(np.median(d))
    return [i for i in range(len(d)) if d[i] > 4 * local_med(d, i) and d[i] > max(3 * g, 20)]

def shots(n, cuts):
    b = [0] + [c + 1 for c in cuts] + [n]
    return list(zip(b[:-1], b[1:]))

def phase_table(d, s, e, P=4):
    i = np.arange(s + 1, e - 2)
    if len(i) < 3 * P:
        return None
    m = np.median(d[i]) or 1e-6
    return [round(float(d[i[i % P == k]].mean() / m), 2) for k in range(P)]

def best_period(d, cuts):
    """Period 2..8 whose phase spread (max-min of phase means) is largest across shots."""
    scores = {}
    for P in range(2, 9):
        vals = []
        for s, e in shots(len(d) + 1, cuts):
            t = phase_table(d, s, e, P)
            if t:
                vals.append(max(t) - min(t))
        scores[P] = float(np.mean(vals)) if vals else 0
    return max(scores, key=scores.get), scores

EXPECT_HELP = """--expect  what cadence the project intends (infer it from the project's style notes first):
  auto   unknown: infer per shot, ask when unsure (default)
  1      photoreal / full animation on 1s: every hold is a defect
  2,3,4  animation on 2s / 3s / 4s: that cadence is respected, breaks in it are flagged
  mixed  animation mixing 1s and 2s (and longer pose holds): respected, only stalls in on-1s action flagged"""

def classify_shot(d, s, e, expect):
    """Return the shot's cadence class, whether it looks intended, and its held frames."""
    ds = d[s:e - 1]
    out = {"range": [s, e - 1]}
    if len(ds) < 10:
        return {**out, "class": "short", "intent": "skip", "holds": []}
    m = float(np.percentile(ds, 75))
    if m < 0.8:                                        # no real motion: near-identical frames are real
        return {**out, "class": "static", "intent": "skip", "holds": []}
    hold = ds < 0.2 * m
    held = [s + k for k in range(len(ds)) if hold[k] and s + k >= 1]      # frame i ~= frame i+1
    L, run = [], 1                                                       # frames each drawing is on screen
    for h in hold:
        if h:
            run += 1
        else:
            L.append(run); run = 1
    L.append(run)
    inner = L[1:-1] or L
    share = float(hold.mean())
    out["hold_share"] = round(share, 3)
    Ls = np.array(inner)
    vals, cnts = np.unique(Ls, return_counts=True)
    dom, domshare = int(vals[cnts.argmax()]), float(cnts.max() / cnts.sum())
    def repeats(q):   # drawing lengths repeat every q drawings (a fixed render pattern)
        if len(Ls) <= 3 * q:
            return 0.0
        return float(np.mean(Ls[:-q] == Ls[q:]))
    def mixedwin(q):  # share of q-drawing windows holding more than one length (blocks of 1s/2s fail this)
        if len(Ls) <= q:
            return 0.0
        return float(np.mean([len(set(Ls[j:j + q].tolist())) > 1 for j in range(len(Ls) - q + 1)]))
    periodic = [q for q in range(2, 7) if repeats(q) >= 0.8 and mixedwin(q) >= 0.6]
    best = None
    if share < 0.03 or (dom == 1 and domshare >= 0.95):
        cls = "on1s"
    elif dom >= 2 and domshare >= 0.75:
        cls = f"on{dom}s"
    elif periodic and len(set(Ls.tolist())) > 1:
        q = periodic[0]
        tuples = [tuple(Ls[j:j + q].tolist()) for j in range(0, len(Ls) - q + 1, q)]
        pat = list(max(set(tuples), key=tuples.count))
        cls = f"uneven {sum(pat)}f/{q}d repeating {'-'.join(map(str, pat))}"
        sp = {}
        for P in range(2, 9):
            t = phase_table(d, s, e, P)
            if t:
                sp[P] = (max(t) - min(t), t)
        if sp:
            top = max(v[0] for v in sp.values())
            best = min(P for P in sp if sp[P][0] >= 0.9 * top)
            tP = sp[best][1]
            out["period"], out["low_phases"], out["phases"] = best, [k for k in range(best) if tP[k] < 0.4], tP
    elif set(Ls.tolist()) <= {1, 2}:
        cls = "mixed 1s/2s"
    else:
        cls = "irregular holds"
    out["class"] = cls
    out["drawing_lengths"] = {str(k): int(v) for k, v in zip(*np.unique(inner, return_counts=True))}
    # intent
    if cls == "on1s":
        intent, conf = "defect" if held else "clean", 0.95
    elif cls.startswith("uneven"):
        intent, conf = "defect", 0.95        # no animation convention holds 1 frame in 3+: a render defect
    elif cls.startswith("on"):
        N = int(cls[2:cls.index("s")])
        if expect == "1":
            intent, conf = "defect", 0.9
        elif expect in ("2", "3", "4"):
            intent, conf = ("intentional", 0.9) if int(expect) == N else ("ambiguous", 0.5)
        elif expect == "mixed":
            intent, conf = "intentional", 0.8
        else:
            intent, conf = "intentional?", 0.6   # settled against the other shots below
    else:   # mixed 1s/2s or irregular
        if expect == "1":
            intent, conf = "defect", 0.85
        elif expect in ("mixed", "2", "3", "4"):
            intent, conf = "intentional", 0.7
        else:
            intent, conf = "ambiguous", 0.5
    out["intent"], out["confidence"] = intent, conf
    out["holds"] = held
    # phase holds for a regular defect cadence (catches holds in slow passages too)
    if intent == "defect" and best and len(out.get("low_phases", [])) == 1:
        out["holds"] = [i for i in range(max(s, 1), min(e, len(d))) if i % best in out["low_phases"]]
    # breaks in an intended on-N cadence: drawings on screen for a different number of frames
    if cls.startswith("on") and cls != "on1s":
        N = int(cls[2:cls.index("s")]); devs, f = [], s
        for k, l in enumerate(L):
            if 0 < k < len(L) - 1 and l != N:
                kind = ("pose hold, likely intended" if l >= 3 * N else
                        "accent on 1s, check" if l < N else "stray hold, likely a glitch")
                devs.append({"frame": f, "frames_on_screen": int(l), "expected": N, "read": kind})
            f += l
        out["cadence_breaks"] = devs
    return out

def analyze(path, expect="auto"):
    expect = {"photoreal": "1", "on1s": "1", "on2s": "2", "on3s": "3", "on4s": "4"}.get(expect, expect)
    F = frames(path); d = diffs(F); n = len(F)
    cuts = hard_cuts(d)
    P, scores = best_period(d, cuts)
    shot_reports = [classify_shot(d, s, e, expect) for s, e in shots(n, cuts)]
    # infer intent from the whole film: one on-N cadence in every moving shot reads as a style choice
    moving = [r for r in shot_reports if r["intent"] != "skip"]
    onN = {r["class"] for r in moving if r["class"].startswith("on") and r["class"] != "on1s"}
    for r in shot_reports:
        if r["intent"] == "intentional?":
            consistent = len(onN) == 1 and all(x["class"] in onN for x in moving)
            r["intent"], r["confidence"] = ("intentional", 0.8) if consistent else ("ambiguous", 0.5)
    # a render-wide defect cadence explains slow or noisy shots too: if most moving frames carry one
    # uneven pattern, an unclear shot whose steps dip on that same phase is the same defect
    dfr = [r for r in moving if r["class"].startswith("uneven") and len(r.get("low_phases", [])) == 1]
    dframes = sum(r["range"][1] - r["range"][0] + 1 for r in dfr)
    mframes = sum(r["range"][1] - r["range"][0] + 1 for r in moving) or 1
    if dfr and dframes / mframes >= 0.6:
        Pd = max({r["period"] for r in dfr}, key=lambda p: sum(1 for r in dfr if r["period"] == p))
        ph = max({r["low_phases"][0] for r in dfr if r["period"] == Pd},
                 key=lambda p: sum(1 for r in dfr if r["period"] == Pd and r["low_phases"][0] == p))
        for r in shot_reports:
            if r["intent"] == "ambiguous":
                t = phase_table(d, r["range"][0], r["range"][1] + 1, Pd)
                if t and t.index(min(t)) == ph and min(t) < 0.6:
                    r["intent"], r["confidence"], r["inferred_from"] = "defect", 0.75, f"render-wide period {Pd}, phase {ph}"
                    r["holds"] = [i for i in range(max(r["range"][0], 1), min(r["range"][1] + 1, len(d))) if i % Pd == ph]
    st = probe(path)
    v = next(x for x in st if x["codec_type"] == "video")
    num, den = map(int, v["r_frame_rate"].split("/"))
    fps = num / den
    tc = lambda f: round(f / fps, 2)
    holds, skipped, intentional, breaks, ask = [], [], [], [], []
    for r in shot_reports:
        if r["intent"] == "defect":
            for i in r["holds"]:
                holds.append(i)
                if (i - 1) in cuts or i in cuts:          # i-1 -> i+1 would blend two shots
                    skipped.append(i)
        elif r["intent"] == "intentional":
            intentional += r["holds"]
            breaks += r.get("cadence_breaks", [])
        elif r["intent"] == "ambiguous":
            ask.append({"shot_s": [tc(r["range"][0]), tc(r["range"][1])], "class": r["class"],
                        "frames": r["range"][1] - r["range"][0] + 1})
    rep = [i for i in holds if i not in skipped]
    moving_frames = sum(r["range"][1] - r["range"][0] + 1 for r in moving) or 1
    amb_share = sum(a["frames"] for a in ask) / moving_frames
    if amb_share >= 0.05:
        verdict = "ASK"
    elif len(rep) > 0.01 * n:
        verdict = "REPAIR"
    elif any(not b["read"].startswith("pose hold") for b in breaks):
        verdict = "RETIME"
    else:
        verdict = "PASS"
    report = {
        "file": os.path.basename(path), "frames": n, "fps": fps, "expect": expect,
        "unique_fps_est": round(fps * (1 - (len(holds) + len(intentional)) / max(n, 1)), 1),
        "hard_cuts_after_frame": cuts, "cut_times_s": [tc(c + 1) for c in cuts],
        "cadence_period": P, "period_scores": {k: round(x, 2) for k, x in scores.items()},
        "shots": [{**{k: v for k, v in r.items() if k != "holds"}, "time_s": [tc(r["range"][0]), tc(r["range"][1])]} for r in shot_reports],
        "hold_frames": holds, "skipped": skipped, "repair": rep,
        "repair_odd": [i for i in rep if i % 2 == 1], "repair_even": [i for i in rep if i % 2 == 0],
        "intentional_holds": intentional, "cadence_breaks": breaks,
        "ambiguous_share": round(amb_share, 3), "ask": ask, "verdict": verdict,
    }
    out = os.path.splitext(path)[0] + "_qc.json"
    json.dump(report, open(out, "w"), indent=1)
    print(f"{n} frames @ {fps:g} fps  expect={expect}  cuts at {report['cut_times_s']}")
    for r in report["shots"]:
        print(f"  {r['time_s'][0]:6.2f}-{r['time_s'][1]:6.2f}s  {r['class']:<30} {r['intent']:<12} conf {r.get('confidence', '-')}"
              + (f"  ({r['inferred_from']})" if r.get("inferred_from") else ""))
    print(f"defect holds {len(holds)} -> repair {len(rep)} (odd {len(report['repair_odd'])}, even {len(report['repair_even'])}), skipped at cuts {skipped}")
    print(f"intended holds kept {len(intentional)}; breaks in an intended cadence {len(breaks)}")
    for b in breaks[:20]:
        print(f"   {tc(b['frame'])} s (frame {b['frame']}): drawing on screen {b['frames_on_screen']} frames, cadence is {b['expected']}: {b['read']}")
    if verdict == "ASK":
        print(f"ASK: {amb_share:.0%} of moving frames have a cadence that could be a style choice or a defect:")
        for a in ask:
            print(f"   {a['shot_s'][0]}-{a['shot_s'][1]} s  {a['class']}: intended (keep) or defect (rebuild)?  -> rerun with --expect")
    print("VERDICT", verdict, " wrote", out)
    return report

def verify(orig, fixed, qc=None):
    O, N = frames(orig), frames(fixed)
    ok = True
    if len(O) != len(N):
        print(f"FAIL frame count {len(O)} -> {len(N)}"); ok = False
    so, sn = probe(orig), probe(fixed)
    ao = [s for s in so if s["codec_type"] == "audio"]; an = [s for s in sn if s["codec_type"] == "audio"]
    if ao and (not an or abs(float(ao[0]["duration"]) - float(an[0]["duration"])) > 0.05):
        print("FAIL audio missing or duration changed"); ok = False
    dO, dN = diffs(O), diffs(N)
    cuts = hard_cuts(dO)
    P, _ = best_period(dO, cuts)
    mask = np.ones(len(dN), bool)
    for c in cuts:
        mask[max(0, c - 1):c + 2] = False
    def ph(d):
        m = np.median(d[mask]); idx = np.arange(len(d))[mask]
        return [round(float(d[idx[idx % P == k]].mean() / m), 2) for k in range(P)]
    print(f"period {P}  phase before {ph(dO)}  after {ph(dN)}")
    keep = set(json.load(open(qc)).get("intentional_holds", [])) if qc else set()
    left = [i for i in range(1, len(N) - 1) if local_med(dN, i) >= 2 and dN[i] < 0.25 * local_med(dN, i) and i not in keep]
    print("holds remaining (expected only at shot starts / cuts):", left)
    if qc:
        changed = json.load(open(qc))["repair"]
    else:
        e = np.array([np.abs(N[i] - O[i]).mean() for i in range(min(len(N), len(O)))])
        changed = [i for i in range(len(e)) if e[i] > max(3.0, 4 * np.median(e))]
    blends = []
    for i in changed:
        if 0 < i < len(O) - 1:
            span = np.abs(O[i + 1] - O[i - 1]).mean()
            if span > 15 and span > 3 * np.median([np.abs(O[j + 1] - O[j - 1]).mean() for j in range(max(1, i - 12), min(len(O) - 1, i + 13), 2)]):
                blends.append(i)
    print("rebuilt frames:", len(changed), "  cross-cut blends (must be 0):", blends)
    if blends:
        ok = False
    print("VERIFY", "PASS" if ok else "FAIL")

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "analyze":
        ex = sys.argv[sys.argv.index("--expect") + 1] if "--expect" in sys.argv else "auto"
        analyze(sys.argv[2], ex)
    elif len(sys.argv) >= 4 and sys.argv[1] == "verify":
        verify(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        print(__doc__)
        print(EXPECT_HELP)
