from transformers import pipeline
import soundfile as sf
import numpy as np
import torch
import warnings
import os
import sys
import time
from collections import Counter

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIG  — tweak these without touching logic
# ─────────────────────────────────────────────
DIMENSIONAL_MODEL = "/mnt/d/local_emotion_models/dimensional_model"
CATEGORICAL_MODEL  = "/mnt/d/local_emotion_models/categorical_model"

WINDOW_SEC   = 3.0   # each analysis chunk length (seconds)
STEP_SEC     = 1.5   # overlap step  → 50 % overlap for smoother tracking
MIN_CONF     = 0.30  # ignore windows below this categorical confidence
SAMPLE_RATE  = 16000
BATCH_SIZE   = 4     # how many chunks to push through GPU at once
DEBUG        = False  # set True to print raw model output

# ─────────────────────────────────────────────
#  COLOUR CODES (terminal)
# ─────────────────────────────────────────────
R  = "\033[91m";  G  = "\033[92m";  Y  = "\033[93m"
B  = "\033[94m";  M  = "\033[95m";  C  = "\033[96m"
W  = "\033[97m";  DIM = "\033[2m";  RESET = "\033[0m"; BOLD = "\033[1m"

EMOTION_COLOURS = {
    "happy":     G,  "neutral":   W,  "sad":      B,
    "angry":     R,  "fear":      M,  "disgust":  Y,
    "surprised": C,  "calm":      C,
}

# ─────────────────────────────────────────────
#  GPU CHECK
# ─────────────────────────────────────────────
def check_gpu():
    if not torch.cuda.is_available():
        print(f"{Y}⚠  No CUDA GPU detected — falling back to CPU (slow).{RESET}")
        return -1
    name = torch.cuda.get_device_name(0)
    mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"{G}✔  GPU detected:{RESET} {name}  ({mem:.1f} GB VRAM)")
    return 0

# ─────────────────────────────────────────────
#  MODEL LOADER
# ─────────────────────────────────────────────
def load_models(device):
    print(f"\n{BOLD}Loading models into {'GPU' if device == 0 else 'CPU'}...{RESET}")
    t0 = time.time()

    dim_clf = pipeline(
        "audio-classification",
        model=DIMENSIONAL_MODEL,
        device=device,
        torch_dtype=torch.float32,   # float16 causes dtype mismatch with wav2vec2 input
    )
    cat_clf = pipeline(
        "audio-classification",
        model=CATEGORICAL_MODEL,
        device=device,
        torch_dtype=torch.float32,   # float16 causes dtype mismatch with wav2vec2 input
    )

    print(f"{G}✔  Both models loaded in {time.time()-t0:.1f}s{RESET}\n")
    return dim_clf, cat_clf

# ─────────────────────────────────────────────
#  AUDIO LOADER & VALIDATOR
# ─────────────────────────────────────────────
def load_audio(file_path):
    if not os.path.exists(file_path):
        sys.exit(f"{R}✘  File not found: {file_path}{RESET}")

    audio, sr = sf.read(file_path, dtype="float32")

    # Mono conversion
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
        print(f"{Y}⚠  Stereo detected — converted to mono.{RESET}")

    # Resample if needed
    if sr != SAMPLE_RATE:
        print(f"{Y}⚠  Sample rate {sr}Hz — resampling to {SAMPLE_RATE}Hz...{RESET}")
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE

    # Normalise amplitude — keeps wav2vec2 confident on quiet recordings
    rms_before = float(np.sqrt(np.mean(audio**2)))
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    rms_after  = float(np.sqrt(np.mean(audio**2)))

    duration = len(audio) / sr
    print(f"{G}✔  Audio loaded:{RESET} {duration:.2f}s | {sr}Hz | mono")
    print(f"{G}✔  Normalised:{RESET}  RMS {rms_before:.4f} → {rms_after:.4f}")
    return audio, sr

# ─────────────────────────────────────────────
#  SLICER  — yields (start_sec, numpy_chunk)
# ─────────────────────────────────────────────
def slice_audio(audio, sr, window_sec, step_sec):
    win = int(window_sec * sr)
    stp = int(step_sec   * sr)
    chunks = []
    starts = []
    for s in range(0, len(audio) - win + 1, stp):
        chunks.append(audio[s : s + win])
        starts.append(s / sr)
    return starts, chunks

# ─────────────────────────────────────────────
#  BATCH INFERENCE  — maximises GPU utilisation
# ─────────────────────────────────────────────
def batch_infer(clf, chunks, batch_size):
    """
    HuggingFace audio-classification pipeline requires inputs as either:
      - a file path (str), OR
      - a dict: {"array": np.ndarray (float32, 1-D), "sampling_rate": int}
    Passing raw lists or wrong dtypes causes ValueError.
    """
    results = []
    for i in range(0, len(chunks), batch_size):
        batch = [
            {"array": np.array(c, dtype=np.float32), "sampling_rate": SAMPLE_RATE}
            for c in chunks[i : i + batch_size]
        ]
        results.extend(clf(batch))
    return results

# ─────────────────────────────────────────────
#  PARSE DIMENSIONAL OUTPUT
#  handles both Capitalised and lowercase keys
# ─────────────────────────────────────────────
def parse_dims(raw):
    d = {item["label"].lower(): item["score"] for item in raw}
    return {
        "valence":   d.get("valence",   d.get("v", 0.0)),
        "arousal":   d.get("arousal",   d.get("a", 0.0)),
        "dominance": d.get("dominance", d.get("d", 0.0)),
    }

# ─────────────────────────────────────────────
#  VAD → QUADRANT LABEL
# ─────────────────────────────────────────────
def vad_quadrant(v, a):
    if v >= 0 and a >= 0: return "Excited / Happy"
    if v <  0 and a >= 0: return "Angry / Fearful"
    if v >= 0 and a <  0: return "Calm / Content"
    return                       "Sad / Depressed"

# ─────────────────────────────────────────────
#  ASCII MINI-BAR
# ─────────────────────────────────────────────
def bar(value, width=20):
    # value in [-1, 1] or [0, 1]
    norm  = (value + 1) / 2          # map [-1,1] → [0,1]
    norm  = max(0.0, min(1.0, norm))
    filled = int(norm * width)
    return "█" * filled + "░" * (width - filled)

def conf_bar(score, width=16):
    filled = int(score * width)
    return "█" * filled + "░" * (width - filled)

# ─────────────────────────────────────────────
#  MAIN ANALYSIS
# ─────────────────────────────────────────────
def analyze(file_path, dim_clf, cat_clf):
    audio, sr = load_audio(file_path)
    starts, chunks = slice_audio(audio, sr, WINDOW_SEC, STEP_SEC)

    if not chunks:
        sys.exit(f"{R}✘  Audio too short for windowed analysis (need ≥ {WINDOW_SEC}s).{RESET}")

    n = len(chunks)
    print(f"{DIM}Analysing {n} windows ({WINDOW_SEC}s each, {STEP_SEC}s step)...{RESET}\n")

    t0 = time.time()
    cat_raw = batch_infer(cat_clf, chunks, BATCH_SIZE)
    dim_raw = batch_infer(dim_clf, chunks, BATCH_SIZE)
    elapsed = time.time() - t0
    print(f"{G}✔  Inference done in {elapsed:.2f}s  ({elapsed/n:.2f}s/window){RESET}\n")

    if DEBUG:
        print("RAW CAT[0]:", cat_raw[0])
        print("RAW DIM[0]:", dim_raw[0])

    # ── Build per-window records ──────────────
    windows = []
    for i, (start, cat, dim) in enumerate(zip(starts, cat_raw, dim_raw)):
        top       = cat[0]
        label     = top["label"].lower()
        conf      = top["score"]
        dims      = parse_dims(dim)
        end       = start + WINDOW_SEC
        windows.append({
            "idx":       i,
            "start":     start,
            "end":       end,
            "label":     label,
            "conf":      conf,
            "all_cat":   {x["label"].lower(): x["score"] for x in cat},
            **dims,
        })

    # ── Filter low-confidence windows ─────────
    valid = [w for w in windows if w["conf"] >= MIN_CONF]
    if not valid:
        print(f"{Y}⚠  All windows below confidence threshold ({MIN_CONF:.0%}). Showing all.{RESET}")
        valid = windows

    # ── Aggregate statistics ──────────────────
    labels      = [w["label"]     for w in valid]
    confs       = [w["conf"]      for w in valid]
    valences    = [w["valence"]   for w in valid]
    arousals    = [w["arousal"]   for w in valid]
    dominances  = [w["dominance"] for w in valid]

    primary_emotion = Counter(labels).most_common(1)[0][0]
    avg_conf        = float(np.mean(confs))
    avg_v           = float(np.mean(valences))
    avg_a           = float(np.mean(arousals))
    avg_d           = float(np.mean(dominances))
    emotion_dist    = Counter(labels)
    quadrant        = vad_quadrant(avg_v, avg_a)
    total_dur       = audio.shape[0] / sr

    # ─────────────────────────────────────────
    #  TERMINAL DASHBOARD
    # ─────────────────────────────────────────
    W_ = 56   # dashboard width

    def line(content=""):
        print(f"  {content}")

    print()
    print(f"  {BOLD}{'━'*W_}{RESET}")
    print(f"  {BOLD}{C}  ◈  UNIFIED EMOTIONAL PROFILE  ◈{RESET}")
    print(f"  {BOLD}{'━'*W_}{RESET}")

    # Primary emotion
    ec = EMOTION_COLOURS.get(primary_emotion, W)
    line(f"{BOLD}Primary Emotion  {ec}{primary_emotion.upper()}{RESET}  "
         f"({avg_conf:.0%} avg confidence)")
    line(f"VAD Quadrant     {BOLD}{quadrant}{RESET}")
    line(f"Audio Duration   {total_dur:.1f}s   |   "
         f"Windows analysed: {len(valid)}/{n}")

    print(f"\n  {'─'*W_}")
    line(f"{BOLD}DIMENSIONAL SCORES{RESET}   [─1 negative  ·  0 neutral  ·  +1 positive]")
    print(f"  {'─'*W_}")

    def dim_row(name, val, low, high):
        sign = G if val > 0.1 else (R if val < -0.1 else DIM)
        line(f"{name:<12} {sign}{bar(val)}{RESET}  {sign}{val:+.3f}{RESET}"
             f"  {DIM}[{low} ↔ {high}]{RESET}")

    dim_row("Valence",   avg_v, "Negative",  "Positive")
    dim_row("Arousal",   avg_a, "Calm",      "Excited")
    dim_row("Dominance", avg_d, "Submissive","Dominant")

    # Emotion distribution
    print(f"\n  {'─'*W_}")
    line(f"{BOLD}EMOTION DISTRIBUTION{RESET}  ({len(valid)} windows)")
    print(f"  {'─'*W_}")
    total_w = len(valid)
    for emo, count in emotion_dist.most_common():
        pct = count / total_w
        ec2 = EMOTION_COLOURS.get(emo, W)
        line(f"{emo:<12} {ec2}{conf_bar(pct)}{RESET}  {ec2}{pct:.0%}{RESET}  ({count} windows)")

    # Emotion timeline
    print(f"\n  {'─'*W_}")
    line(f"{BOLD}EMOTION TIMELINE{RESET}  (each row = one {WINDOW_SEC:.0f}s window)")
    print(f"  {'─'*W_}")
    line(f"{'TIME':<14} {'EMOTION':<12} {'CONF':<8} {'V':>6} {'A':>6} {'D':>6}")
    line(f"{'─'*13:<13}  {'─'*11:<11}  {'─'*6:<6}  {'─'*5}  {'─'*5}  {'─'*5}")
    for w in windows:
        ec3 = EMOTION_COLOURS.get(w["label"], W)
        flag = "" if w["conf"] >= MIN_CONF else f"{Y}⚠{RESET}"
        line(f"{w['start']:>4.1f}s–{w['end']:.1f}s   "
             f"{ec3}{w['label']:<12}{RESET} "
             f"{w['conf']:.0%}     "
             f"{w['valence']:>+.2f}  {w['arousal']:>+.2f}  {w['dominance']:>+.2f} {flag}")

    print(f"\n  {BOLD}{'━'*W_}{RESET}\n")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    test_audio = "/mnt/d/test_fixed1.wav"

    device    = check_gpu()
    dim_clf, cat_clf = load_models(device)
    analyze(test_audio, dim_clf, cat_clf)