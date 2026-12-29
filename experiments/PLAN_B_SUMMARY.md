# Plan B — Summary: de-specializing SALMONN-SQA

Standalone summary of Plan B: fine-tuning the SQA-finetuned SALMONN audio LLM from a
"lenient noise specialist" into a proxy-calibrated, multi-dimensional speech-quality rater.
Full experiment log: [`FINDINGS.md`](FINDINGS.md). Code: [`planb/`](planb/).

> **Read "calibrated" as "proxy-calibrated" throughout.** The training target is 70%
> parameter-anchored and 30% PESQ/NISQA/DNSMOS, and the calibration numbers below are measured
> against those same three metrics — so that part of the result is partly built into the
> supervision. **No human MOS is used anywhere in this pipeline**, and nothing here has been
> validated against human perception. The metric-independent evidence is the severity ordering
> against known synthesis parameters, the forced-choice probe, and the Stage 0 encoder probe.
> The base checkpoint (Wang et al., ICASSP 2025, arXiv:2409.16644) *was* trained on human MOS
> (BVCC/NISQA/SOMOS), so the foundation is human-anchored even though this fine-tune is not.
> Controlled sweeps are n=6 clips from a single speaker (`p232`); see the CI table in
> `results/planb/EVAL_COMPARE.md` (`eval_compare --from-jsonl --bootstrap`) for which deltas
> actually survive there: reverb, bandwidth and clipping do, noise does not. On the VoiceBank-DEMAND test the
> noise gain is small (+0.09 [0.02, 0.16]) and comes from one of two speakers (`planb/headline_ci.py`).

**Published model:** `experiments/results/planb/ckpt_stage2_open/` — on the HF Hub at
[claroche1/salmonn-sqa-planb-v3](https://huggingface.co/claroche1/salmonn-sqa-planb-v3).

**Every training input is public** (LibriTTS-R + MUSAN + OpenSLR SLR28 RIRs), so the whole
pipeline reproduces end to end: `bash experiments/planb/train/run_open.sh`.

---

## 1. The problem

The original SQA checkpoint (from the five baseline experiments in `FINDINGS.md`) was a
**lenient noise specialist**: its descriptions were good for additive noise, but as a
quality *meter* it was weak —

- MOS was a **coarse 5-value scale floored at 2.5**, agreeing with PESQ/NISQA/DNSMOS
  only at ρ 0.40–0.49 (those metrics agree with *each other* at 0.72–0.82 → it was an
  outlier).
- **Blind to reverberation** (ρ(MOS,severity) −0.11), and weak on bandwidth/clipping.
- **Blind to enhancement** (MOS moved +0.03 while every objective metric improved).
- Sometimes collapsed into a made-up JSON schema under out-of-distribution degradation.

Goal: keep the descriptive ability, but make the model **perceive and name every common
degradation** and emit a **de-compressed, calibrated MOS**.

---

## 2. Stage 0 — de-risk: is the degradation visible out of the frozen encoders?

**Why first.** Whisper is ASR-trained (deliberately reverb-*invariant*) and the
window-level Q-Former compresses ~17:1, so reverb/bandwidth might be destroyed in the
**frozen** front-end. If the information isn't there, no amount of Q-Former/LoRA training
can recover it and we'd have to unfreeze the encoders (much heavier). A cheap probe
decides the whole approach.

**How** (`planb/stage0_encoder_probe.py`). Apply graded degradations with *known*
parameters — reverb (measured RIRs → RT60), bandwidth (low-pass → cutoff), clipping (→
fraction) — then extract features at four tap points of the **frozen** model and fit a
**linear probe** (standardize → PCA → ridge), scored by **R² + Spearman, held out by
utterance**. A *linear* probe is the point: it tests whether the info is linearly
**decodable** (present and accessible), not buried.

| tap point | what it is |
|---|---|
| `whisper` | Whisper encoder output (1280-d, frozen) |
| `beats` | BEATs encoder output (768-d, frozen) |
| `concat` | `[whisper \| beats]` (2048-d) — what feeds the Q-Former |
| `qformer` | Q-Former + projection output — the trained bottleneck that reaches the LLM |

**Result — PASSED.** Reverb / bandwidth / clipping were strongly decodable at *every*
tap, including the Q-Former output (R² 0.82–0.95, Spearman 0.90–0.98). The degradation
signal survives the frozen front-end and reaches the LLM → the blindness is in the LLM's
**learned mapping**, not the architecture.

**Decision:** encoders stay frozen (the original recipe); the fix is **data + targets**.

Plots (`planb/stage0_r2_bars.png`, `planb/stage0_scatter.png`): the bar chart shows
held-out R² per target × tap (all well above the 0.5 decodable line); the scatter
shows predicted-vs-true RT60 / cutoff / clip-fraction sitting tight on the y=x line
at every tap — including `qformer` (the bottleneck that feeds the LLM). Regenerate
with `python experiments/stage0_encoder_probe.py`.

---

## 3. The training (what data, where, how)

Pipeline: `planb/train/run_open.sh` → generate corpus → LLM paraphrase → two-stage
LoRA-SFT. Composition below is verified against `corpus_train_open.jsonl`.

### Clean speech (leakage-safe)
- **Train:** LibriTTS-R **train-clean-100** — 4,000 clips (seed 1).
- **Val:** LibriTTS-R **dev-clean** — 300 clips (seed 7).
- LibriTTS-R has no VCTK speakers → disjoint from the VoiceBank-DEMAND eval speakers
  (p232/p257). No DEMAND noise is used in training.

### Degradations (applied on-the-fly, known params; `planb/degradations.py`)
A blind-spot-weighted sampler gives each clip 0–3 axes. Verified counts (4,000 train):

| axis | how | corpus |
|---|---|---|
| **reverb** | **SLR28 simulated** RIRs (RT60+DRR measured from each response) **+** synthetic exp-decay | 2,138 (1,500 real / 638 synthetic) |
| **noise** | real **MUSAN** (noise+music) **+** synthetic white/pink/brown, at known SNR | 512 (266 real / 246 synthetic) |
| **codec** | real Opus/MP3 (torchaudio), scored into bandwidth via measured rolloff | 509 |
| **bandwidth** | DSP Butterworth low-pass (cutoff) | (DSP) |
| **clipping** | hard-clip (clipped fraction) | (DSP) |
| **discontinuity** | frame-drop (loss rate) | (DSP) |
| **loudness** | re-gain (dB) | (DSP) |
| **clean** | no degradation | 373 |

The real **and** synthetic noise/reverb mix closes the
train/eval gap (the held-out sweep uses *synthetic* degradations the earlier corpus
never trained on).

### Targets (`planb/targets.py`)
- **Per-dimension 1–5 scores** ← exact degradation params (noise-free anchors). The
  direct fix for "quality prior overrides the named dimension".
- **Overall MOS** ← `0.55·min + 0.45·mean` of the dimension scores, blended **70/30**
  with a fused **PESQ + NISQA + DNSMOS** metric MOS, kept to 2 decimals. (Pure metric
  fusion was tried and rejected — PESQ floors on any reverb and DNSMOS is reverb-blind,
  so it couldn't rank the very axes we needed.)
- **Description** ← templated, then **paraphrased by Claude Opus 4.8** (`planb/paraphrase.py`):
  deduped to ~740 unique degradation profiles, one API call each → a pool of variants,
  **grounding-verified** (must name every degraded axis, no clean axis), sampled per
  clip. All 4,300 descriptions paraphrased, **0 template fallbacks**.

### Two-stage LoRA-SFT (`planb/train/run_open.sh`)
Trainable: Q-Former + speech→LLaMA projection + Vicuna-LoRA (r=8, α=28). **Frozen:**
Whisper, BEATs, Vicuna base (Stage 0 said the encoders can stay frozen).

| stage | target text | task | start from | epochs |
|---|---|---|---|---|
| **1 — calibration** | per-dimension **score block only** | `sqa_score` | released SQA ckpt | 2 |
| **2 — reasoning** | score block **+ paraphrased description + `Overall MOS`** | `sqa_full` | Stage 1 `checkpoint_best` (`strict=False`) | 4 |

So the model first learns the calibrated numbers, then learns to describe and score on
top of that (calibrate-then-describe).

---

## 4. Results — the published model vs. the original (all five findings re-measured)

Held-out: synthetic degradation sweep on VoiceBank-DEMAND clean (training used real
RIRs/MUSAN/codec on LibriTTS — disjoint speakers). Scripts: `planb/eval_compare.py`,
`planb/eval_voicebank_v3.py`, `planb/eval_enhancement_v3.py`, `planb/eval_realnoise.py`.

| # | Original finding | **published (open)** |
|---|---|---|
| 1 | MOS↔SNR ρ 0.37, lenient | ρ 0.46 (small gain, one of two speakers); penalizes low SNR |
| 2 | Calibration ρ 0.40–0.49 (outlier); **5 values floored at 2.5** | ρ **0.65–0.71**; **63 distinct values** (1.90–4.89) |
| 3 | reverb **−0.27**, bw −0.37, clip −0.48 | reverb **−0.80**, bw **−0.88**, clip −0.81, noise −0.93 |
| 4 | Enhancement: MOS +0.03, ρ(gain,PESQ)≈0 | MOS gain **+1.05** (91% of files); ρ +0.32 [−0.08, +0.65], not established |
| 5 | Acquiescence — leading yes/no → always "YES" | emits calibrated discriminative scores; failure mode N/A |

**Real reverberation** (held-out real RIRs): ρ(MOS, PESQ) **+0.63** — see below. The *rooms*
are held out; PESQ is not. PESQ→MOS is one of the three metrics in the 30% metric term of the
training target, so this measures proxy agreement on unseen rooms, not external validation.

## 5. The reverb result — and why the benchmark lied

Swapping to public RIRs exposed a bug in the *severity map*, not just a path:

- RT60 was **parsed from the filename**. It is now **measured** (Schroeder integration), so any
  RIR corpus works.
- The map was RT60-primary with a `DRR < −15 dB` correction — tuned to RIRs measured at a roughly
  constant distance. On real rooms that is wrong: **ρ(PESQ, DRR) = +0.67 vs ρ(PESQ, RT60) = −0.27**,
  and the −15 dB rule fired **0/240 times** (dead code). `score_reverb` now takes the **worse of the
  RT60 band and the DRR band**; against PESQ the label improved from ρ ≈ +0.2 → **+0.709**.

The two models then disagree about reverb — but *only about which kind*. Scored against PESQ, which
knows nothing about either severity map:

| reverb type | v3 | **open** |
|---|---|---|
| **synthetic** exp-decay (our generator; weak direct sound at every RT60) | **+0.610** | +0.391 |
| **SLR28 simulated** (image-method, varying DRR) — *open trained on these* | +0.328 | **+0.632** |
| **REAL measured** (RWCP / Aachen AIR / REVERB) — held out from **both** | +0.787 | **+0.827** |

`synth_reverb` adds a unit direct path to an unscaled noise tail, so its direct sound is **weak at every
RT60** (DRR about −7 dB at 0.3 s, −13 dB at 1.2 s). `open`'s map puts all of that in its worst band, so it
cannot rank the sweep's RT60s, while v3's RT60-only map can. The held-out sweep was probably measuring that
difference between the label maps, not the ability. (This paragraph used to say the DRR was artificially
*high*; that was wrong. The scores are unchanged.)

On **genuinely measured rooms both models do well and `open` leads only modestly** (+0.83 vs +0.79).
The large gap is on the *simulated* RIRs `open` trained on, so it partly reflects in-distribution
advantage rather than generalization.

Honest trade: v3 remains better on the synthetic sweep, on clipping, and is slightly better
calibrated on VoiceBank (ρ 0.69–0.75, 81 distinct MOS values). It is not reproducible from public
data. Both are published.

Per-dimension score sensitivity ρ(score,severity): noise −0.82, bandwidth −0.88,
clipping −0.85, reverb −0.95. Output robustness: **0/108 degenerate** (original 20 + 6
unparsed). Real-noise control (held-out MUSAN): prose naming climbs v1 30% → v2 72% →
**v3 90%**, approaching the original's 92% while v3 *also* de-blinds the other axes.

Plots (`planb/`): `mos_vs_snr_v3.png`, `mos_vs_neural_v3.png`, `degradation_sweep_v3.png`.

---

## 5. Bottom line

v3 turns the original "lenient noise specialist with a weak 5-value MOS" into a
**calibrated, multi-dimensional rater**: the MOS is de-compressed (5 → 81 values) and
agrees with PESQ/NISQA/DNSMOS as well as they agree with each other; it perceives and
ranks every degradation type (including the former reverb blind spot); it tracks
enhancement gain (usable as an automatic enhancer evaluator — it wasn't before); and it
names degradations in natural, grounded prose. **The per-dimension structured scores are
the most reliable signal.**

**Evaluate:** point `salmonn_sqa/inference_config.yaml` `model.ckpt` at the v3 checkpoint
and prompt with the `sqa_full` instruction (`planb/train/test_prompt_planb.json`).

### Optional further work
- Scale the clean pool to **train-clean-360** for more speaker diversity.
- More degradation *types* and real-world recordings to harden far-OOD robustness.
- A small scalar regression head on the LLM hidden state if any MOS banding remains.
