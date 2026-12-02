# Prompt: finish training the signal classifier on another machine

Paste everything below the line into a new Claude Code session on the training machine,
at the repository root (or in an empty folder, if the repository is not cloned yet).

---

Continue the RadioHound signal classifier: build the feature windows, train, evaluate and save
the model. The code is written and tested on branch **`feat/radiohound-classifier`** of the fork
`Gabriel-smm/argus`. Only the heavy runs are left. Read `documentation/retraining-prompt.md` (the
original brief), `documentation/live-demo-plan.md` and `collect/README.md` first. The demo is **Dec 5**
and live-demo work starts Nov 28, so speed matters more than polish.

## 1. Get the branch

```bash
# If the repository is not cloned yet:
git clone https://github.com/Gabriel-smm/argus.git && cd argus
# Then, in every case:
git fetch origin
git switch feat/radiohound-classifier        # tracks origin/feat/radiohound-classifier
git log --oneline -12                        # top commit: "feat: add training, calibration and evaluation ..."
```

If `git switch` says the branch doesn't exist, it has not been pushed from the laptop yet. Stop and
tell me; do not recreate it from `main`.

## 2. Environment and data

```bash
python3.12 -m venv .venv && source .venv/bin/activate
# Training needs no Laya/torch; skip requirements.txt (laya pulls torch).
pip install numpy lightgbm scikit-learn pytest fastapi uvicorn httpx2 h5py unrar-cffi
python -m pytest tests -q                    # expect 147 passed
python -m collect.dataset fetch              # 228 MB release -> data/radiohound*/
python -m finetune.sources.radiohound        # audit table (about 30 s)
```

The audit should show these, as on the laptop:
- a dead BPSK −20 dBm `on_00` (−14 dB in-band, dropped)
- 10 clipped OOK −20 dBm recordings
- low-SNR drops only for wide signals at −40 dBm (OFDM 10 MHz, OFDM bursts, hopping GFSK)
- 2 ambient recordings dropped as clipped
- kept: psk 215, qam 144, cellular 64, fm_broadcast 48, bluetooth 40, wifi 39, keyfob_ook 38, carrier 24, noise 292

## 3. Build the feature windows

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m finetune.radiohound_dataset
```

This builds 9 views (`clean`, `stress`, `all`, `no_shift`, `no_noise`, `no_gain`, `no_iq`, `no_ambient`,
`no_rate`) into `finetune/out/radiohound/`. It uses every core but one (`--workers N` to change). Keep
the `*_NUM_THREADS=1`: without it, numpy threads oversubscribe the cores. On the laptop (22 cores, before
a PSD speed-up), `clean` took about 6 minutes. Its log line should be
`clean: 7583 windows ... dropped {'not detected': 64, 'too short': 4, 'ambient has a detection': 33}`.
To check one view fast, use `--views clean`.

## 4. Train and evaluate

`finetune/train_classifier.py` **has not been run end to end yet**. Smoke-test it first, fix what
breaks, then do the full run:

```bash
python -W ignore -m finetune.train_classifier --views clean   # needs the clean and stress views
python -W ignore -m finetune.train_classifier                 # full ablation over all views
```

It writes `models/signal-classifier/` (`model.txt` and `meta.json`) and `finetune/out/classifier_report.md`.
It covers:
- the augmentation ablation
- temperature and unknown threshold, from out-of-fold scores
- test groups (clean and stress views), with per-class results, confusion matrices and results by power
- the held-out power run (train −30/−20, test −40) and the held-out bandwidth run (train 0.5/2 MHz, test 5 MHz)
- feature importance

Check that the numbers make sense; don't just accept them.

## What is already decided (don't redo)

- **Classes:** 12 fine classes (CW, BPSK, QPSK, 8PSK, 16QAM, 64QAM, FM, OFDM, GFSK, OOK, OFDM_BURST, NOISE).
  They map to 9 demo classes in `finetune/sources/radiohound.py::SERVICE`. A demo-class probability is
  the sum of its fine classes. `drone_link` and `pulsed_radar` are left out of v1.
- **SNR:** measured **in-band** on the clean part, against the row's RF-off recording, using the
  generator's band edges. Recordings under 3 dB are dropped. Whole-span SNR would have dropped every
  −40 dBm recording.
- **Detection:** `pipeline/signal_features.py` adds a spectral detector for weak continuous signals,
  which `detect_bursts` misses, and drops narrow detections on the DC spike. An RF-on window is labelled
  only from the detection overlapping its labelled band. Otherwise it is dropped, never labelled noise.
- **Split:** always by group (plan row), with `StratifiedGroupKFold`. Seed 20261126.
- **Separability:** a grouped 5-fold check on the clean view gave 99.2% balanced accuracy (demo and
  fine classes). The features don't plateau, so **no CNN** unless the stress or held-out results
  collapse. If they do, report that before building one.
- **Banned features:** no absolute power, noise floor, SNR, centre frequency or offset.

## Still to do after training

1. Add a "Signal classifier (RadioHound)" section to `finetune/README.md`, in its plain style:
   - what is trained
   - how to rebuild
   - the report's key tables (per class, confusion, by power, calibration, coverage against accuracy, ablation, holdouts)
   - an honest paragraph on what the numbers do **not** show: one generator, one HackRF, one signal at a
     time, a lab channel, test rows that are twins of training rows with another seed, generator bandwidths
     that differ from real Wi-Fi/LTE/BLE, and no real room yet
2. Spot-check `pipeline.signal_classifier.classify(load(), iq, 20e6, fc)` on a held-out recording and
   on an ambient one. The ambient one should give nothing, "unknown" or sensible labels.
3. Commit in small commits with imperative subjects, ending with the `Co-Authored-By` line. Run
   `python -m pytest tests` and `cd frontend && npm ci && npx oxlint` before reporting.
4. `models/` is not committed. Tell me the size of `models/signal-classifier/` so I can copy it back
   to the laptop, for example with `scp -r <vm>:argus/models/signal-classifier models/`.

## Rules

- **Never `git push` or open a PR without asking me first**, every time. PRs: ask whether they target
  `Gabriel-smm/argus` (my fork) or `jlimaz/argus` (the original).
- Don't change the feature code (`pipeline/signal_features.py`, `pipeline/features.py`) without telling me.
  The live demo runs the same code, and a model trained on other features won't load (`meta.json`
  stores the feature list).
