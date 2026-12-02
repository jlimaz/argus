# Burst Router

A local web page that classifies the bursts in an IQ recording. Every burst goes
through the three wave 5 models (2D CNN, kNN, LightGBM). The model that did best on
**validation** data for the burst's frequency band makes the call, and the other two
are shown beside it, so a disagreement is visible.

## Start it

```bash
cd mod-classifier
.venv-ui/bin/uvicorn ui.app:app --port 8765 --app-dir .
```

Then open http://localhost:8765. It opens on a test sample already classified.

First time on a new machine, build the environment (versions pinned to the ones the
models were trained with on CRC; no torch):

```bash
python3.12 -m venv .venv-ui && .venv-ui/bin/pip install "numpy==2.5.4" "scipy==1.18.1" "scikit-learn==1.9.1" "lightgbm==4.7.0" "h5py==3.16.0" "onnxruntime==1.31.1" fastapi uvicorn python-multipart matplotlib pytest httpx rich
```

It needs the wave 5 runs in `runs/crc/` (copied from CRC), `runs/crc/routing_w5.json`
(`scripts/build_routing.py`) and `runs/crc/cnn2d_v1_w5/model.onnx`
(`scripts/export_onnx.py`, run on CRC).

## What it does with a recording

1. Reads it: a raw `.cu8`, `.cs8`, `.cs16` or `.cf32` file (with its sample rate and
   centre frequency), or a SigMF `.sigmf-meta` + `.sigmf-data` pair. At most 40
   million samples are read.
2. Finds bursts with `pipeline.features.detect_bursts`, the detector the app uses.
3. Cuts each burst into 4096-sample windows at 20 MS/s with the same front end that
   cut the training windows. If the activity test rejects every window (an
   always-on signal such as a jammer), it retries without the test and marks the
   burst "always-on signal".
4. Runs all three models, each with its own calibration (temperature, and
   "unknown" below its threshold), averaged over the burst's windows.
5. Picks the model for the burst's band from the routing table and reports its
   class and confidence, plus every model's answer and whether they agree.

## How the model is chosen

`scripts/build_routing.py` reads each model's predictions on the validation split,
groups the windows by band, and picks the model with the best validation accuracy
in each band. A band with fewer than 2 validation recordings or 200 windows (or a
band never seen) goes to the overall best model, the 2D CNN. The test split is
used only to score the result:

| Strategy (test, 34,488 windows, 7 classes) | Accuracy | Macro-F1 |
|---|---|---|
| Route by band (used here) | 0.925 | 0.883 |
| 2D CNN alone | 0.914 | 0.871 |
| Average of all three | 0.915 | 0.864 |
| kNN alone | 0.861 | 0.825 |
| LightGBM alone | 0.827 | 0.758 |
| Oracle: always a model that is right (a ceiling, not reachable) | 0.944 | 0.907 |

## Test samples

`ui/samples/` (git-ignored, about 49 MB) holds short slices of real recordings from
the **test** split: DJI and Yuneec drone links (Tampere), two GNSS jammers (GATEMAN,
Triangular), Parrot Wi-Fi (DroneRF), two rtl_433 sensors and a LoRa frame.
`samples.json` gives each one's source, true class and licence.
`scripts/fetch_ui_samples.py` fetches them again (run it on CRC). NIST Wi-Fi and
Bluetooth are missing: their captures sit in a 21.6 GB HDF5 file that cannot be
sliced remotely.

## Live HackRF (test CLI)

`ui/hackrf.py` records from a HackRF One plugged into this computer, `ui/live.py`
runs one pass over a list of frequencies (the app calls it through `pipeline/live_session.py`
and `POST /live/start`), and
`ui/live_cli.py` shows the result in the terminal. **Receive only:** nothing here
transmits.

Two classifiers can name the bursts (`--classifier`):

- `radiohound` (default): the model trained on our own HackRF recordings from the
  RadioHound lab (`pipeline/signal_classifier.py`, model in `models/signal-classifier/`,
  write-up in `finetune/README.md`). Classes: bluetooth, carrier, cellular,
  fm_broadcast, keyfob_ook, psk, qam, wifi, or "unknown" below 54% confidence. It
  also names the modulation. Signals it calls noise are counted but not listed. Runs
  in the repo's `.venv`.
- `mod`: the wave 5 models above, through the same `service.classify` as an upload.
  Needs `.venv-ui`.

One-time setup: `sudo apt install hackrf`, plug in the board with its antenna,
and check that `hackrf_info` lists it.

```bash
cd mod-classifier
../.venv/bin/python -m ui.live_cli --no-classify --once    # radio only: one pass, then exit
../.venv/bin/python -m ui.live_cli                          # live screen, RadioHound classifier
../.venv/bin/python -m ui.live_cli --freq 2.437G --freq 2.462G
../.venv/bin/python -m ui.live_cli --save captures/         # also keep every recording (SigMF)
../.venv/bin/python -m ui.live_cli --replay captures/       # play saved recordings, no radio
.venv-ui/bin/python -m ui.live_cli --classifier mod         # the wave 5 models instead
```

- Default stops: FM 98 MHz (a quick antenna check: stations are always on),
  433.92 MHz, 915 MHz, a cellular downlink (2130 MHz), Wi-Fi channels 1, 6 and 11,
  5 GHz Wi-Fi channels 36 (5180 MHz) and 157 (5785 MHz), and the three Bluetooth LE
  advertising channels (tuned to 2405, 2429 and 2477 MHz, 3 MHz off 2402/2426/2480 so
  the radio's DC spike is not on them). Each is 0.1 s
  at 20 MS/s (the classifier's own rate, so no resampling).
- The screen shows, per stop, a spectrum across the 20 MHz (blank = noise floor,
  full block = 40 dB above it), then the strongest bursts with their class,
  confidence and detail (modulation, or the deciding model for `mod`).
- Gain: start at the defaults (`--lna 24 --vga 20`). If everything looks like one
  wide block near a strong transmitter, lower `--lna`; if nothing shows, raise
  `--vga`. `--amp` adds 11 dB and can overload; leave it off unless signals are weak.
- The HackRF's DC offset (a spike at the exact tuned frequency) is removed before
  burst detection.
- Reading the screen:
  - **Seen (last 5 passes)**: the classes named at each stop over the last passes,
    e.g. `wifi 4/5`. One 0.1 s look is noisy; a class seen in most passes (green)
    is the one to trust. "unknown" is not counted.
  - **Rule says**: the reference label from `pipeline/signal_rules.py` (FM,
    cellular, a full Wi-Fi channel, BLE advertising, 433 MHz pulses), shown beside
    the model, never in place of it. The same rules score the model on saved
    recordings (`finetune/validate_rules.py`, see `finetune/README.md`).
  - Bursts under 3 dB SNR are hidden (`--min-snr`), and so are the radio's own spurs
    once you have a spur list. The Bursts column says how many were hidden.
- Spur list, once per radio: unplug the antenna and run
  `../.venv/bin/python -m ui.live_cli --find-spurs captures/spurs.json`. It records 5
  passes and keeps the narrow signals present in every one (with no antenna, those
  come from the HackRF itself). `captures/spurs.json` is then used automatically.
- Check of the live path: 24 real RadioHound recordings (one per signal type, −20 dBm)
  replayed through the CLI gave the labelled class for 23. The miss is one BPSK
  recording in which the classifier finds no signal even when called directly. The
  model was trained on these recordings, so this checks the plumbing, not accuracy.
- **Leave it recording** (overnight, during class), from the repo root:

  ```bash
  mod-classifier/scripts/record.sh               # label "room", saves every 5th pass
  mod-classifier/scripts/record.sh classroom     # another label
  ```

  It waits until the HackRF is plugged in, keeps the laptop awake (lid closed too),
  restarts the recording if the radio drops out, and saves to
  `mod-classifier/captures/<date>-<label>/` (recordings, `bursts.jsonl`,
  `record.log`). Measured on the real radio: about 7 s per pass, so every 5th pass is
  about 0.9 GB/h. Ctrl+C stops it. Keep the terminal open: closing it stops the
  recording too.
- **All-day recording, by hand.** Unattended runs save only the first `--save-seconds`
  (0.03 s, about a RadioHound recording, ~1.2 MB) of every `--save-every`th pass, and
  stop saving below 5 GB free:

  ```bash
  ../.venv/bin/python -m ui.live_cli --save captures/2026-12-02-class --label classroom \
      --save-every 2 --json captures/2026-12-02-class.jsonl
  ```

  With 9 stops at about 6 s per pass that is about 3 GB/h (`--save-every 4` halves
  it); the header shows the actual rate and free space. `--label` goes into every
  saved file and JSON row: use the room or setting for uncontrolled recordings
  (`classroom`), and what is on for controlled ones (`bluetooth-only`, `wifi-only`,
  `quiet`). Only controlled recordings give trustworthy training labels; classroom
  recordings are test data for the "unknown" threshold, plus Wi-Fi channels by rule.
- Saved recordings upload unchanged to the Burst Router page, and double as a
  replay backup for a demo. `--json FILE` appends every burst as a JSON line.

## Limits

- Trained and tested on lab recordings only; nothing has been measured on the
  team's own radios.
- `pulsed_radar` was trained on simulated waveforms only and has no test data.
- `other_ism` comes from rtl_433_tests, which states no licence (used by Odon's
  decision on Nov 12; check with the team before sharing a model trained on it).
- Each band in the routing table comes mostly from one dataset, so a route may
  reflect that dataset as much as the signal type.
- The Yuneec Typhoon H 5.7 GHz link is labelled `drone_link` but every model calls
  it `wifi`; the label itself is still open (see `configs/taxonomy.toml`).
- When the models disagree, check the burst by hand.
