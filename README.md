
# Raspberry Pi Sound Recognition System — Droniada 2026

This directory contains the software required to perform acoustic signal recognition on a Raspberry Pi for the Droniada 2026 competition.

The system uses Fourier-based audio analysis, acoustic fingerprinting and session-level voting to classify recorded sounds.

## Repository Structure

```text
rpi_sound_recognition/
  analyze_sound.py                  Fourier analysis and fingerprinting core
  sound_recognition_api.py          Mission-level API with session voting
  serial_top_session_capture.py     Serial data acquisition from ESP (top microphone only)
  recognize_session.py              CLI for recorded session classification
  requirements.txt                  Python dependencies
  sounds_wav/*.wav                  Reference audio fingerprint library
```

The current implementation uses only the `top` microphone.

## Installation

Install the required Python dependencies:

```bash
python -m pip install -r requirements.txt
```

## Audio Data Acquisition from ESP

The ESP microcontroller transmits a single PCM16 audio stream from the `top` microphone.

Example of a 60-second recording session:

```bash
python serial_top_session_capture.py \
  --port /dev/ttyACM0 \
  --baud 4000000 \
  --sample-rate 40100 \
  --output-dir sessions \
  --label woda \
  --duration-seconds 60
```

The recorded audio segments are saved in the following directory structure:

```text
sessions/woda/top/capture_1.wav
sessions/woda/top/capture_2.wav
...
```

Default audio segmentation parameters:

```text
Window length = 5 s
Overlap       = 1 s
```

## Session-Level Sound Recognition

To classify a previously recorded audio session, run:

```bash
python recognize_session.py --session sessions/woda
```

The system returns the final classification result, confidence score, individual class votes and the number of processed audio windows.

Example output format:

```text
FINAL label=<class> confidence=<confidence> votes={<votes>} windows=<number_of_windows>
```

## Python API Integration

The recognition system provides a mission-level Python API for integration with external applications.

```python
from pathlib import Path
from sound_recognition_api import MissionSoundRecognizer

recognizer = MissionSoundRecognizer()
paths = sorted(Path("sessions/woda/top").glob("capture_*.wav"))
report = recognizer.identify_session(paths)

print(report.result.label)
print(report.result.confidence)
print(report.votes)
```

## Supported Sound Classes

The current implementation returns the following classification labels:

| Classification label | Description |
|---|---|
| `cieknaca_woda` | Flowing water |
| `pozar_lasu` | Forest fire |
| `armatohaubica_krab` | Krab self-propelled howitzer |
| `bomba_lotnicza` | Aerial bomb |
| `kolumna_pancerna` | Armored vehicle convoy |
| `bron_maszynowa` | Machine gun fire |
| `unknown` | Unknown sound |

Original classification labels are preserved to maintain compatibility with the existing software.

## Technologies and Methods

- Python
- Raspberry Pi
- ESP32
- Fourier analysis
- Acoustic fingerprinting
- Digital signal processing (DSP)
- PCM16 audio acquisition
- High-speed serial communication
- Overlapping audio window segmentation
- Session-level classification and voting
- Mission-level API integration
