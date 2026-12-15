#!/usr/bin/env python3
"""Studio-grade procedural Cozy Lofi + Alpine Steam Train & Nature Foley engine.

Pure Python 3 + numpy + scipy.signal synthesizer producing warm 48,000 Hz 16-bit
stereo WAV soundtracks with ZERO harsh broadband white noise:
  1. Cozy Lofi Music (~70% signal energy):
     - 8 nostalgic jazz/lofi 4-chord & 8-chord progressions selected
       deterministically by `seed` and `mood` (68-78 BPM default).
     - Warm Fender Rhodes / felt electric piano (fundamental + gentle 2nd/3rd
       harmonics + soft bell transient + tape wow/flutter + stereo tremolo/chorus
       + warm 2.4 kHz low-pass filter + subtle kick sidechain breathing).
     - Warm round upright/sub bass playing root-fifth grooves with soft envelope.
     - Delicate nylon/acoustic fingerpicked counter-melody with warm stereo
       ping-pong tape delay echo.
     - Dusty lofi boom-bap drum groove (soft ~58 Hz thumpy kick, warm wooden
       rimshot/snare on beats 2 & 4 with micro-swing, soft brushed shaker/hat,
       and gentle 4.2 kHz low-passed warm vinyl crackle).
  2. Spatialized Steam Train & Alpine Nature Foley (~30% signal energy):
     - Wheel-synced 4-beat Steam Chuff-Chuff (`CHUFF-chuff-chuff-chuff` at
       3.2-4.2 Hz + subtle piston hiss) with smooth distance envelope and
       stereo panning from left (-0.5) -> center (0.0) -> right (+0.5) across
       `[train_enter_norm, train_exit_norm]`.
     - Rhythmic rail-joint clickety-clack (`da-dum ... da-dum` bogie wheel
       pulses) layered beneath the steam chuff.
     - Nostalgic distant 3-note brass steam whistle harmonized to the key,
       softened with low-pass & multi-tap Alpine canyon reverb echo.
     - Gentle Alpine nature bed: LFO-modulated band-limited mountain creek
       murmur + Minnaert water-droplet ripples (plus optional gentle distant
       waterfall cascade) and occasional wide-stereo melodic Alpine birdsong
       (automatically disabled during `starlight_night` and `snowy_dusk`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

SAMPLE_RATE: int = 48000


# ---------------------------------------------------------------------------
# Musical Theory & 8 Nostalgic Jazz/Lofi Progressions
# ---------------------------------------------------------------------------


def midi_to_hz(midi_note: float) -> float:
    """Convert MIDI note number to frequency in Hz (A4 = 69 = 440.0 Hz)."""
    return 440.0 * (2.0 ** ((float(midi_note) - 69.0) / 12.0))


PROGRESSIONS: list[dict[str, Any]] = [
    {
        "name": "sunset_viaduct_4",
        "key": "C_major",
        "whistle_midi": [72, 76, 79],  # C5 - E5 - G5
        "melody_scale": [67, 69, 72, 74, 76, 79, 81],
        "chords": [
            ("Fmaj9", 41, 48, [53, 57, 60, 64, 67]),
            ("Em7", 40, 47, [52, 55, 59, 62, 67]),
            ("Dm9", 38, 45, [50, 53, 57, 60, 64]),
            ("Cmaj9", 36, 43, [52, 55, 59, 62, 64]),
        ],
    },
    {
        "name": "golden_valley_4",
        "key": "Eb_major",
        "whistle_midi": [70, 74, 77],  # Bb4 - D5 - F5
        "melody_scale": [67, 68, 70, 72, 75, 77, 79],
        "chords": [
            ("Ebmaj9", 39, 46, [51, 55, 58, 62, 65]),
            ("Cm9", 36, 43, [51, 55, 58, 62, 67]),
            ("Fm9", 41, 48, [51, 56, 60, 63, 67]),
            ("Bb13", 34, 41, [50, 56, 60, 62, 67]),
        ],
    },
    {
        "name": "highland_pass_4",
        "key": "D_major",
        "whistle_midi": [74, 78, 81],  # D5 - F#5 - A5
        "melody_scale": [66, 69, 71, 74, 76, 78, 81],
        "chords": [
            ("Gmaj9", 43, 38, [55, 59, 62, 66, 69]),
            ("F#m7", 42, 49, [54, 57, 61, 64, 69]),
            ("Em9", 40, 47, [55, 59, 62, 66, 67]),
            ("Dmaj9", 38, 45, [54, 57, 61, 64, 66]),
        ],
    },
    {
        "name": "misty_pine_8",
        "key": "C_major",
        "whistle_midi": [72, 76, 79],  # C5 - E5 - G5
        "melody_scale": [67, 69, 72, 74, 76, 79, 81],
        "chords": [
            ("Fmaj9", 41, 48, [53, 57, 60, 64, 67]),
            ("G13", 43, 38, [53, 57, 59, 64, 67]),
            ("Em9", 40, 47, [52, 55, 59, 62, 67]),
            ("Am9", 45, 40, [52, 55, 59, 60, 64]),
            ("Dm9", 38, 45, [53, 57, 60, 64, 69]),
            ("G13sus4", 43, 38, [53, 57, 60, 64, 67]),
            ("Cmaj9", 36, 43, [52, 55, 59, 62, 67]),
            ("C9sus4", 36, 43, [53, 58, 62, 64, 67]),
        ],
    },
    {
        "name": "blue_lantern_8",
        "key": "Bb_major",
        "whistle_midi": [70, 74, 77],  # Bb4 - D5 - F5
        "melody_scale": [65, 67, 70, 72, 74, 77, 79],
        "chords": [
            ("Ebmaj9", 39, 46, [55, 58, 62, 65, 67]),
            ("Dm7", 38, 45, [53, 57, 60, 62, 65]),
            ("Gm9", 43, 38, [53, 57, 58, 62, 65]),
            ("Fm9", 41, 48, [51, 56, 60, 63, 67]),
            ("Ebmaj9", 39, 46, [51, 55, 58, 62, 65]),
            ("Dm7", 38, 45, [53, 57, 60, 65, 69]),
            ("Cm9", 36, 43, [51, 55, 58, 62, 67]),
            ("F13sus4", 41, 48, [51, 58, 60, 62, 67]),
        ],
    },
    {
        "name": "autumn_timber_4",
        "key": "Ab_major",
        "whistle_midi": [68, 72, 75],  # Ab4 - C5 - Eb5
        "melody_scale": [65, 68, 70, 72, 75, 77, 80],
        "chords": [
            ("Dbmaj9", 37, 44, [53, 56, 60, 63, 68]),
            ("Cm7", 36, 43, [51, 55, 58, 63, 67]),
            ("Bbm9", 34, 41, [49, 53, 56, 60, 65]),
            ("Abmaj9", 44, 39, [51, 55, 58, 60, 63]),
        ],
    },
    {
        "name": "starlight_glacier_8",
        "key": "F_major",
        "whistle_midi": [69, 72, 77],  # A4 - C5 - F5
        "melody_scale": [65, 67, 69, 72, 74, 77, 79],
        "chords": [
            ("Bbmaj9", 34, 41, [50, 53, 57, 60, 65]),
            ("C13sus4", 36, 43, [53, 57, 58, 62, 67]),
            ("Am7", 45, 40, [52, 55, 60, 64, 67]),
            ("Dm9", 38, 45, [53, 57, 60, 64, 69]),
            ("Gm9", 43, 38, [53, 57, 58, 62, 65]),
            ("C9sus4", 36, 43, [52, 58, 62, 64, 67]),
            ("Fmaj9", 41, 48, [53, 57, 60, 64, 67]),
            ("Cm9", 36, 43, [51, 55, 58, 62, 65]),
        ],
    },
    {
        "name": "emerald_meadow_8",
        "key": "A_major",
        "whistle_midi": [69, 73, 76],  # A4 - C#5 - E5
        "melody_scale": [66, 69, 71, 73, 76, 78, 81],
        "chords": [
            ("Dmaj9", 38, 45, [54, 57, 61, 64, 69]),
            ("E13sus4", 40, 47, [50, 57, 59, 61, 66]),
            ("C#m7", 37, 44, [52, 56, 59, 64, 68]),
            ("F#m9", 42, 37, [52, 57, 61, 64, 68]),
            ("Bm9", 35, 42, [50, 54, 57, 61, 66]),
            ("E13", 40, 47, [50, 56, 59, 61, 66]),
            ("Amaj9", 45, 40, [52, 56, 59, 61, 64]),
            ("Em9", 40, 47, [50, 55, 59, 62, 66]),
        ],
    },
]


MOOD_PROFILES: dict[str, dict[str, Any]] = {
    "golden_hour": {
        "prog_offset": 0,
        "bpm_range": (72.5, 75.5),
        "rhodes_cutoff_hz": 2400.0,
        "swing": 0.56,
        "vinyl_level": 0.018,
        "creek_level": 1.00,
        "birds": True,
        "bird_rate": 1.0,
        "rain_droplets": False,
    },
    "misty_dawn": {
        "prog_offset": 3,
        "bpm_range": (68.5, 71.5),
        "rhodes_cutoff_hz": 2220.0,
        "swing": 0.55,
        "vinyl_level": 0.017,
        "creek_level": 1.06,
        "birds": True,
        "bird_rate": 1.15,
        "rain_droplets": False,
    },
    "blue_hour": {
        "prog_offset": 4,
        "bpm_range": (69.5, 72.5),
        "rhodes_cutoff_hz": 2180.0,
        "swing": 0.56,
        "vinyl_level": 0.020,
        "creek_level": 0.96,
        "birds": True,
        "bird_rate": 0.65,
        "rain_droplets": False,
    },
    "alpine_noon": {
        "prog_offset": 2,
        "bpm_range": (74.5, 77.5),
        "rhodes_cutoff_hz": 2420.0,
        "swing": 0.54,
        "vinyl_level": 0.015,
        "creek_level": 1.08,
        "birds": True,
        "bird_rate": 1.25,
        "rain_droplets": False,
    },
    "autumn_valley": {
        "prog_offset": 5,
        "bpm_range": (71.0, 74.0),
        "rhodes_cutoff_hz": 2320.0,
        "swing": 0.57,
        "vinyl_level": 0.021,
        "creek_level": 0.98,
        "birds": True,
        "bird_rate": 0.85,
        "rain_droplets": False,
    },
    "snowy_dusk": {
        "prog_offset": 1,
        "bpm_range": (68.0, 70.5),
        "rhodes_cutoff_hz": 2080.0,
        "swing": 0.56,
        "vinyl_level": 0.022,
        "creek_level": 0.82,
        "birds": False,
        "bird_rate": 0.0,
        "rain_droplets": False,
    },
    "starlight_night": {
        "prog_offset": 6,
        "bpm_range": (68.0, 70.5),
        "rhodes_cutoff_hz": 2120.0,
        "swing": 0.56,
        "vinyl_level": 0.020,
        "creek_level": 0.86,
        "birds": False,
        "bird_rate": 0.0,
        "rain_droplets": False,
    },
    "emerald_lake": {
        "prog_offset": 1,
        "bpm_range": (72.0, 75.0),
        "rhodes_cutoff_hz": 2380.0,
        "swing": 0.55,
        "vinyl_level": 0.016,
        "creek_level": 1.12,
        "birds": True,
        "bird_rate": 1.05,
        "rain_droplets": False,
    },
    "rainy_cozy": {
        "prog_offset": 4,
        "bpm_range": (69.5, 72.5),
        "rhodes_cutoff_hz": 2120.0,
        "swing": 0.57,
        "vinyl_level": 0.023,
        "creek_level": 1.10,
        "birds": True,
        "bird_rate": 0.45,
        "rain_droplets": True,
    },
    "spring_meadow": {
        "prog_offset": 7,
        "bpm_range": (75.0, 78.0),
        "rhodes_cutoff_hz": 2440.0,
        "swing": 0.54,
        "vinyl_level": 0.016,
        "creek_level": 1.05,
        "birds": True,
        "bird_rate": 1.35,
        "rain_droplets": False,
    },
}


# ---------------------------------------------------------------------------
# Low-Level DSP Utilities
# ---------------------------------------------------------------------------


def _deterministic_seed(seed: int, mood: str) -> int:
    digest = hashlib.sha256(f"{int(seed)}::{mood}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF


def _resolve_mood_profile(mood: str) -> tuple[str, dict[str, Any]]:
    norm = (mood or "golden_hour").strip().lower().replace(" ", "_").replace("-", "_")
    if norm in MOOD_PROFILES:
        return norm, MOOD_PROFILES[norm]
    keys = list(MOOD_PROFILES.keys())
    idx = int.from_bytes(hashlib.md5(norm.encode("utf-8")).digest()[:4], "little") % len(keys)
    fallback_key = keys[idx]
    return fallback_key, MOOD_PROFILES[fallback_key]


def _butter_lowpass(data: np.ndarray, cutoff_hz: float, order: int = 4, sr: int = SAMPLE_RATE) -> np.ndarray:
    nyq = 0.5 * sr
    wn = min(0.98, max(1e-4, cutoff_hz / nyq))
    sos = signal.butter(order, wn, btype="low", output="sos")
    return signal.sosfilt(sos, data, axis=0)


def _butter_bandpass(
    data: np.ndarray,
    low_hz: float,
    high_hz: float,
    order: int = 3,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    nyq = 0.5 * sr
    lo = min(0.95, max(1e-4, low_hz / nyq))
    hi = min(0.98, max(lo + 1e-3, high_hz / nyq))
    sos = signal.butter(order, [lo, hi], btype="band", output="sos")
    return signal.sosfilt(sos, data, axis=0)


def _butter_highpass(data: np.ndarray, cutoff_hz: float, order: int = 2, sr: int = SAMPLE_RATE) -> np.ndarray:
    nyq = 0.5 * sr
    wn = min(0.95, max(1e-4, cutoff_hz / nyq))
    sos = signal.butter(order, wn, btype="high", output="sos")
    return signal.sosfilt(sos, data, axis=0)


def _unit_rms(sig: np.ndarray) -> np.ndarray:
    """Normalize a 1D or 2D zero-mean signal to unit RMS safely."""
    rms = float(np.sqrt(np.mean(sig ** 2)))
    if rms < 1e-12:
        return sig
    return sig / rms


def _pan_stereo_const_power(mono: np.ndarray, pan: np.ndarray | float) -> np.ndarray:
    """Constant-power stereo panner (`pan` in [-1.0, +1.0], 0.0 = center)."""
    angle = (np.clip(pan, -1.0, 1.0) + 1.0) * (0.25 * np.pi)
    gain_l = np.cos(angle)
    gain_r = np.sin(angle)
    out = np.empty((mono.shape[0], 2), dtype=np.float64)
    out[:, 0] = mono * gain_l
    out[:, 1] = mono * gain_r
    return out


def _add_slice_stereo(target: np.ndarray, clip: np.ndarray, start_idx: int) -> None:
    """Safely add a stereo clip into `target` starting at `start_idx`."""
    n_total = target.shape[0]
    if start_idx >= n_total:
        return
    src_start = 0
    if start_idx < 0:
        src_start = -start_idx
        start_idx = 0
    avail = min(clip.shape[0] - src_start, n_total - start_idx)
    if avail <= 0:
        return
    target[start_idx : start_idx + avail] += clip[src_start : src_start + avail]


def _add_slice_mono(target: np.ndarray, clip: np.ndarray, start_idx: int) -> None:
    """Safely add a 1D mono clip into `target` starting at `start_idx`."""
    n_total = target.shape[0]
    if start_idx >= n_total:
        return
    src_start = 0
    if start_idx < 0:
        src_start = -start_idx
        start_idx = 0
    avail = min(clip.shape[0] - src_start, n_total - start_idx)
    if avail <= 0:
        return
    target[start_idx : start_idx + avail] += clip[src_start : src_start + avail]


def _build_sidechain_envelope(
    n_samples: int,
    kick_times: list[float],
    depth: float = 0.22,
    release_sec: float = 0.11,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Smooth lofi kick sidechain ducking curve."""
    duck = np.ones(n_samples, dtype=np.float64)
    duck_len = max(32, int(round(release_sec * sr)))
    td = np.arange(duck_len, dtype=np.float64) / sr
    dip_curve = 1.0 - depth * (np.sin(np.pi * np.minimum(1.0, td / release_sec)) ** 1.35)
    for kt in kick_times:
        i0 = int(round(kt * sr))
        if 0 <= i0 < n_samples:
            avail = min(duck_len, n_samples - i0)
            duck[i0 : i0 + avail] = np.minimum(duck[i0 : i0 + avail], dip_curve[:avail])
    return duck


def _apply_warm_cabin_reverb(stereo: np.ndarray, wet: float = 0.18, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Warm multi-tap stereo wooden-cabin ambience low-passed at 1.9 kHz."""
    n = stereo.shape[0]
    taps = [
        (0.037, 0.34, True),
        (0.061, 0.28, False),
        (0.097, 0.22, True),
        (0.149, 0.16, False),
        (0.223, 0.11, True),
        (0.317, 0.07, False),
    ]
    rev = np.zeros_like(stereo)
    for delay_sec, gain, swap_lr in taps:
        d = int(round(delay_sec * sr))
        if d >= n:
            continue
        src = stereo[: n - d, ::-1] if swap_lr else stereo[: n - d]
        rev[d:] += gain * src
    rev = _butter_lowpass(rev, 1900.0, order=3, sr=sr)
    rev = _butter_highpass(rev, 130.0, order=2, sr=sr)
    return stereo + wet * rev


# ---------------------------------------------------------------------------
# Layer 1: Cozy Lofi Music (~70% Energy)
# ---------------------------------------------------------------------------


def _synth_rhodes_note(
    freq_hz: float,
    dur_sec: float,
    velocity: float,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a single warm Fender Rhodes / felt electric piano note."""
    n = max(64, int(round(dur_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr

    detune = 2.0 ** (rng.uniform(-2.2, 2.2) / 1200.0)
    f = freq_hz * detune
    two_pi_f = 2.0 * np.pi * f

    # Classic Rhodes tine FM warmth on initial strike, melting into warm fundamental
    fm_mod = (0.20 * velocity) * np.exp(-t * 7.5) * np.sin(2.0 * two_pi_f * t)
    tone = np.sin(two_pi_f * t + fm_mod)
    tone += 0.19 * np.exp(-t * 1.9) * np.sin(2.0 * two_pi_f * t + 0.3)
    tone += 0.055 * np.exp(-t * 3.6) * np.sin(3.0 * two_pi_f * t + 0.7)

    # Soft felt bell / tine transient (kept below 3.4 kHz for warmth)
    bell_mult = 4.0 if (4.0 * f) < 3400.0 else 2.5
    tone += (0.042 * velocity) * np.exp(-t * 21.0) * np.sin(bell_mult * two_pi_f * t)

    env = 0.72 * np.exp(-t * 0.62) + 0.28 * np.exp(-t * 2.4)
    atk_n = min(n // 3, max(16, int(round(0.014 * sr))))
    env[:atk_n] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / atk_n))
    rel_n = min(n // 2, max(32, int(round(0.085 * sr))))
    env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(rel_n) / rel_n))

    return velocity * env * tone


def _render_rhodes_chords(
    n_samples: int,
    chords: list[tuple[str, int, int, list[int]]],
    beat_sec: float,
    cutoff_hz: float,
    kick_times: list[float],
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render rolled Fender Rhodes chords with slow stereo tremolo, chorus & 2.4 kHz LP."""
    stereo = np.zeros((n_samples, 2), dtype=np.float64)
    bar_sec = 4.0 * beat_sec
    total_sec = n_samples / sr
    n_bars = int(math.ceil(total_sec / bar_sec)) + 1

    for bar_idx in range(n_bars):
        _, _, _, voicing = chords[bar_idx % len(chords)]
        bar_start = bar_idx * bar_sec
        if bar_start >= total_sec:
            break

        voice_norm = 1.0 / math.sqrt(max(1, len(voicing)))
        strum_step = rng.uniform(0.018, 0.028)
        do_ghost = (bar_idx % 2 == 1) or (rng.random() < 0.45)
        main_dur = (3.55 * beat_sec) if do_ghost else (4.10 * beat_sec)

        for v_i, midi_note in enumerate(voicing):
            note_t0 = bar_start + v_i * strum_step + rng.uniform(-0.004, 0.004)
            vel = voice_norm * rng.uniform(0.78, 0.95) * (0.95 if v_i == len(voicing) - 1 else 0.86)
            mono_note = _synth_rhodes_note(midi_to_hz(midi_note), main_dur, vel, rng, sr=sr)
            pan = -0.20 + 0.40 * (v_i / max(1, len(voicing) - 1))
            _add_slice_stereo(stereo, _pan_stereo_const_power(mono_note, pan), int(round(note_t0 * sr)))

        if do_ghost:
            ghost_t0 = bar_start + 3.52 * beat_sec
            ghost_dur = 0.60 * beat_sec
            for v_i, midi_note in enumerate(voicing[1:]):
                mono_note = _synth_rhodes_note(
                    midi_to_hz(midi_note),
                    ghost_dur,
                    voice_norm * rng.uniform(0.32, 0.42),
                    rng,
                    sr=sr,
                )
                pan = -0.14 + 0.28 * (v_i / max(1, len(voicing) - 2))
                _add_slice_stereo(
                    stereo,
                    _pan_stereo_const_power(mono_note, pan),
                    int(round((ghost_t0 + v_i * 0.012) * sr)),
                )

    t = np.arange(n_samples, dtype=np.float64) / sr

    # Warm stereo chorus + analog tape wow/flutter modulation (~11 ms modulated delay)
    base_delay = 0.011 * sr
    mod_depth = 0.0022 * sr
    lfo_l = base_delay + mod_depth * np.sin(2.0 * np.pi * 0.58 * t)
    lfo_r = base_delay + mod_depth * np.cos(2.0 * np.pi * 0.63 * t + 0.9)
    idx_base = np.arange(n_samples, dtype=np.float64)

    chorus = np.zeros_like(stereo)
    for ch, delay_samp in enumerate((lfo_l, lfo_r)):
        read_pos = np.clip(idx_base - delay_samp, 0.0, n_samples - 1.001)
        i0 = read_pos.astype(np.int64)
        frac = read_pos - i0
        chorus[:, ch] = (1.0 - frac) * stereo[i0, ch] + frac * stereo[i0 + 1, ch]

    stereo = 0.74 * stereo + 0.34 * chorus

    # Suitcase Rhodes slow stereo tremolo panner (~2.05 Hz)
    trem = 0.21 * np.sin(2.0 * np.pi * 2.05 * t)
    stereo[:, 0] *= 1.0 + trem
    stereo[:, 1] *= 1.0 - trem

    # Subtle lofi sidechain breathing with the boom-bap kick
    duck = _build_sidechain_envelope(n_samples, kick_times, depth=0.16, release_sec=0.095, sr=sr)
    stereo *= duck[:, None]

    # Warm 2.4 kHz low-pass filter
    stereo = _butter_lowpass(stereo, min(2440.0, cutoff_hz), order=3, sr=sr)
    stereo = _butter_highpass(stereo, 105.0, order=2, sr=sr)
    return stereo


def _synth_bass_note(freq_hz: float, dur_sec: float, velocity: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Warm round upright/sub bass note with soft pluck & warm saturation."""
    n = max(64, int(round(dur_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    two_pi_f = 2.0 * np.pi * freq_hz

    raw = (
        np.sin(two_pi_f * t)
        + 0.30 * np.exp(-t * 2.4) * np.sin(2.0 * two_pi_f * t + 0.2)
        + 0.09 * np.exp(-t * 4.5) * np.sin(3.0 * two_pi_f * t)
    )
    tone = np.tanh(1.30 * raw) / np.tanh(1.30)

    env = 0.68 * np.exp(-t * 1.15) + 0.32 * np.exp(-t * 4.2)
    atk_n = min(n // 3, max(24, int(round(0.020 * sr))))
    env[:atk_n] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / atk_n))
    rel_n = min(n // 3, max(32, int(round(0.055 * sr))))
    env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(rel_n) / rel_n))
    return velocity * env * tone


def _render_upright_bass(
    n_samples: int,
    chords: list[tuple[str, int, int, list[int]]],
    beat_sec: float,
    swing: float,
    kick_times: list[float],
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render root-fifth upright/sub bass groove locked to the boom-bap kick."""
    mono = np.zeros(n_samples, dtype=np.float64)
    bar_sec = 4.0 * beat_sec
    total_sec = n_samples / sr
    n_bars = int(math.ceil(total_sec / bar_sec)) + 1
    off_beat = swing * beat_sec

    for bar_idx in range(n_bars):
        _, root_midi, fifth_midi, _ = chords[bar_idx % len(chords)]
        bar_t0 = bar_idx * bar_sec
        if bar_t0 >= total_sec:
            break

        n1 = _synth_bass_note(midi_to_hz(root_midi), 2.35 * beat_sec, rng.uniform(0.86, 0.96), sr=sr)
        _add_slice_mono(mono, n1, int(round(bar_t0 * sr)))

        t_pickup = bar_t0 + 2.0 * beat_sec + off_beat
        n2 = _synth_bass_note(midi_to_hz(root_midi), 0.55 * beat_sec, rng.uniform(0.52, 0.64), sr=sr)
        _add_slice_mono(mono, n2, int(round(t_pickup * sr)))

        t_fifth = bar_t0 + 3.0 * beat_sec + (0.0 if bar_idx % 2 == 0 else off_beat * 0.98)
        dur_fifth = (bar_t0 + bar_sec - t_fifth) + 0.03
        n3 = _synth_bass_note(midi_to_hz(fifth_midi), max(0.3, dur_fifth), rng.uniform(0.68, 0.80), sr=sr)
        _add_slice_mono(mono, n3, int(round(t_fifth * sr)))

    mono = _butter_lowpass(mono, 260.0, order=3, sr=sr)
    mono = _butter_highpass(mono, 32.0, order=2, sr=sr)
    mono *= _build_sidechain_envelope(n_samples, kick_times, depth=0.25, release_sec=0.11, sr=sr)
    return _pan_stereo_const_power(mono, 0.0)


def _synth_nylon_guitar_note(
    freq_hz: float,
    dur_sec: float,
    velocity: float,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Delicate fingerpicked nylon/acoustic guitar pluck."""
    n = max(64, int(round(dur_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    detune = 2.0 ** (rng.uniform(-1.8, 1.8) / 1200.0)
    f = freq_hz * detune

    pluck = np.zeros(n, dtype=np.float64)
    for h in range(1, 6):
        fh = h * f
        if fh > 3600.0:
            break
        amp = (1.0 / (h ** 1.65)) * (0.85 if h % 2 == 0 else 1.0)
        decay_rate = 1.7 + 1.15 * h
        pluck += amp * np.exp(-t * decay_rate) * np.sin(2.0 * np.pi * fh * t + 0.15 * h)

    body = 0.16 * np.exp(-t * 55.0) * np.sin(2.0 * np.pi * 310.0 * t)
    out = pluck + body

    atk_n = min(n // 4, max(16, int(round(0.0055 * sr))))
    env = np.ones(n, dtype=np.float64)
    env[:atk_n] = 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / atk_n))
    rel_n = min(n // 3, max(32, int(round(0.05 * sr))))
    env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(rel_n) / rel_n))
    return velocity * env * out


def _render_nylon_melody(
    n_samples: int,
    progression: dict[str, Any],
    beat_sec: float,
    swing: float,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render sparse emotional nylon fingerpicked counter-melody with warm tape delay echo."""
    dry = np.zeros((n_samples, 2), dtype=np.float64)
    chords = progression["chords"]
    scale = progression["melody_scale"]
    bar_sec = 4.0 * beat_sec
    total_sec = n_samples / sr
    n_bars = int(math.ceil(total_sec / bar_sec)) + 1

    phrase_templates = [
        [(0.5 * swing * 2.0, 1.2), (1.5 + 0.06, 1.3), (2.5 + 0.05, 1.6)],
        [(1.0, 1.1), (2.0 + swing, 0.9), (3.0, 1.5)],
        [(0.04, 1.6), (2.5 + 0.05, 1.4)],
        [(1.5 + 0.05, 1.2), (3.0, 0.8), (3.0 + swing, 1.3)],
    ]

    prev_scale_idx = len(scale) // 2
    for bar_idx in range(n_bars):
        bar_t0 = bar_idx * bar_sec
        if bar_t0 >= total_sec:
            break
        if bar_idx % 4 == 3 and rng.random() < 0.50:
            continue

        _, _, _, voicing = chords[bar_idx % len(chords)]
        chord_pcs = {m % 12 for m in voicing}
        template = phrase_templates[(bar_idx + int(rng.integers(0, 2))) % len(phrase_templates)]

        for slot_i, (beat_offset, dur_beats) in enumerate(template):
            t_note = bar_t0 + beat_offset * beat_sec + rng.uniform(-0.008, 0.010)
            if t_note >= total_sec - 0.15:
                continue

            step = int(rng.choice([-2, -1, -1, 0, 1, 1, 2]))
            cand_idx = int(np.clip(prev_scale_idx + step, 0, len(scale) - 1))
            if slot_i == len(template) - 1 and (scale[cand_idx] % 12) not in chord_pcs:
                for delta in (1, -1, 2, -2):
                    alt = cand_idx + delta
                    if 0 <= alt < len(scale) and (scale[alt] % 12) in chord_pcs:
                        cand_idx = alt
                        break
            prev_scale_idx = cand_idx
            midi_note = scale[cand_idx]

            vel = rng.uniform(0.62, 0.85)
            note = _synth_nylon_guitar_note(midi_to_hz(midi_note), dur_beats * beat_sec, vel, rng, sr=sr)
            pan = rng.uniform(-0.26, 0.26)
            _add_slice_stereo(dry, _pan_stereo_const_power(note, pan), int(round(t_note * sr)))

    dry = _butter_lowpass(dry, 2750.0, order=3, sr=sr)

    # Warm stereo ping-pong tape delay echo (dotted-8th delay, progressive tape low-pass)
    delay_sec = 0.75 * beat_sec
    echo_bus = np.zeros_like(dry)
    for tap_idx, (fb_gain, lp_hz) in enumerate([(0.42, 1850.0), (0.24, 1450.0), (0.12, 1150.0)]):
        d_samp = int(round((tap_idx + 1) * delay_sec * sr))
        if d_samp >= n_samples:
            break
        tap_filtered = _butter_lowpass(dry, lp_hz, order=2, sr=sr)
        routed = tap_filtered[: n_samples - d_samp, ::-1] if (tap_idx % 2 == 0) else tap_filtered[: n_samples - d_samp]
        echo_bus[d_samp:] += fb_gain * routed

    return dry + echo_bus


def _render_drums_and_vinyl(
    n_samples: int,
    beat_sec: float,
    swing: float,
    vinyl_level: float,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, list[float]]:
    """Render dusty lofi boom-bap drum groove + gentle 4.2 kHz LP vinyl warmth (fast bus-filtered)."""
    kick_mono = np.zeros(n_samples, dtype=np.float64)
    snare_wood_mono = np.zeros(n_samples, dtype=np.float64)
    snare_wire_mono = np.zeros(n_samples, dtype=np.float64)
    shaker_mono = np.zeros(n_samples, dtype=np.float64)

    total_sec = n_samples / sr
    bar_sec = 4.0 * beat_sec
    n_bars = int(math.ceil(total_sec / bar_sec)) + 1
    kick_times: list[float] = []

    # Precompute reusable envelope shapes for fast per-hit stamping
    n_k = int(round(0.28 * sr))
    tk = np.arange(n_k, dtype=np.float64) / sr
    k_atk = max(12, int(round(0.004 * sr)))
    k_env = np.exp(-tk * 10.5)
    k_env[:k_atk] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(k_atk) / k_atk))
    k_beater = 0.22 * np.exp(-tk * 75.0) * np.sin(2.0 * np.pi * 155.0 * tk)

    n_s = int(round(0.18 * sr))
    ts = np.arange(n_s, dtype=np.float64) / sr
    s_atk_n = max(10, int(round(0.003 * sr)))
    s_atk = np.ones(n_s, dtype=np.float64)
    s_atk[:s_atk_n] = 0.5 * (1.0 - np.cos(np.pi * np.arange(s_atk_n) / s_atk_n))
    s_wire_env = s_atk * np.exp(-ts * 30.0)

    n_sh_closed = int(round(0.065 * sr))
    t_sh_c = np.arange(n_sh_closed, dtype=np.float64) / sr
    sh_atk_n = max(16, int(round(0.008 * sr)))
    sh_env_closed = np.exp(-t_sh_c * 48.0)
    sh_env_closed[:sh_atk_n] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(sh_atk_n) / sh_atk_n))

    n_sh_open = int(round(0.11 * sr))
    t_sh_o = np.arange(n_sh_open, dtype=np.float64) / sr
    sh_env_open = np.exp(-t_sh_o * 28.0)
    sh_env_open[:sh_atk_n] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(sh_atk_n) / sh_atk_n))

    for bar_idx in range(n_bars):
        bar_t0 = bar_idx * bar_sec
        if bar_t0 >= total_sec:
            break

        # Boom-bap ~58 Hz punchy kick slots
        k_slots = [(0.0, 0.96), (2.0 + swing, 0.80)]
        if bar_idx % 2 == 1:
            k_slots.append((1.0 + swing, 0.44))
            k_slots.append((3.0 + swing, 0.52))
        elif rng.random() < 0.5:
            k_slots.append((3.0 + swing, 0.48))

        for b_off, vel in k_slots:
            kt = bar_t0 + b_off * beat_sec + rng.uniform(-0.003, 0.004)
            if 0.0 <= kt < total_sec:
                kick_times.append(kt)
                f_end = rng.uniform(56.8, 59.2)
                f_inst = f_end + 68.0 * np.exp(-tk * 42.0)
                ph = 2.0 * np.pi * np.cumsum(f_inst) / sr
                body = np.sin(ph) + 0.16 * np.sin(2.0 * ph) * np.exp(-tk * 20.0)
                hit = (vel * rng.uniform(0.95, 1.04)) * np.tanh(1.38 * k_env * (body + k_beater))
                _add_slice_mono(kick_mono, hit, int(round(kt * sr)))

        # Warm wooden rimshot/snare on Beats 2 & 4 (+11 ms Dilla pocket)
        for s_beat in (1.0, 3.0):
            st = bar_t0 + s_beat * beat_sec + 0.011 + rng.uniform(-0.004, 0.005)
            if 0.0 <= st < total_sec:
                vel_s = rng.uniform(0.80, 0.94)
                f1 = rng.uniform(184.0, 192.0)
                f2 = rng.uniform(332.0, 346.0)
                f3 = rng.uniform(515.0, 535.0)
                wood = s_atk * (
                    0.62 * np.exp(-ts * 36.0) * np.sin(2.0 * np.pi * f1 * ts)
                    + 0.44 * np.exp(-ts * 52.0) * np.sin(2.0 * np.pi * f2 * ts + 0.4)
                    + 0.25 * np.exp(-ts * 72.0) * np.sin(2.0 * np.pi * f3 * ts + 0.9)
                )
                i_s = int(round(st * sr))
                _add_slice_mono(snare_wood_mono, vel_s * wood, i_s)
                _add_slice_mono(snare_wire_mono, (0.45 * vel_s) * s_wire_env * rng.standard_normal(n_s), i_s)

        # Swung soft brushed shaker/hat
        for beat_i in range(4):
            ht_down = bar_t0 + beat_i * beat_sec + rng.uniform(-0.003, 0.004)
            if 0.0 <= ht_down < total_sec:
                g_c = rng.uniform(0.22, 0.30) * sh_env_closed * rng.standard_normal(n_sh_closed)
                _add_slice_mono(shaker_mono, g_c, int(round(ht_down * sr)))

            ht_up = bar_t0 + (beat_i + swing) * beat_sec + rng.uniform(-0.004, 0.005)
            if 0.0 <= ht_up < total_sec:
                is_open = beat_i in (1, 3)
                env_u = sh_env_open if is_open else sh_env_closed
                g_u = rng.uniform(0.32, 0.42) * env_u * rng.standard_normal(env_u.shape[0])
                _add_slice_mono(shaker_mono, g_u, int(round(ht_up * sr)))

    # Filter each drum bus once (fast & numerically clean)
    kick_mono = _butter_lowpass(kick_mono, 230.0, order=3, sr=sr)
    snare_wire_mono = _butter_bandpass(snare_wire_mono, 580.0, 2350.0, order=3, sr=sr)
    snare_mono = _butter_lowpass(snare_wood_mono + snare_wire_mono, 2500.0, order=3, sr=sr)
    shaker_mono = _butter_bandpass(shaker_mono, 1300.0, 3650.0, order=3, sr=sr)
    shaker_mono = _butter_lowpass(shaker_mono, 3750.0, order=3, sr=sr)

    drums = (
        _pan_stereo_const_power(kick_mono, 0.0)
        + _pan_stereo_const_power(snare_mono, -0.05)
        + _pan_stereo_const_power(shaker_mono, 0.18)
    )

    # Gentle warm vinyl crackle/warmth (low-passed at 4.2 kHz so HF >= 6 kHz stays < 4.0%)
    vinyl = np.zeros((n_samples, 2), dtype=np.float64)
    n_ticks = max(4, int(round(total_sec * 6.5)))
    tick_positions = rng.integers(0, max(1, n_samples - 200), size=n_ticks)
    tick_len = int(round(0.0028 * sr))
    t_tick = np.arange(tick_len, dtype=np.float64) / sr
    base_pulse = np.exp(-t_tick * 1300.0) * np.sin(2.0 * np.pi * 1750.0 * t_tick)

    for pos in tick_positions:
        amp = vinyl_level * rng.uniform(0.20, 0.80)
        pan = rng.uniform(-0.45, 0.45)
        _add_slice_stereo(vinyl, _pan_stereo_const_power(amp * base_pulse, pan), int(pos))

    floor_l = _unit_rms(_butter_bandpass(rng.standard_normal(n_samples), 280.0, 2100.0, order=2, sr=sr))
    floor_r = _unit_rms(_butter_bandpass(rng.standard_normal(n_samples), 280.0, 2100.0, order=2, sr=sr))
    vinyl[:, 0] += (0.14 * vinyl_level) * floor_l
    vinyl[:, 1] += (0.14 * vinyl_level) * floor_r
    vinyl = _butter_lowpass(vinyl, 4200.0, order=4, sr=sr)

    return drums + vinyl, kick_times


# ---------------------------------------------------------------------------
# Layer 2: Spatialized Steam Train & Alpine Nature Foley (~30% Energy)
# ---------------------------------------------------------------------------


def _compute_train_trajectory(
    n_samples: int,
    duration_sec: float,
    train_enter_norm: float,
    train_exit_norm: float,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized progress `p`, smooth distance envelope, and stereo pan [-0.5, +0.5]."""
    u = (np.arange(n_samples, dtype=np.float64) / sr) / max(1e-3, duration_sec)
    span = max(0.05, float(train_exit_norm) - float(train_enter_norm))
    p = (u - float(train_enter_norm)) / span

    # Stereo pan moves smoothly from left (-0.5) -> center (0.0) -> right (+0.5)
    pan = -0.5 + 1.0 * np.clip(p, 0.0, 1.0)

    # Smooth distance approach & departure envelope across [train_enter_norm, train_exit_norm]
    pre_margin = 0.06
    post_margin = 0.06
    env = np.zeros(n_samples, dtype=np.float64)
    p_ext = (u - (float(train_enter_norm) - pre_margin)) / (span + pre_margin + post_margin)
    active = (p_ext > 0.0) & (p_ext < 1.0)
    env[active] = np.sin(np.pi * p_ext[active]) ** 1.10
    return p, env, pan


def _render_steam_train_foley(
    n_samples: int,
    duration_sec: float,
    train_enter_norm: float,
    train_exit_norm: float,
    chuff_rate_hz: float,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render wheel-synced 4-beat steam chuff-chuff + piston hiss + rail-joint clickety-clack."""
    p, dist_env, pan_curve = _compute_train_trajectory(
        n_samples, duration_sec, train_enter_norm, train_exit_norm, sr=sr
    )

    # Unit-RMS normalized warm smokestack resonance bands (ZERO broadband white noise!)
    raw_a = rng.standard_normal(n_samples)
    raw_b = rng.standard_normal(n_samples)
    stack_low = _unit_rms(_butter_bandpass(raw_a, 95.0, 280.0, order=3, sr=sr))
    stack_mid = _unit_rms(_butter_bandpass(raw_a, 290.0, 1180.0, order=3, sr=sr))
    piston_hiss = _unit_rms(_butter_lowpass(_butter_bandpass(raw_b, 1150.0, 2600.0, order=3, sr=sr), 2700.0, order=3, sr=sr))

    chuff_env_low = np.zeros(n_samples, dtype=np.float64)
    chuff_env_mid = np.zeros(n_samples, dtype=np.float64)
    hiss_env = np.zeros(n_samples, dtype=np.float64)
    boiler_thump = np.zeros(n_samples, dtype=np.float64)

    # 4-beat locomotive cylinder accent pattern: CHUFF - chuff - chuff - chuff
    beat_accents = [1.00, 0.66, 0.82, 0.69]
    puff_dur = min(0.18, 0.56 / chuff_rate_hz)
    n_puff = max(64, int(round(puff_dur * sr)))
    tp = np.arange(n_puff, dtype=np.float64) / sr

    atk_n = max(16, int(round(0.012 * sr)))
    puff_shape = np.exp(-tp / (0.29 * puff_dur))
    puff_shape[:atk_n] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / atk_n))
    puff_shape[-atk_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(atk_n) / atk_n))

    hiss_shape = np.exp(-tp / (0.37 * puff_dur))
    hiss_atk = max(20, int(round(0.018 * sr)))
    hiss_shape[:hiss_atk] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(hiss_atk) / hiss_atk))

    chest_wave = 0.24 * puff_shape * np.sin(2.0 * np.pi * 74.0 * tp)

    t_cursor = 0.02
    step_idx = 0
    chuff_times: list[float] = []
    while t_cursor < duration_sec:
        chuff_times.append(t_cursor)
        accent = beat_accents[step_idx % 4] * rng.uniform(0.93, 1.06)
        i0 = int(round(t_cursor * sr))
        _add_slice_mono(chuff_env_low, accent * puff_shape, i0)
        _add_slice_mono(chuff_env_mid, (accent ** 0.9) * puff_shape, i0)
        _add_slice_mono(hiss_env, (0.45 * accent) * hiss_shape, i0)
        _add_slice_mono(boiler_thump, accent * chest_wave, i0)

        rate_mod = chuff_rate_hz * (1.0 + 0.015 * math.sin(0.35 * t_cursor))
        t_cursor += (1.0 / rate_mod) + rng.uniform(-0.0025, 0.0025)
        step_idx += 1

    steam_mono = (
        0.26 * chuff_env_low * stack_low
        + 0.22 * chuff_env_mid * stack_mid
        + 0.075 * hiss_env * piston_hiss
        + boiler_thump
    )

    # Rhythmic Rail-Joint Clickety-Clack (`da-dum ... da-dum`) layered beneath steam chuff
    rail_mono = np.zeros(n_samples, dtype=np.float64)
    n_clack = int(round(0.048 * sr))
    tc = np.arange(n_clack, dtype=np.float64) / sr
    clack_atk = max(8, int(round(0.0028 * sr)))
    w_atk = np.ones(n_clack, dtype=np.float64)
    w_atk[:clack_atk] = 0.5 * (1.0 - np.cos(np.pi * np.arange(clack_atk) / clack_atk))

    da_pulse = w_atk * (
        0.52 * np.exp(-tc * 95.0) * np.sin(2.0 * np.pi * 112.0 * tc)
        + 0.40 * np.exp(-tc * 130.0) * np.sin(2.0 * np.pi * 340.0 * tc)
        + 0.26 * np.exp(-tc * 175.0) * np.sin(2.0 * np.pi * 760.0 * tc)
        + 0.12 * np.exp(-tc * 220.0) * np.sin(2.0 * np.pi * 1320.0 * tc)
    )
    dum_pulse = w_atk * (
        0.58 * np.exp(-tc * 90.0) * np.sin(2.0 * np.pi * 96.0 * tc)
        + 0.38 * np.exp(-tc * 125.0) * np.sin(2.0 * np.pi * 295.0 * tc)
        + 0.22 * np.exp(-tc * 170.0) * np.sin(2.0 * np.pi * 670.0 * tc)
        + 0.10 * np.exp(-tc * 215.0) * np.sin(2.0 * np.pi * 1180.0 * tc)
    )

    wheelbase_gap = 0.095
    carriage_gap = 0.31
    for idx_c in range(0, len(chuff_times), 4):
        t_joint = chuff_times[idx_c] + 0.03
        gain_j = rng.uniform(0.30, 0.38)
        _add_slice_mono(rail_mono, gain_j * da_pulse, int(round(t_joint * sr)))
        _add_slice_mono(rail_mono, (0.88 * gain_j) * dum_pulse, int(round((t_joint + wheelbase_gap) * sr)))
        t_rear = t_joint + carriage_gap
        _add_slice_mono(rail_mono, (0.66 * gain_j) * da_pulse, int(round(t_rear * sr)))
        _add_slice_mono(rail_mono, (0.58 * gain_j) * dum_pulse, int(round((t_rear + wheelbase_gap) * sr)))

    t_full = np.arange(n_samples, dtype=np.float64) / sr
    roll_hum = 0.035 * (
        np.sin(2.0 * np.pi * 108.0 * t_full) + 0.5 * np.sin(2.0 * np.pi * 162.0 * t_full + 0.5)
    )
    rail_mono = _butter_lowpass(rail_mono + roll_hum, 2200.0, order=3, sr=sr)

    combined_mono = (steam_mono + 0.68 * rail_mono) * dist_env
    near_sig = _butter_lowpass(combined_mono, 2600.0, order=3, sr=sr)
    far_sig = _butter_lowpass(combined_mono, 1150.0, order=2, sr=sr)
    sculpted_mono = dist_env * near_sig + (1.0 - dist_env) * far_sig
    # Gentle foley tape rounding gives warm chesty steam puffs without spiky outliers
    sculpted_mono = 0.22 * np.tanh(sculpted_mono / 0.22)

    return _pan_stereo_const_power(sculpted_mono, pan_curve), p, pan_curve


def _synth_steam_whistle_call(
    whistle_midi: list[int],
    dur_sec: float,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Warm 3-note brass steam chime chord with gentle steam pressure scoop & vibrato."""
    n = max(128, int(round(dur_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr

    scoop_cents = -22.0 * np.exp(-t * 24.0) + 3.2 * np.sin(2.0 * np.pi * 5.1 * t) * (1.0 - np.exp(-t * 4.0))
    pitch_mult = 2.0 ** (scoop_cents / 1200.0)

    chord_sig = np.zeros(n, dtype=np.float64)
    detunes = [-2.8, 0.0, 3.4]
    voice_weights = [1.0, 0.78, 0.68]

    for midi_n, det_c, weight in zip(whistle_midi, detunes, voice_weights):
        f_base = midi_to_hz(midi_n) * (2.0 ** (det_c / 1200.0))
        phase = 2.0 * np.pi * np.cumsum(f_base * pitch_mult) / sr
        voice = (
            np.sin(phase)
            + 0.28 * np.sin(2.0 * phase + 0.3)
            + 0.10 * np.sin(3.0 * phase + 0.8)
        )
        chord_sig += weight * voice

    chord_sig /= sum(voice_weights)

    breath = _unit_rms(_butter_bandpass(rng.standard_normal(n), 750.0, 1550.0, order=3, sr=sr))
    raw = 0.90 * chord_sig + 0.045 * breath

    atk_n = min(n // 3, max(32, int(round(0.16 * sr))))
    rel_n = min(n // 2, max(64, int(round(0.32 * sr))))
    env = np.ones(n, dtype=np.float64)
    env[:atk_n] = 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / atk_n))
    env *= 0.88 + 0.12 * np.sin(np.pi * np.arange(n) / n)
    env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(rel_n) / rel_n))

    return _butter_lowpass(env * raw, 2150.0, order=3, sr=sr)


def _render_steam_whistle(
    n_samples: int,
    duration_sec: float,
    train_enter_norm: float,
    train_exit_norm: float,
    whistle_midi: list[int],
    has_whistle: bool,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, list[float]]:
    """Render distant nostalgic steam whistle with multi-tap Alpine canyon reverb echo."""
    stereo = np.zeros((n_samples, 2), dtype=np.float64)
    if not has_whistle or duration_sec < 2.5:
        return stereo, []

    enter_t = float(train_enter_norm) * duration_sec
    exit_t = float(train_exit_norm) * duration_sec
    span_t = max(1.0, exit_t - enter_t)

    call_specs: list[tuple[float, float, float]] = []
    t1 = max(0.5, min(duration_sec - 2.0, enter_t + 0.36 * span_t))
    call_specs.append((t1, min(1.25, 0.25 * duration_sec), 0.36))

    if duration_sec >= 14.0 and (t1 + 1.95) < (duration_sec - 1.4):
        call_specs.append((t1 + 1.42, 0.52, 0.29))

    if duration_sec >= 40.0:
        t2 = min(duration_sec - 2.6, enter_t + 0.72 * span_t)
        if t2 > t1 + 8.0:
            call_specs.append((t2, 1.15, 0.31))

    whistle_times: list[float] = []
    canyon_taps = [
        (0.000, 1.00, 0.00, 2150.0),
        (0.245, 0.44, 0.38, 1650.0),
        (0.515, 0.27, -0.44, 1300.0),
        (0.840, 0.16, 0.50, 1020.0),
        (1.190, 0.09, -0.35, 840.0),
    ]

    for t_start, call_dur, gain in call_specs:
        whistle_times.append(round(float(t_start), 3))
        mono_call = gain * _synth_steam_whistle_call(whistle_midi, call_dur, rng, sr=sr)
        p_norm = np.clip((t_start - enter_t) / span_t, 0.0, 1.0)
        base_pan = -0.5 + 1.0 * p_norm

        for delay_s, tap_gain, pan_off, tap_lp in canyon_taps:
            tap_sig = _butter_lowpass(mono_call, tap_lp, order=2, sr=sr) if delay_s > 0 else mono_call
            tap_pan = float(np.clip(base_pan + pan_off, -0.78, 0.78))
            i0 = int(round((t_start + delay_s) * sr))
            _add_slice_stereo(stereo, _pan_stereo_const_power(tap_gain * tap_sig, tap_pan), i0)

    return stereo, whistle_times


def _render_alpine_nature_bed(
    n_samples: int,
    duration_sec: float,
    creek_level: float,
    has_waterfall: bool,
    birds_enabled: bool,
    bird_rate: float,
    rain_droplets: bool,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Render soft babbling mountain creek + optional gentle waterfall + distant Alpine birdsong.

    Uses unit-RMS calibrated LFO-modulated warm water resonance bands & a pre-built
    bank of Minnaert sinusoidal water-bubble chirps (ZERO broadband white noise!).
    """
    nature = np.zeros((n_samples, 2), dtype=np.float64)
    t = np.arange(n_samples, dtype=np.float64) / sr

    # 1. Slowly LFO-modulated warm band-passed mountain creek murmur (260-1180 Hz)
    for ch, phase_off in enumerate((0.0, 1.7)):
        src = rng.standard_normal(n_samples)
        low_brook = _unit_rms(_butter_bandpass(src, 260.0, 580.0, order=3, sr=sr))
        mid_brook = _unit_rms(_butter_bandpass(src, 620.0, 1180.0, order=3, sr=sr))
        lfo1 = 0.60 + 0.40 * np.sin(2.0 * np.pi * 0.21 * t + phase_off)
        lfo2 = 0.56 + 0.44 * np.sin(2.0 * np.pi * 0.37 * t + 2.1 * phase_off + 0.6)
        lfo3 = 0.75 + 0.25 * np.sin(2.0 * np.pi * 0.61 * t + 0.9 * phase_off)
        murmur = (0.028 * low_brook * lfo1 + 0.018 * mid_brook * lfo2) * lfo3
        nature[:, ch] += creek_level * murmur

    # 2. Precompute 24 Minnaert acoustic bubble chirp templates & stamp across stereo field
    templates: list[np.ndarray] = []
    for k in range(24):
        d_dur = 0.016 + 0.026 * (k % 6) / 5.0
        nd = max(32, int(round(d_dur * sr)))
        td = np.arange(nd, dtype=np.float64) / sr
        f_start = 440.0 + 1140.0 * (k / 23.0)
        f_curve = f_start * (1.0 + 0.34 * (td / d_dur) ** 1.3)
        ph = 2.0 * np.pi * np.cumsum(f_curve) / sr
        atk_n = max(8, int(round(0.003 * sr)))
        env_d = np.exp(-td / (0.32 * d_dur))
        env_d[:atk_n] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / atk_n))
        templates.append(env_d * np.sin(ph))

    droplet_rate = 28.0 + (16.0 if rain_droplets else 0.0) + (14.0 if has_waterfall else 0.0)
    n_drops = max(8, int(round(duration_sec * droplet_rate)))
    drop_starts = rng.integers(0, max(1, n_samples - int(0.05 * sr)), size=n_drops)
    drop_tpl_ids = rng.integers(0, len(templates), size=n_drops)
    drop_amps = creek_level * rng.uniform(0.022, 0.068, size=n_drops)
    drop_angles = (rng.uniform(-0.72, 0.72, size=n_drops) + 1.0) * (0.25 * np.pi)
    gains_l = drop_amps * np.cos(drop_angles)
    gains_r = drop_amps * np.sin(drop_angles)

    for i0, tpl_id, gl, gr in zip(drop_starts, drop_tpl_ids, gains_l, gains_r):
        tpl = templates[int(tpl_id)]
        avail = min(tpl.shape[0], n_samples - int(i0))
        if avail > 0:
            s0 = int(i0)
            nature[s0 : s0 + avail, 0] += gl * tpl[:avail]
            nature[s0 : s0 + avail, 1] += gr * tpl[:avail]

    # 3. Optional gentle distant waterfall cascade (strictly warm low-mid 150-1250 Hz)
    if has_waterfall:
        for ch, ph_w in enumerate((0.4, 2.3)):
            wf_raw = rng.standard_normal(n_samples)
            wf_body = _unit_rms(_butter_bandpass(wf_raw, 150.0, 520.0, order=3, sr=sr))
            wf_shimmer = _unit_rms(_butter_bandpass(wf_raw, 540.0, 1220.0, order=3, sr=sr))
            wf_lfo = 0.78 + 0.22 * np.sin(2.0 * np.pi * 0.14 * t + ph_w)
            wf = _butter_lowpass((0.026 * wf_body + 0.014 * wf_shimmer) * wf_lfo, 1300.0, order=3, sr=sr)
            nature[:, ch] += wf

    # 4. Occasional melodic distant Alpine birdsong (disabled during `starlight_night` or `snowy_dusk`)
    if birds_enabled and bird_rate > 0.0 and duration_sec >= 3.5:
        avg_gap = 6.0 / bird_rate
        t_bird = rng.uniform(1.0, min(2.6, 0.38 * duration_sec))
        birds_bus = np.zeros((n_samples, 2), dtype=np.float64)

        while t_bird < duration_sec - 0.9:
            n_notes = int(rng.integers(3, 6))
            pan_side = float(rng.choice([-1.0, 1.0])) * rng.uniform(0.45, 0.76)
            cursor = t_bird
            base_f = rng.uniform(2050.0, 2750.0)

            for _ in range(n_notes):
                syl_dur = rng.uniform(0.065, 0.135)
                ns = max(48, int(round(syl_dur * sr)))
                ts = np.arange(ns, dtype=np.float64) / sr

                f0 = base_f * float(rng.choice([1.0, 1.12, 1.25, 0.92, 1.18]))
                f1 = f0 * rng.uniform(0.88, 1.16)
                f_glide = f0 + (f1 - f0) * (ts / syl_dur)
                fm = 28.0 * np.sin(2.0 * np.pi * rng.uniform(22.0, 38.0) * ts)
                ph_b = 2.0 * np.pi * np.cumsum(f_glide + fm) / sr

                env_b = np.sin(np.pi * np.arange(ns) / ns) ** 1.4
                chirp = rng.uniform(0.055, 0.095) * env_b * np.sin(ph_b)

                i0 = int(round(cursor * sr))
                _add_slice_stereo(birds_bus, _pan_stereo_const_power(chirp, pan_side), i0)
                echo_i0 = int(round((cursor + 0.26) * sr))
                _add_slice_stereo(
                    birds_bus,
                    _pan_stereo_const_power(0.34 * chirp, -0.7 * pan_side),
                    echo_i0,
                )
                cursor += syl_dur + rng.uniform(0.045, 0.11)

            t_bird = cursor + rng.uniform(0.65 * avg_gap, 1.35 * avg_gap)

        birds_bus = _butter_lowpass(birds_bus, 3650.0, order=3, sr=sr)
        nature += birds_bus

    return _butter_lowpass(nature, 3800.0, order=3, sr=sr)


# ---------------------------------------------------------------------------
# Master Bus Leveling, Transparent Soft-Knee Peak Limiter, WAV I/O & Audio QA
# ---------------------------------------------------------------------------


def _soft_knee_limit(sig: np.ndarray, threshold: float = 0.64, ceiling: float = 0.88) -> np.ndarray:
    """C1-continuous unit-slope soft-knee limiter keeping peaks strictly <= ceiling."""
    abs_x = np.abs(sig)
    over = abs_x > threshold
    if not np.any(over):
        return sig
    out = sig.copy()
    headroom = max(1e-6, ceiling - threshold)
    excess = abs_x[over] - threshold
    out[over] = np.sign(sig[over]) * (threshold + headroom * np.tanh(excess / headroom))
    return out


def _master_tape_finish(
    music_bus: np.ndarray,
    foley_bus: np.ndarray,
    duration_sec: float,
    target_music_energy_share: float = 0.70,
    target_rms: float = 0.168,
    max_peak: float = 0.88,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, float, float]:
    """Balance music (~70% energy) and foley (~30% energy), apply warm master bus & fades."""
    e_music = float(np.mean(music_bus ** 2)) + 1e-12
    e_foley = float(np.mean(foley_bus ** 2)) + 1e-12

    music_scaled = music_bus * math.sqrt(target_music_energy_share / e_music)
    foley_scaled = foley_bus * math.sqrt((1.0 - target_music_energy_share) / e_foley)

    actual_e_m = float(np.mean(music_scaled ** 2))
    actual_e_f = float(np.mean(foley_scaled ** 2))
    music_share = actual_e_m / max(1e-12, actual_e_m + actual_e_f)
    foley_share = actual_e_f / max(1e-12, actual_e_m + actual_e_f)

    mix = music_scaled + foley_scaled

    # Master DC block & warm cassette/tape gentle roll-off so HF >= 6 kHz stays well below 4.0%
    mix = _butter_highpass(mix, 28.0, order=2, sr=sr)
    mix = _butter_lowpass(mix, 5000.0, order=3, sr=sr)

    # Subtle warm analog tape harmonic glue prior to level calibration
    mix_rms0 = float(np.sqrt(np.mean(mix ** 2))) + 1e-12
    mix_norm = mix / mix_rms0
    mix_warm = np.tanh(0.15 * mix_norm) / 0.15

    # Smooth fade-in (45 ms) and fade-out (140 ms)
    n = mix_warm.shape[0]
    fi_n = min(n // 4, max(16, int(round(0.045 * sr))))
    fo_n = min(n // 3, max(32, int(round(min(0.18, 0.08 * duration_sec) * sr))))
    mix_warm[:fi_n] *= (0.5 * (1.0 - np.cos(np.pi * np.arange(fi_n) / fi_n)))[:, None]
    mix_warm[-fo_n:] *= (0.5 * (1.0 + np.cos(np.pi * np.arange(fo_n) / fo_n)))[:, None]

    # Calibrate RMS cleanly into center of [0.09, 0.26] (~0.168)
    cur_rms = float(np.sqrt(np.mean(mix_warm ** 2))) + 1e-12
    mix_leveled = mix_warm * (target_rms / cur_rms)

    # C1-continuous transparent soft-knee peak ceiling at 0.88 (<= 0.93, 0.0% clipping)
    mix_limited = _soft_knee_limit(mix_leveled, threshold=0.64, ceiling=max_peak)

    post_rms = float(np.sqrt(np.mean(mix_limited ** 2))) + 1e-12
    post_peak = float(np.max(np.abs(mix_limited))) + 1e-12
    if post_rms < 0.125:
        mix_limited *= min(0.155 / post_rms, max_peak / post_peak)
    elif post_rms > 0.235:
        mix_limited *= 0.210 / post_rms

    final_peak = float(np.max(np.abs(mix_limited)))
    if final_peak > max_peak:
        mix_limited *= max_peak / final_peak

    return mix_limited, music_share, foley_share


def _write_stereo_wav_16bit(out_path: Path, stereo_float: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    """Write float64 stereo array in [-1, 1] to 48,000 Hz 16-bit PCM stereo WAV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(stereo_float, -0.999, 0.999)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def verify_audio_qa(
    wav_path: str | Path,
    expected_dur: float | None = None,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Verify studio QA metrics on a generated WAV file.

    Checks:
      - 48,000 Hz, 16-bit PCM, stereo (2 channels)
      - Exact duration matching `expected_dur` (when provided)
      - RMS in [0.09, 0.26]
      - Peak <= 0.93
      - Clipping == 0.0%
      - High-frequency energy (>= 6000 Hz) <= 4.5%
    """
    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"WAV file not found: {path}")

    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    pcm = np.frombuffer(raw_bytes, dtype="<i2")
    if channels > 1:
        pcm = pcm.reshape(-1, channels)
    else:
        pcm = pcm.reshape(-1, 1)

    samples = pcm.astype(np.float64) / 32768.0
    actual_dur = n_frames / float(sr)

    rms = float(np.sqrt(np.mean(samples ** 2)))
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    clipped_count = int(np.sum(np.abs(pcm) >= 32767))
    clipping_pct = (100.0 * clipped_count / float(pcm.size)) if pcm.size else 0.0

    if n_frames > 0:
        freqs = np.fft.rfftfreq(n_frames, d=1.0 / sr)
        spec_power = np.zeros(freqs.shape[0], dtype=np.float64)
        for ch in range(pcm.shape[1]):
            ch_sig = samples[:, ch] - np.mean(samples[:, ch])
            fft_vals = np.fft.rfft(ch_sig)
            spec_power += np.abs(fft_vals) ** 2
        total_power = float(np.sum(spec_power[1:])) + 1e-18
        hf_mask = freqs >= 6000.0
        hf_power = float(np.sum(spec_power[hf_mask]))
        hf_energy_pct = 100.0 * hf_power / total_power
    else:
        hf_energy_pct = 0.0

    checks: dict[str, bool] = {
        "format_48k_16bit_stereo": (sr == SAMPLE_RATE and sampwidth == 2 and channels == 2),
        "rms_in_range": (0.09 <= rms <= 0.26),
        "peak_ok": (peak <= 0.93),
        "zero_clipping": (clipped_count == 0 and clipping_pct == 0.0),
        "hf_energy_ok": (hf_energy_pct <= 4.5),
    }
    if expected_dur is not None:
        expected_frames = int(round(float(expected_dur) * sr))
        checks["exact_duration"] = (
            abs(actual_dur - float(expected_dur)) <= 1e-3 and abs(n_frames - expected_frames) <= 1
        )

    passed = all(checks.values())
    failures = [name for name, ok in checks.items() if not ok]

    report: dict[str, Any] = {
        "passed": passed,
        "wav_path": str(path.resolve()),
        "sample_rate": sr,
        "channels": channels,
        "bit_depth": sampwidth * 8,
        "num_frames": n_frames,
        "duration_sec": round(actual_dur, 6),
        "expected_duration_sec": float(expected_dur) if expected_dur is not None else None,
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "clipping_pct": round(clipping_pct, 6),
        "hf_energy_pct": round(hf_energy_pct, 4),
        "checks": checks,
        "failures": failures,
    }

    if not passed and raise_on_fail:
        raise ValueError(f"Audio QA failed for {path}: {failures} | metrics={report}")

    return report


# ---------------------------------------------------------------------------
# Public Synthesis Entrypoint
# ---------------------------------------------------------------------------


def synthesize_scene_audio(
    out_wav: str | Path,
    duration_sec: float = 30.0,
    seed: int = 1,
    mood: str = "golden_hour",
    bpm: float | None = None,
    train_enter_norm: float = 0.04,
    train_exit_norm: float = 0.96,
    has_whistle: bool = True,
    has_waterfall: bool = False,
) -> dict[str, Any]:
    """Synthesize a complete Cozy Lofi + Spatialized Alpine Steam Train & Nature WAV.

    Args:
        out_wav: Destination path for 48,000 Hz 16-bit stereo WAV file.
        duration_sec: Exact audio duration in seconds (default 30.0).
        seed: Deterministic integer random seed.
        mood: Visual/musical mood (`golden_hour`, `misty_dawn`, `blue_hour`,
            `alpine_noon`, `autumn_valley`, `snowy_dusk`, `starlight_night`,
            `emerald_lake`, `rainy_cozy`, `spring_meadow`).
        bpm: Optional tempo override; defaults to mood-appropriate 68-78 BPM.
        train_enter_norm: Normalized clip time [0, 1] when train enters left (-0.5 pan).
        train_exit_norm: Normalized clip time [0, 1] when train exits right (+0.5 pan).
        has_whistle: Whether to sound distant harmonized 3-note brass steam whistle.
        has_waterfall: Whether to add gentle low-mid distant mountain waterfall cascade.

    Returns:
        Dictionary summarizing musical choices, foley parameters, energy split, and QA metrics.
    """
    duration_sec = float(duration_sec)
    if duration_sec <= 0.0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec}")

    n_samples = max(1, int(round(duration_sec * SAMPLE_RATE)))
    resolved_mood, profile = _resolve_mood_profile(mood)
    rng = np.random.default_rng(_deterministic_seed(seed, resolved_mood))

    prog_idx = (int(profile["prog_offset"]) + max(0, int(seed) - 1)) % len(PROGRESSIONS)
    if int(seed) < 1:
        prog_idx = (int(profile["prog_offset"]) + abs(int(seed))) % len(PROGRESSIONS)
    progression = PROGRESSIONS[prog_idx]

    if bpm is None:
        lo_bpm, hi_bpm = profile["bpm_range"]
        actual_bpm = float(np.clip(rng.uniform(lo_bpm, hi_bpm), 68.0, 78.0))
    else:
        actual_bpm = float(np.clip(float(bpm), 45.0, 140.0))

    beat_sec = 60.0 / actual_bpm
    swing = float(profile["swing"])

    # --- 1. Cozy Lofi Music Bus (~70% energy) ---
    drums_bus, kick_times = _render_drums_and_vinyl(
        n_samples=n_samples,
        beat_sec=beat_sec,
        swing=swing,
        vinyl_level=float(profile["vinyl_level"]),
        rng=rng,
        sr=SAMPLE_RATE,
    )
    rhodes_bus = _render_rhodes_chords(
        n_samples=n_samples,
        chords=progression["chords"],
        beat_sec=beat_sec,
        cutoff_hz=float(profile["rhodes_cutoff_hz"]),
        kick_times=kick_times,
        rng=rng,
        sr=SAMPLE_RATE,
    )
    bass_bus = _render_upright_bass(
        n_samples=n_samples,
        chords=progression["chords"],
        beat_sec=beat_sec,
        swing=swing,
        kick_times=kick_times,
        rng=rng,
        sr=SAMPLE_RATE,
    )
    melody_bus = _render_nylon_melody(
        n_samples=n_samples,
        progression=progression,
        beat_sec=beat_sec,
        swing=swing,
        rng=rng,
        sr=SAMPLE_RATE,
    )

    harmonic_bus = _apply_warm_cabin_reverb(1.00 * rhodes_bus + 0.62 * melody_bus, wet=0.19, sr=SAMPLE_RATE)
    music_bus = harmonic_bus + 0.58 * bass_bus + 1.02 * drums_bus

    # --- 2. Spatialized Steam Train & Alpine Nature Foley Bus (~30% energy) ---
    chuff_rate_hz = float(rng.uniform(3.35, 4.05))
    train_bus, _, _ = _render_steam_train_foley(
        n_samples=n_samples,
        duration_sec=duration_sec,
        train_enter_norm=float(train_enter_norm),
        train_exit_norm=float(train_exit_norm),
        chuff_rate_hz=chuff_rate_hz,
        rng=rng,
        sr=SAMPLE_RATE,
    )
    whistle_bus, whistle_times = _render_steam_whistle(
        n_samples=n_samples,
        duration_sec=duration_sec,
        train_enter_norm=float(train_enter_norm),
        train_exit_norm=float(train_exit_norm),
        whistle_midi=progression["whistle_midi"],
        has_whistle=bool(has_whistle),
        rng=rng,
        sr=SAMPLE_RATE,
    )

    birds_enabled = bool(profile["birds"]) and resolved_mood not in ("starlight_night", "snowy_dusk")
    nature_bus = _render_alpine_nature_bed(
        n_samples=n_samples,
        duration_sec=duration_sec,
        creek_level=float(profile["creek_level"]),
        has_waterfall=bool(has_waterfall),
        birds_enabled=birds_enabled,
        bird_rate=float(profile["bird_rate"]),
        rain_droplets=bool(profile["rain_droplets"]),
        rng=rng,
        sr=SAMPLE_RATE,
    )

    foley_bus = 1.00 * train_bus + 0.85 * whistle_bus + 0.90 * nature_bus

    # --- 3. Master Mix, Tape Warmth & QA ---
    master_stereo, music_share, foley_share = _master_tape_finish(
        music_bus=music_bus,
        foley_bus=foley_bus,
        duration_sec=duration_sec,
        target_music_energy_share=0.70,
        target_rms=0.168,
        max_peak=0.88,
        sr=SAMPLE_RATE,
    )

    out_path = Path(out_wav)
    _write_stereo_wav_16bit(out_path, master_stereo, sr=SAMPLE_RATE)
    qa_report = verify_audio_qa(out_path, expected_dur=duration_sec, raise_on_fail=True)

    return {
        "out_wav": str(out_path.resolve()),
        "sample_rate": SAMPLE_RATE,
        "channels": 2,
        "bit_depth": 16,
        "duration_sec": duration_sec,
        "num_samples": n_samples,
        "seed": int(seed),
        "mood": resolved_mood,
        "requested_mood": mood,
        "bpm": round(actual_bpm, 2),
        "progression_index": prog_idx,
        "progression_name": progression["name"],
        "key": progression["key"],
        "chords": [c[0] for c in progression["chords"]],
        "chuff_rate_hz": round(chuff_rate_hz, 3),
        "train_enter_norm": float(train_enter_norm),
        "train_exit_norm": float(train_exit_norm),
        "has_whistle": bool(has_whistle),
        "whistle_times_sec": whistle_times,
        "has_waterfall": bool(has_waterfall),
        "birds_enabled": birds_enabled,
        "music_energy_ratio": round(music_share, 4),
        "foley_energy_ratio": round(foley_share, 4),
        "qa": qa_report,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthesize Cozy Lofi + Spatialized Alpine Steam Train & Nature Foley WAV (48kHz 16-bit stereo)."
    )
    parser.add_argument("--out", "-o", type=str, required=True, help="Output WAV file path.")
    parser.add_argument("--duration", "-d", type=float, default=30.0, help="Duration in seconds (default: 30.0).")
    parser.add_argument("--seed", "-s", type=int, default=1, help="Deterministic random seed (default: 1).")
    parser.add_argument(
        "--mood",
        "-m",
        type=str,
        default="golden_hour",
        help="Mood preset (e.g., golden_hour, misty_dawn, blue_hour, alpine_noon, autumn_valley, snowy_dusk, starlight_night, emerald_lake, rainy_cozy, spring_meadow).",
    )
    parser.add_argument("--bpm", type=float, default=None, help="Optional tempo override in BPM (default: 68-78).")
    parser.add_argument(
        "--train-enter-norm",
        "--train-enter",
        dest="train_enter_norm",
        type=float,
        default=0.04,
        help="Normalized time [0..1] when train enters left (default: 0.04).",
    )
    parser.add_argument(
        "--train-exit-norm",
        "--train-exit",
        dest="train_exit_norm",
        type=float,
        default=0.96,
        help="Normalized time [0..1] when train exits right (default: 0.96).",
    )
    parser.add_argument(
        "--whistle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable distant 3-note steam whistle (default: --whistle).",
    )
    parser.add_argument(
        "--waterfall",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable or disable gentle distant mountain waterfall (default: --no-waterfall).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    result = synthesize_scene_audio(
        out_wav=args.out,
        duration_sec=args.duration,
        seed=args.seed,
        mood=args.mood,
        bpm=args.bpm,
        train_enter_norm=args.train_enter_norm,
        train_exit_norm=args.train_exit_norm,
        has_whistle=args.whistle,
        has_waterfall=args.waterfall,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
