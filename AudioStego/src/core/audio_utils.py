from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf
from scipy.io import wavfile


def load_audio(file_path: str | Path) -> Tuple[np.ndarray, int]:
    """Load audio as float samples in the normalized [-1, 1] range with sample rate."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku audio: {path}")

    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = np.mean(data, axis=1)
    arr = np.asarray(data, dtype=np.float64)
    if arr.size == 0:
        return arr, int(sr)
    return np.clip(arr, -1.0, 1.0), int(sr)


def save_audio(
    file_path: str | Path,
    samples: np.ndarray,
    sample_rate: int,
    subtype: str | None = None,
) -> None:
    """Save audio samples as float32 WAV, optionally selecting the WAV subtype."""
    out = Path(file_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    original = np.asarray(samples)
    if np.issubdtype(original.dtype, np.integer):
        arr = original.astype(np.float64) / 32767.0
    else:
        arr = original.astype(np.float64)
    arr = np.clip(arr, -1.0, 1.0)
    sf.write(out, arr.astype(np.float32), sample_rate, subtype=subtype)


def make_test_cover(length_samples: int = 44100, sample_rate: int = 44100) -> np.ndarray:
    """Generate a simple synthetic cover audio signal for tests."""
    t = np.linspace(0, length_samples / sample_rate, length_samples, endpoint=False)
    tone = 0.45 * np.sin(2 * np.pi * 440 * t)
    modulated = 0.35 * np.sin(2 * np.pi * 220 * t + 0.5)
    return tone + modulated


def normalize_audio(samples: np.ndarray) -> np.ndarray:
    """Normalize samples to [-1, 1]."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return arr
    max_abs = np.max(np.abs(arr))
    if max_abs == 0:
        return arr
    return arr / max_abs


def load_pcm16_wav(file_path: str | Path) -> Tuple[int, np.ndarray]:
    """Load a non-empty mono or multichannel 16-bit PCM WAV without changing its samples."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku WAV: {path}")

    sample_rate, samples = wavfile.read(str(path))
    if samples.dtype != np.int16:
        raise ValueError(
            f"Oczekiwano 16-bitowego PCM (int16), otrzymano {samples.dtype}."
        )
    if samples.ndim not in (1, 2) or samples.size == 0:
        raise ValueError("Plik WAV musi zawierać niepuste audio mono lub wielokanałowe.")
    return int(sample_rate), np.asarray(samples, dtype=np.int16)


def save_pcm16_wav(
    file_path: str | Path, sample_rate: int, samples: np.ndarray
) -> None:
    """Save mono or multichannel samples as 16-bit PCM WAV."""
    data = np.asarray(samples)
    if data.dtype != np.int16:
        data = np.clip(np.rint(data), -32768, 32767).astype(np.int16)
    if data.ndim not in (1, 2) or data.size == 0:
        raise ValueError("Audio wyjściowe musi być niepuste i mono lub wielokanałowe.")

    output = Path(file_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(output), int(sample_rate), data)
