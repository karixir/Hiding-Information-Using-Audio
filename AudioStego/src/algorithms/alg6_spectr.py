from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import istft, stft

if __package__ in (None, ""):
    file_path = Path(__file__).resolve()
    project_root = file_path.parents[3]
    src_root = file_path.parents[1]
    for candidate in (project_root, src_root):
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)

try:
    from AudioStego.src.core.audio_utils import load_audio, save_audio
    from AudioStego.src.core.image_utils import load_image_as_grayscale, save_image
except ImportError:  # pragma: no cover
    from core.audio_utils import load_audio, save_audio
    from core.image_utils import load_image_as_grayscale, save_image


class SpectroArt:
    """Draw text or a small binary logo in the high-frequency audio spectrogram."""

    @staticmethod
    def _validate_stft(
        sample_rate: int,
        nperseg: int,
        noverlap: int,
        frequency_min: float,
        frequency_max: float,
    ) -> None:
        if nperseg < 64 or noverlap < 0 or noverlap >= nperseg:
            raise ValueError("STFT wymaga nperseg >= 64 oraz 0 <= noverlap < nperseg.")
        if not (math.isfinite(frequency_min) and math.isfinite(frequency_max)):
            raise ValueError("Granice pasma muszą być skończonymi wartościami.")
        if frequency_min < 0 or frequency_min >= frequency_max:
            raise ValueError("Wymagane jest 0 <= frequency_min < frequency_max.")
        if frequency_max > sample_rate / 2:
            raise ValueError(
                f"Górna granica pasma ({frequency_max:g} Hz) przekracza "
                f"częstotliwość Nyquista ({sample_rate / 2:g} Hz)."
            )

    @staticmethod
    def _read_spectrogram(
        audio_path: str | Path,
        nperseg: int,
        noverlap: int,
        frequency_min: float,
        frequency_max: float,
    ) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        samples, sample_rate = load_audio(audio_path)
        if samples.size < nperseg:
            raise ValueError(
                f"Plik audio musi zawierać co najmniej {nperseg} próbek."
            )
        if not np.all(np.isfinite(samples)):
            raise ValueError("Audio zawiera próbki NaN lub nieskończone.")
        SpectroArt._validate_stft(
            sample_rate, nperseg, noverlap, frequency_min, frequency_max
        )
        frequencies, times, coefficients = stft(
            samples,
            fs=sample_rate,
            nperseg=nperseg,
            noverlap=noverlap,
            boundary="zeros",
            padded=True,
        )
        band_indices = np.flatnonzero(
            (frequencies >= frequency_min) & (frequencies <= frequency_max)
        )
        if band_indices.size == 0:
            raise ValueError("Wybrany zakres nie zawiera prążków STFT.")
        return samples, sample_rate, frequencies, times, coefficients, band_indices

    @staticmethod
    def _fit_bitmap(bitmap: np.ndarray, width: int, height: int) -> np.ndarray:
        source = np.asarray(bitmap, dtype=np.uint8)
        if source.ndim != 2 or source.size == 0 or not np.any(source):
            raise ValueError("Obraz lub tekst musi zawierać widoczne piksele.")

        source_image = Image.fromarray(source * 255, mode="L")
        scale = min((width * 0.9) / source.shape[1], (height * 0.8) / source.shape[0])
        target_width = max(1, min(width, round(source.shape[1] * scale)))
        target_height = max(1, min(height, round(source.shape[0] * scale)))
        fitted = source_image.resize(
            (target_width, target_height), resample=Image.Resampling.NEAREST
        )
        canvas = Image.new("L", (width, height), color=0)
        canvas.paste(
            fitted,
            ((width - target_width) // 2, (height - target_height) // 2),
        )
        return np.asarray(canvas, dtype=np.uint8) >= 128

    @staticmethod
    def _render_text_bitmap(
        text: str, width: int, height: int, font_path: str | Path | None = None
    ) -> np.ndarray:
        if not text or not text.strip() or "\n" in text or "\r" in text:
            raise ValueError("Podaj niepusty tekst mieszczący się w jednym wierszu.")

        font = (
            ImageFont.truetype(str(font_path), size=max(8, height))
            if font_path
            else ImageFont.load_default()
        )
        text_image = Image.new("L", (1, 1), color=0)
        draw = ImageDraw.Draw(text_image)
        try:
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            text_width = max(1, right - left)
            text_height = max(1, bottom - top)
            text_image = Image.new("L", (text_width, text_height), color=0)
            ImageDraw.Draw(text_image).text(
                (-left, -top), text, fill=255, font=font
            )
        except (UnicodeEncodeError, ValueError) as exc:
            raise ValueError(
                "Nie można wyrenderować tekstu tą czcionką; podaj obsługującą go "
                "czcionkę przez --font."
            ) from exc

        source_bitmap = np.asarray(text_image, dtype=np.uint8) >= 128
        fitted = SpectroArt._fit_bitmap(source_bitmap, width, height)
        if np.count_nonzero(fitted) == 0:
            raise ValueError("Tekst jest za długi, aby wyświetlić go w tym pliku audio.")
        return fitted

    @staticmethod
    def _validate_strength_ratio(strength_ratio: float) -> float:
        ratio = float(strength_ratio)
        if not math.isfinite(ratio) or not 0.0 < ratio <= 0.1:
            raise ValueError("strength_ratio musi należeć do przedziału (0, 0.1].")
        return ratio

    @staticmethod
    def _write_spectroart(
        samples: np.ndarray,
        sample_rate: int,
        coefficients: np.ndarray,
        band_indices: np.ndarray,
        bitmap: np.ndarray,
        nperseg: int,
        noverlap: int,
        strength_ratio: float,
        output_audio_path: str | Path,
    ) -> dict[str, object]:
        ratio = SpectroArt._validate_strength_ratio(strength_ratio)
        magnitude = np.abs(coefficients)
        peak_magnitude = float(np.max(magnitude))
        if peak_magnitude == 0.0:
            raise ValueError("Nie można osadzać znaku w całkowicie cichym pliku.")
        boost = peak_magnitude * ratio

        changed_magnitude = magnitude.copy()
        frequency_order = band_indices[::-1]
        band = changed_magnitude[frequency_order, :]
        if band.shape != bitmap.shape:
            raise ValueError("Wymiary bitmapy nie pasują do wybranego pasma STFT.")
        band[bitmap] += boost
        changed_magnitude[frequency_order, :] = band

        phase = np.angle(coefficients)
        changed_coefficients = changed_magnitude * np.exp(1j * phase)
        _, stego = istft(
            changed_coefficients,
            fs=sample_rate,
            nperseg=nperseg,
            noverlap=noverlap,
        )
        if stego.size < samples.size:
            stego = np.pad(stego, (0, samples.size - stego.size))
        stego = np.asarray(stego[: samples.size], dtype=np.float64)
        peak = float(np.max(np.abs(stego)))
        gain = min(1.0, 0.999 / peak) if peak > 0.999 else 1.0
        stego *= gain

        output_path = Path(output_audio_path)
        save_audio(output_path, stego, sample_rate, subtype="FLOAT")
        return {
            "output": str(output_path),
            "sample_rate": sample_rate,
            "bitmap_shape": bitmap.shape,
            "embedded_pixels": int(np.count_nonzero(bitmap)),
            "boost": boost,
            "gain": gain,
        }

    @staticmethod
    def _embed_bitmap(
        cover_audio_path: str | Path,
        bitmap_factory,
        output_audio_path: str | Path,
        *,
        frequency_min: float,
        frequency_max: float,
        nperseg: int,
        noverlap: int,
        strength_ratio: float,
    ) -> dict[str, object]:
        samples, sample_rate, _, _, coefficients, band_indices = (
            SpectroArt._read_spectrogram(
                cover_audio_path,
                nperseg,
                noverlap,
                frequency_min,
                frequency_max,
            )
        )
        bitmap = bitmap_factory(coefficients.shape[1], band_indices.size)
        return SpectroArt._write_spectroart(
            samples,
            sample_rate,
            coefficients,
            band_indices,
            bitmap,
            nperseg,
            noverlap,
            strength_ratio,
            output_audio_path,
        )

    @staticmethod
    def embed_text(
        cover_audio_path: str | Path,
        text: str,
        output_audio_path: str | Path,
        *,
        font_path: str | Path | None = None,
        frequency_min: float = 16000.0,
        frequency_max: float = 19000.0,
        nperseg: int = 2048,
        noverlap: int = 1536,
        strength_ratio: float = 0.01,
    ) -> dict[str, object]:
        """Embed a rendered text bitmap in the high-frequency STFT magnitudes."""
        return SpectroArt._embed_bitmap(
            cover_audio_path,
            lambda width, height: SpectroArt._render_text_bitmap(
                text, width, height, font_path
            ),
            output_audio_path,
            frequency_min=frequency_min,
            frequency_max=frequency_max,
            nperseg=nperseg,
            noverlap=noverlap,
            strength_ratio=strength_ratio,
        )

    @staticmethod
    def embed_image(
        cover_audio_path: str | Path,
        secret_image_path: str | Path,
        output_audio_path: str | Path,
        *,
        frequency_min: float = 16000.0,
        frequency_max: float = 19000.0,
        nperseg: int = 2048,
        noverlap: int = 1536,
        strength_ratio: float = 0.01,
    ) -> dict[str, object]:
        """Embed a small monochrome logo in the high-frequency STFT magnitudes."""
        pixels = load_image_as_grayscale(secret_image_path)
        source_bitmap = pixels >= 128
        return SpectroArt._embed_bitmap(
            cover_audio_path,
            lambda width, height: SpectroArt._fit_bitmap(
                source_bitmap, width, height
            ),
            output_audio_path,
            frequency_min=frequency_min,
            frequency_max=frequency_max,
            nperseg=nperseg,
            noverlap=noverlap,
            strength_ratio=strength_ratio,
        )

    @staticmethod
    def save_spectrogram(
        audio_path: str | Path,
        output_image_path: str | Path,
        *,
        frequency_min: float = 16000.0,
        frequency_max: float = 19000.0,
        nperseg: int = 2048,
        noverlap: int = 1536,
    ) -> np.ndarray:
        """Save the selected frequency band as a grayscale, time-horizontal PNG."""
        _, _, _, _, coefficients, band_indices = SpectroArt._read_spectrogram(
            audio_path,
            nperseg,
            noverlap,
            frequency_min,
            frequency_max,
        )
        band = np.abs(coefficients[band_indices[::-1], :])
        decibels = 20.0 * np.log10(np.maximum(band, np.finfo(np.float64).tiny))
        lower = float(np.percentile(decibels, 5))
        upper = float(np.percentile(decibels, 99.5))
        if upper <= lower:
            image = np.zeros_like(decibels, dtype=np.uint8)
        else:
            image = np.asarray(
                np.clip((decibels - lower) / (upper - lower), 0.0, 1.0) * 255,
                dtype=np.uint8,
            )
        save_image(image, output_image_path)
        return image

    @staticmethod
    def extract_bitmap(
        stego_audio_path: str | Path,
        output_image_path: str | Path,
        *,
        cover_audio_path: str | Path | None = None,
        frequency_min: float = 16000.0,
        frequency_max: float = 19000.0,
        nperseg: int = 2048,
        noverlap: int = 1536,
        threshold_ratio: float = 0.005,
    ) -> np.ndarray:
        """Threshold the marked band and save a binary image; a cover improves extraction."""
        ratio = SpectroArt._validate_strength_ratio(threshold_ratio)
        _, sample_rate, _, _, stego_coefficients, band_indices = (
            SpectroArt._read_spectrogram(
                stego_audio_path,
                nperseg,
                noverlap,
                frequency_min,
                frequency_max,
            )
        )
        stego_magnitude = np.abs(stego_coefficients)
        if float(np.max(stego_magnitude)) == 0.0:
            raise ValueError("Plik stego jest cichy i nie zawiera spektrogramu do ekstrakcji.")
        stego_band = stego_magnitude[band_indices[::-1], :]

        if cover_audio_path is not None:
            _, cover_rate, _, _, cover_coefficients, cover_indices = (
                SpectroArt._read_spectrogram(
                    cover_audio_path,
                    nperseg,
                    noverlap,
                    frequency_min,
                    frequency_max,
                )
            )
            if (
                cover_rate != sample_rate
                or cover_coefficients.shape != stego_coefficients.shape
                or not np.array_equal(cover_indices, band_indices)
            ):
                raise ValueError(
                    "Plik cover musi mieć tę samą częstotliwość próbkowania "
                    "i długość co plik stego."
                )
            cover_band = np.abs(cover_coefficients[band_indices[::-1], :])
            cover_peak = float(np.max(np.abs(cover_coefficients)))
            if cover_peak == 0.0:
                raise ValueError("Nie można porównać spektrogramu z cichym plikiem cover.")
            threshold = ratio * cover_peak
            bitmap = (stego_band - cover_band) >= threshold
        else:
            threshold = ratio * float(np.max(stego_magnitude))
            bitmap = stego_band >= threshold

        image = np.asarray(bitmap, dtype=np.uint8) * 255
        save_image(image, output_image_path)
        return image


def _default_output_path(cover_audio_path: str | Path) -> Path:
    cover = Path(cover_audio_path)
    return cover.with_name(f"{cover.stem}_spectroart.wav")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hide text or a logo in an audio spectrogram using STFT."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    embed_parser = commands.add_parser("embed", help="Draw text or a logo in a WAV.")
    embed_parser.add_argument("-c", "--cover-audio", required=True)
    payload = embed_parser.add_mutually_exclusive_group(required=True)
    payload.add_argument("-m", "--message")
    payload.add_argument("-i", "--secret-image")
    embed_parser.add_argument("-o", "--output-audio")
    embed_parser.add_argument("--spectrogram-output")
    embed_parser.add_argument("--font")
    embed_parser.add_argument("--frequency-min", type=float, default=16000.0)
    embed_parser.add_argument("--frequency-max", type=float, default=19000.0)
    embed_parser.add_argument("--nperseg", type=int, default=2048)
    embed_parser.add_argument("--noverlap", type=int, default=1536)
    embed_parser.add_argument("--strength-ratio", type=float, default=0.01)

    extract_parser = commands.add_parser(
        "extract", help="Threshold a marked spectrogram band into a PNG."
    )
    extract_parser.add_argument("-s", "--stego-audio", required=True)
    extract_parser.add_argument("-o", "--output-image", required=True)
    extract_parser.add_argument("-c", "--cover-audio")
    extract_parser.add_argument("--frequency-min", type=float, default=16000.0)
    extract_parser.add_argument("--frequency-max", type=float, default=19000.0)
    extract_parser.add_argument("--nperseg", type=int, default=2048)
    extract_parser.add_argument("--noverlap", type=int, default=1536)
    extract_parser.add_argument("--threshold-ratio", type=float, default=0.005)

    view_parser = commands.add_parser(
        "spectrogram", help="Render the selected frequency band as a PNG."
    )
    view_parser.add_argument("-a", "--audio", required=True)
    view_parser.add_argument("-o", "--output-image", required=True)
    view_parser.add_argument("--frequency-min", type=float, default=16000.0)
    view_parser.add_argument("--frequency-max", type=float, default=19000.0)
    view_parser.add_argument("--nperseg", type=int, default=2048)
    view_parser.add_argument("--noverlap", type=int, default=1536)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "embed":
            output_audio = (
                Path(args.output_audio)
                if args.output_audio
                else _default_output_path(args.cover_audio)
            )
            parameters = {
                "frequency_min": args.frequency_min,
                "frequency_max": args.frequency_max,
                "nperseg": args.nperseg,
                "noverlap": args.noverlap,
            }
            if args.message is not None:
                result = SpectroArt.embed_text(
                    args.cover_audio,
                    args.message,
                    output_audio,
                    font_path=args.font,
                    strength_ratio=args.strength_ratio,
                    **parameters,
                )
            else:
                result = SpectroArt.embed_image(
                    args.cover_audio,
                    args.secret_image,
                    output_audio,
                    strength_ratio=args.strength_ratio,
                    **parameters,
                )
            print(
                f"Osadzono {result['embedded_pixels']} pikseli spektrogramu "
                f"w pliku: {result['output']}"
            )
            if args.spectrogram_output:
                SpectroArt.save_spectrogram(
                    output_audio, args.spectrogram_output, **parameters
                )
                print(f"Podgląd zapisano w: {args.spectrogram_output}")
        elif args.command == "extract":
            image = SpectroArt.extract_bitmap(
                args.stego_audio,
                args.output_image,
                cover_audio_path=args.cover_audio,
                frequency_min=args.frequency_min,
                frequency_max=args.frequency_max,
                nperseg=args.nperseg,
                noverlap=args.noverlap,
                threshold_ratio=args.threshold_ratio,
            )
            print(f"Maskę spektrogramu zapisano: {args.output_image} ({image.shape})")
        else:
            SpectroArt.save_spectrogram(
                args.audio,
                args.output_image,
                frequency_min=args.frequency_min,
                frequency_max=args.frequency_max,
                nperseg=args.nperseg,
                noverlap=args.noverlap,
            )
            print(f"Podgląd spektrogramu zapisano: {args.output_image}")
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())