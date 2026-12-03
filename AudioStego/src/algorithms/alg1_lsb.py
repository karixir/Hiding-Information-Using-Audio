from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    file_path = Path(__file__).resolve()
    project_root = file_path.parents[3]
    src_root = file_path.parents[1]
    for candidate in (project_root, src_root):
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)

try:
    from AudioStego.src.core.audio_utils import load_pcm16_wav, save_pcm16_wav
    from AudioStego.src.core.metrics import snr_db
except ImportError:  # pragma: no cover
    from core.audio_utils import load_pcm16_wav, save_pcm16_wav
    from core.metrics import snr_db


_HEADER_SIZE = 4
_HEADER_BITS = _HEADER_SIZE * 8


class LSBAudioStego:
    """Hide UTF-8 text in the least-significant bits of 16-bit PCM WAV samples."""

    @staticmethod
    def _text_to_bits(text: str) -> np.ndarray:
        if not isinstance(text, str):
            raise TypeError("Wiadomość musi być tekstem.")
        raw = text.encode("utf-8")
        if len(raw) * 8 > (1 << (_HEADER_BITS)) - 1:
            raise ValueError("Wiadomość jest za długa dla 32-bitowego nagłówka.")
        payload = np.frombuffer(raw, dtype=np.uint8)
        return np.unpackbits(payload, bitorder="big")

    @staticmethod
    def _bits_to_text(bits: np.ndarray) -> str:
        values = np.asarray(bits, dtype=np.uint8).reshape(-1)
        if values.size % 8:
            raise ValueError("Liczba bitów wiadomości musi być podzielna przez 8.")
        return np.packbits(values, bitorder="big").tobytes().decode("utf-8")

    @staticmethod
    def _default_output_path(cover_audio_path: str | Path) -> Path:
        cover = Path(cover_audio_path)
        return cover.with_name(f"{cover.stem}_lsb.wav")

    @classmethod
    def embed(
        cls,
        cover_audio_path: str | Path,
        secret_text: str,
        output_path: str | Path | None = None,
    ) -> dict[str, object]:
        """Embed UTF-8 text and a 32-bit payload-length header in a WAV file."""
        message_bits = cls._text_to_bits(secret_text)
        sample_rate, cover = load_pcm16_wav(cover_audio_path)
        stego = cover.copy()
        flat_samples = stego.reshape(-1)
        total_bits = _HEADER_BITS + message_bits.size
        if total_bits > flat_samples.size:
            raise ValueError(
                f"Za mała pojemność audio: potrzeba {total_bits} próbek, "
                f"dostępne {flat_samples.size}."
            )

        header = np.frombuffer(message_bits.size.to_bytes(_HEADER_SIZE, "big"), dtype=np.uint8)
        header_bits = np.unpackbits(header, bitorder="big")
        bits_to_embed = np.concatenate((header_bits, message_bits))
        flat_samples[:total_bits] = (
            flat_samples[:total_bits] & np.int16(-2)
        ) | bits_to_embed.astype(np.int16)

        destination = (
            Path(output_path)
            if output_path is not None
            else cls._default_output_path(cover_audio_path)
        )
        save_pcm16_wav(destination, sample_rate, stego)
        return {
            "output": str(destination),
            "message_bytes": int(message_bits.size // 8),
            "embedded_bits": int(total_bits),
        }

    @classmethod
    def extract(cls, stego_audio_path: str | Path) -> str:
        """Read the length-prefixed UTF-8 message from a 16-bit PCM WAV file."""
        _, stego = load_pcm16_wav(stego_audio_path)
        flat_samples = stego.reshape(-1)
        if flat_samples.size < _HEADER_BITS:
            raise ValueError("Plik audio jest zbyt krótki, aby zawierać nagłówek LSB.")

        header_bits = (flat_samples[:_HEADER_BITS] & 1).astype(np.uint8)
        header_bytes = np.packbits(header_bits, bitorder="big").tobytes()
        message_bit_count = int.from_bytes(header_bytes, "big")
        message_end = _HEADER_BITS + message_bit_count
        if message_bit_count % 8 or message_end > flat_samples.size:
            raise ValueError("Niepoprawny nagłówek długości wiadomości LSB.")

        message_bits = (flat_samples[_HEADER_BITS:message_end] & 1).astype(np.uint8)
        return cls._bits_to_text(message_bits)

    @staticmethod
    def calculate_snr(
        cover_audio_path: str | Path, stego_audio_path: str | Path
    ) -> float:
        """Calculate SNR for two PCM WAV files using the shared core metric."""
        cover_rate, cover = load_pcm16_wav(cover_audio_path)
        stego_rate, stego = load_pcm16_wav(stego_audio_path)
        if cover_rate != stego_rate or cover.shape != stego.shape:
            raise ValueError(
                "Pliki cover i stego muszą mieć tę samą częstotliwość "
                "próbkowania i liczbę próbek."
            )
        return snr_db(cover, stego)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hide or extract UTF-8 text using LSB in 16-bit PCM WAV files."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    embed_parser = commands.add_parser("embed", help="Hide text in a cover WAV.")
    embed_parser.add_argument("-c", "--cover-audio", required=True)
    embed_parser.add_argument("-m", "--message", required=True)
    embed_parser.add_argument("-o", "--output-path")

    extract_parser = commands.add_parser("extract", help="Extract text from an LSB WAV.")
    extract_parser.add_argument("-s", "--stego-audio", required=True)
    extract_parser.add_argument(
        "-o", "--output-text", help="Optional UTF-8 file for the extracted text."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "embed":
            result = LSBAudioStego.embed(
                args.cover_audio, args.message, args.output_path
            )
            print(
                f"Ukryto {result['message_bytes']} bajtów "
                f"({result['embedded_bits']} bitów łącznie) w: {result['output']}"
            )
        else:
            message = LSBAudioStego.extract(args.stego_audio)
            if args.output_text:
                output = Path(args.output_text)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(message, encoding="utf-8")
                print(f"Odzyskany tekst zapisano w: {output}")
            else:
                print(message)
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
