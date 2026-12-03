from __future__ import annotations

import argparse
import math
import operator
import struct
import sys
from pathlib import Path
from typing import TypeAlias

import numpy as np
import pywt
from PIL import Image
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey, RSAPublicKey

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
except ImportError:  # pragma: no cover
    from core.audio_utils import load_audio, save_audio

RsaKey: TypeAlias = RSAPublicKey | RSAPrivateKey | bytes | bytearray | str | Path
_HEADER_BITS = 32
_IMAGE_HEADER = struct.Struct(">4sII")
_IMAGE_MAGIC = b"DWT1"
_OAEP_HASH = hashes.SHA256


class DwtRsaAudioStego:
    """Hide an RSA-encrypted grayscale image in Haar-DWT audio detail coefficients."""

    @staticmethod
    def generate_rsa_key_pair(key_size: int = 2048) -> tuple[bytes, bytes]:
        """Return a PEM-encoded (private, public) RSA key pair."""
        if key_size < 2048:
            raise ValueError("Rozmiar klucza RSA musi wynosić co najmniej 2048 bitów.")

        private_key = rsa.generate_private_key(public_exponent=65537, key_size=key_size)
        private_pem = private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        public_pem = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return private_pem, public_pem

    @staticmethod
    def _load_public_key(key: RsaKey) -> RSAPublicKey:
        if isinstance(key, RSAPublicKey):
            return key
        if isinstance(key, RSAPrivateKey):
            return key.public_key()
        key_data = DwtRsaAudioStego._read_key(key)
        loaded = serialization.load_pem_public_key(key_data)
        if not isinstance(loaded, RSAPublicKey):
            raise TypeError("Wymagany jest publiczny klucz RSA w formacie PEM.")
        return loaded

    @staticmethod
    def _load_private_key(key: RsaKey) -> RSAPrivateKey:
        if isinstance(key, RSAPrivateKey):
            return key
        key_data = DwtRsaAudioStego._read_key(key)
        loaded = serialization.load_pem_private_key(key_data, password=None)
        if not isinstance(loaded, RSAPrivateKey):
            raise TypeError("Wymagany jest prywatny klucz RSA w formacie PEM.")
        return loaded

    @staticmethod
    def _read_key(key: RsaKey) -> bytes:
        if isinstance(key, (str, Path)):
            return Path(key).read_bytes()
        if isinstance(key, (bytes, bytearray)):
            return bytes(key)
        raise TypeError("Klucz RSA musi być obiektem RSA, ścieżką lub danymi PEM.")

    @staticmethod
    def _oaep_padding() -> padding.OAEP:
        digest = _OAEP_HASH()
        return padding.OAEP(
            mgf=padding.MGF1(algorithm=digest),
            algorithm=digest,
            label=None,
        )

    @staticmethod
    def _encrypt_rsa(data: bytes, public_key: RSAPublicKey) -> bytes:
        key_bytes = (public_key.key_size + 7) // 8
        hash_bytes = _OAEP_HASH().digest_size
        max_chunk_size = key_bytes - 2 * hash_bytes - 2
        if max_chunk_size <= 0:
            raise ValueError("Klucz RSA jest zbyt krótki dla szyfrowania OAEP-SHA256.")
        return b"".join(
            public_key.encrypt(data[offset : offset + max_chunk_size], DwtRsaAudioStego._oaep_padding())
            for offset in range(0, len(data), max_chunk_size)
        )

    @staticmethod
    def _decrypt_rsa(ciphertext: bytes, private_key: RSAPrivateKey) -> bytes:
        key_bytes = (private_key.key_size + 7) // 8
        if not ciphertext or len(ciphertext) % key_bytes:
            raise ValueError("Długość szyfrogramu nie pasuje do rozmiaru klucza RSA.")
        return b"".join(
            private_key.decrypt(ciphertext[offset : offset + key_bytes], DwtRsaAudioStego._oaep_padding())
            for offset in range(0, len(ciphertext), key_bytes)
        )

    @staticmethod
    def _read_audio(file_path: str | Path) -> tuple[np.ndarray, int]:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Nie znaleziono pliku audio: {path}")
        samples, sample_rate = load_audio(path)
        if samples.size == 0:
            raise ValueError("Plik audio nie zawiera próbek.")
        if samples.ndim != 1 or not np.all(np.isfinite(samples)):
            raise ValueError("Audio musi zawierać skończone próbki mono lub stereo.")
        return np.asarray(samples, dtype=np.float64), int(sample_rate)

    @staticmethod
    def _seed_value(seed: int) -> int:
        if isinstance(seed, bool):
            raise ValueError("Seed PN musi być nieujemną liczbą całkowitą.")
        try:
            value = operator.index(seed)
        except TypeError as exc:
            raise ValueError("Seed PN musi być nieujemną liczbą całkowitą.") from exc
        if value < 0:
            raise ValueError("Seed PN musi być nieujemną liczbą całkowitą.")
        return value

    @staticmethod
    def _encode_bits(
        bits: np.ndarray,
        details: np.ndarray,
        indices: np.ndarray, # Lista numerów indeksów współczynników DWT, w których osadzamy bity.
        threshold: float,
        margin: float,
    ) -> None:
        magnitudes = np.abs(details[indices]) # Wyciąga z tablicy tylko te miejsca gdzie będą chowane dane
        zeros_to_change = indices[(bits < 0.5) & (magnitudes >= threshold)]
        ones_to_change = indices[(bits >= 0.5) & (magnitudes < threshold)]
        details[zeros_to_change] = (
            np.where(details[zeros_to_change] < 0.0, -1.0, 1.0)
            * max(0.0, threshold - margin)
        )
        details[ones_to_change] = (
            np.where(details[ones_to_change] < 0.0, -1.0, 1.0)
            * (threshold + margin)
        )

    @staticmethod # sprawdza wskazane miejsca w detalach, progo threshold zwraca 1 lub 0
    def _read_bits(details: np.ndarray, indices: np.ndarray, threshold: float) -> np.ndarray:
        return (np.abs(details[indices]) >= threshold).astype(np.uint8)

    @staticmethod
    def _validate_threshold_ratio(threshold_ratio: float) -> float:
        ratio = float(threshold_ratio)
        if not math.isfinite(ratio) or not 0.0 < ratio < 1.0:
            raise ValueError("threshold_ratio musi należeć do przedziału (0, 1).")
        return ratio

    @staticmethod
    def embed_image_into_audio(
        cover_audio_path: str | Path,
        secret_image_path: str | Path,
        output_path: str | Path,
        public_key: RsaKey,
        *,
        seed: int = 0,
        threshold_ratio: float = 0.01,
    ) -> dict[str, object]:
        """Encrypt a grayscale image with RSA-OAEP and embed its bits using the paper's DWT method."""
        seed_value = DwtRsaAudioStego._seed_value(seed)
        ratio = DwtRsaAudioStego._validate_threshold_ratio(threshold_ratio)
        rsa_public_key = DwtRsaAudioStego._load_public_key(public_key)

        with Image.open(secret_image_path) as image:
            pixels = np.asarray(image.convert("L"), dtype=np.uint8)
        height, width = pixels.shape
        plaintext = _IMAGE_HEADER.pack(_IMAGE_MAGIC, height, width) + pixels.tobytes()
        ciphertext = DwtRsaAudioStego._encrypt_rsa(plaintext, rsa_public_key)
        ciphertext_bits = np.unpackbits(np.frombuffer(ciphertext, dtype=np.uint8), bitorder="big")
        if ciphertext_bits.size > (1 << _HEADER_BITS) - 1:
            raise ValueError("Zaszyfrowany obraz jest zbyt duży dla nagłówka długości 32-bit.")
        header_bits = np.fromiter(
            ((ciphertext_bits.size >> shift) & 1 for shift in range(_HEADER_BITS - 1, -1, -1)),
            dtype=np.uint8,
            count=_HEADER_BITS,
        )

        cover, sample_rate = DwtRsaAudioStego._read_audio(cover_audio_path)
        approximation, detail = pywt.dwt(cover, "haar", mode="symmetric")
        detail = np.asarray(detail, dtype=np.float64)
        if detail.size <= _HEADER_BITS:
            raise ValueError("Audio jest zbyt krótkie na nagłówek DWT.")

        detail_peak = float(np.max(np.abs(detail)))
        if detail_peak == 0.0:
            raise ValueError("Nie można osadzać danych w cichym sygnale audio.")
        threshold = ratio * detail_peak
        margin = max(detail_peak * 1e-5, np.finfo(np.float64).eps)

        available_indices = np.arange(_HEADER_BITS, detail.size)
        if ciphertext_bits.size > available_indices.size:
            raise ValueError(
                f"Za mała pojemność audio: potrzeba {ciphertext_bits.size + _HEADER_BITS} "
                f"współczynników DWT, dostępne {detail.size}."
            )
        permutation = np.random.default_rng(seed_value).permutation(available_indices)
        payload_indices = permutation[: ciphertext_bits.size]

        header_indices = np.arange(_HEADER_BITS)
        DwtRsaAudioStego._encode_bits(
            header_bits, detail, header_indices, threshold, margin
        )
        DwtRsaAudioStego._encode_bits(
            ciphertext_bits, detail, payload_indices, threshold, margin
        )

        stego = pywt.idwt(approximation, detail, "haar", mode="symmetric")[: cover.size]
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_audio(out_path, stego, sample_rate, subtype="FLOAT")
        return {
            "output": str(out_path),
            "sample_rate": sample_rate,
            "image_shape": pixels.shape,
            "ciphertext_bytes": len(ciphertext),
            "embedded_bits": int(ciphertext_bits.size + _HEADER_BITS),
            "threshold": threshold,
        }

    @staticmethod
    def extract_image_from_audio(
        stego_audio_path: str | Path,
        output_image_path: str | Path,
        private_key: RsaKey,
        *,
        seed: int = 0,
        threshold_ratio: float = 0.01,
    ) -> np.ndarray:
        """Extract, RSA-decrypt, and save the hidden grayscale image."""
        seed_value = DwtRsaAudioStego._seed_value(seed)
        ratio = DwtRsaAudioStego._validate_threshold_ratio(threshold_ratio)
        rsa_private_key = DwtRsaAudioStego._load_private_key(private_key)
        stego, _ = DwtRsaAudioStego._read_audio(stego_audio_path)
        _, detail = pywt.dwt(stego, "haar", mode="symmetric")
        detail = np.asarray(detail, dtype=np.float64)
        if detail.size <= _HEADER_BITS:
            raise ValueError("Audio jest zbyt krótkie, aby odczytać nagłówek DWT.")

        detail_peak = float(np.max(np.abs(detail)))
        if detail_peak == 0.0:
            raise ValueError("Nie znaleziono danych w cichym sygnale audio.")
        threshold = ratio * detail_peak
        header_bits = DwtRsaAudioStego._read_bits(
            detail, np.arange(_HEADER_BITS), threshold
        )
        ciphertext_bit_count = 0
        for bit in header_bits:
            ciphertext_bit_count = (ciphertext_bit_count << 1) | int(bit)

        key_bytes = (rsa_private_key.key_size + 7) // 8
        if (
            ciphertext_bit_count == 0
            or ciphertext_bit_count % 8 != 0
            or ciphertext_bit_count % (key_bytes * 8) != 0
        ):
            raise ValueError("Nagłówek długości ukrytego szyfrogramu jest niepoprawny.")
        ciphertext_bytes = ciphertext_bit_count // 8
        payload_count = ciphertext_bit_count
        if payload_count > detail.size - _HEADER_BITS:
            raise ValueError("Nagłówek wskazuje szyfrogram większy niż pojemność audio.")

        available_indices = np.arange(_HEADER_BITS, detail.size)
        payload_indices = np.random.default_rng(seed_value).permutation(available_indices)[
            :payload_count
        ]
        ciphertext_bits = DwtRsaAudioStego._read_bits(
            detail, payload_indices, threshold
        )
        ciphertext = np.packbits(ciphertext_bits, bitorder="big").tobytes()
        if len(ciphertext) != ciphertext_bytes:
            raise ValueError("Nie udało się odczytać pełnego szyfrogramu z audio.")

        plaintext = DwtRsaAudioStego._decrypt_rsa(ciphertext, rsa_private_key)
        if len(plaintext) < _IMAGE_HEADER.size:
            raise ValueError("Odszyfrowane dane są zbyt krótkie dla nagłówka obrazu.")
        magic, height, width = _IMAGE_HEADER.unpack_from(plaintext)
        if magic != _IMAGE_MAGIC or height == 0 or width == 0:
            raise ValueError("Niepoprawny nagłówek odszyfrowanego obrazu.")
        pixels = plaintext[_IMAGE_HEADER.size :]
        if len(pixels) != height * width:
            raise ValueError(
                f"Rozmiar obrazu nie zgadza się z nagłówkiem: "
                f"oczekiwano {height * width} bajtów, otrzymano {len(pixels)}."
            )

        recovered = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width)
        out_path = Path(output_image_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(recovered, mode="L").save(out_path)
        return recovered


def _default_output_path(cover_audio_path: str | Path) -> Path:
    cover = Path(cover_audio_path)
    return cover.with_name(f"{cover.stem}_dwt.wav")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hide or extract an RSA-encrypted image using Haar-DWT audio steganography."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    keygen_parser = commands.add_parser(
        "keygen", help="Generate an RSA public/private key pair."
    )
    keygen_parser.add_argument("--private-key", required=True, help="Output private PEM path.")
    keygen_parser.add_argument("--public-key", required=True, help="Output public PEM path.")
    keygen_parser.add_argument("--key-size", type=int, default=2048)

    embed_parser = commands.add_parser("embed", help="Hide an image in a cover WAV.")
    embed_parser.add_argument("-c", "--cover-audio", required=True)
    embed_parser.add_argument("-i", "--secret-image", required=True)
    embed_parser.add_argument("-k", "--public-key", required=True)
    embed_parser.add_argument("-o", "--output-path")
    embed_parser.add_argument("--seed", type=int, default=0)
    embed_parser.add_argument("--threshold-ratio", type=float, default=0.01)

    extract_parser = commands.add_parser("extract", help="Recover an image from a DWT WAV.")
    extract_parser.add_argument("-s", "--stego-audio", required=True)
    extract_parser.add_argument("-k", "--private-key", required=True)
    extract_parser.add_argument("-o", "--output-image", required=True)
    extract_parser.add_argument("--seed", type=int, default=0)
    extract_parser.add_argument("--threshold-ratio", type=float, default=0.01)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "keygen":
            private_path = Path(args.private_key)
            public_path = Path(args.public_key)
            if private_path.resolve() == public_path.resolve():
                raise ValueError("Ścieżki klucza publicznego i prywatnego muszą być różne.")
            private_pem, public_pem = DwtRsaAudioStego.generate_rsa_key_pair(
                args.key_size
            )
            private_path.parent.mkdir(parents=True, exist_ok=True)
            public_path.parent.mkdir(parents=True, exist_ok=True)
            private_path.write_bytes(private_pem)
            public_path.write_bytes(public_pem)
            print(f"Zapisano klucz prywatny: {private_path}")
            print(f"Zapisano klucz publiczny: {public_path}")
        elif args.command == "embed":
            output_path = (
                Path(args.output_path)
                if args.output_path
                else _default_output_path(args.cover_audio)
            )
            result = DwtRsaAudioStego.embed_image_into_audio(
                args.cover_audio,
                args.secret_image,
                output_path,
                args.public_key,
                seed=args.seed,
                threshold_ratio=args.threshold_ratio,
            )
            print(f"Ukryto obraz {result['image_shape']} w pliku: {result['output']}")
        else:
            recovered = DwtRsaAudioStego.extract_image_from_audio(
                args.stego_audio,
                args.output_image,
                args.private_key,
                seed=args.seed,
                threshold_ratio=args.threshold_ratio,
            )
            print(f"Odzyskano obraz {recovered.shape}: {args.output_image}")
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
