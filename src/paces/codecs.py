"""Actual serialized boundary activation codecs for PACES.

Wire format (little-endian):
  [4-byte uint32 header length][UTF-8 JSON header][FP32 scales (INT8/INT4 only)][packed data]

Metadata, scales, and padding MUST be charged in `payload.nbytes == len(payload.raw)`.
CPU/GPU staging time (`staging_ms`) is timed separately from codec math (`encode_ms` / `decode_ms`)
so that LatencyBreakdown components are disjoint and never double-counted.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import struct
import time
import numpy as np


@dataclass(frozen=True)
class EncodedPayload:
    raw: bytes
    codec: str
    nbytes: int
    encode_ms: float
    input_dtype: str
    shape: tuple[int, ...] = ()
    group_size: int = 64
    header_bytes: int = 0
    scales_bytes: int = 0
    data_bytes: int = 0
    staging_ms: float = 0.0
    checksum: str = ""
    schema_version: int = 1


@dataclass(frozen=True)
class DecodeResult:
    tensor: object
    decode_ms: float
    staging_ms: float = 0.0
    checksum_verified: bool = True


class ActivationCodec:
    """FP16, symmetric group-wise INT8, and bit-packed symmetric group-wise INT4 codec."""

    def __init__(self, name: str = "fp16", group_size: int = 64):
        if name not in ("fp16", "int8", "int4"):
            raise ValueError(f"unknown codec {name}")
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        self.name = name
        self.group_size = int(group_size)

    def encode(self, tensor) -> EncodedPayload:
        import torch

        if not isinstance(tensor, torch.Tensor):
            raise TypeError("expected torch.Tensor")

        # 1. Staging (device -> contiguous CPU float32)
        stage_start = time.perf_counter()
        if tensor.device.type == "cuda":
            torch.cuda.synchronize(tensor.device)
        x = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
        staging_ms = (time.perf_counter() - stage_start) * 1000.0

        # 2. Pure codec quantization + framing
        enc_start = time.perf_counter()
        shape = tuple(int(d) for d in x.shape)
        count = int(x.numel())
        arr = x.numpy().reshape(-1)
        header = {
            "version": 1,
            "codec": self.name,
            "shape": list(shape),
            "n": count,
            "group_size": self.group_size,
            "original_dtype": str(tensor.dtype),
        }

        if self.name == "fp16":
            scales = b""
            codes = arr.astype("<f2").tobytes(order="C")
            header["scales_bytes"] = 0
        else:
            bits = 8 if self.name == "int8" else 4
            qmax = (1 << (bits - 1)) - 1  # 127 for int8, 7 for int4
            qmin = -(1 << (bits - 1))     # -128 for int8, -8 for int4
            groups = int(math.ceil(count / self.group_size)) if count > 0 else 0
            if groups == 0:
                scales = b""
                codes = b""
                header["scales_bytes"] = 0
            else:
                padded_len = groups * self.group_size
                if padded_len != count:
                    padded = np.zeros(padded_len, dtype=np.float32)
                    padded[:count] = arr
                else:
                    padded = arr
                grouped = padded.reshape(groups, self.group_size)
                peaks = np.max(np.abs(grouped), axis=1)
                scales_np = np.where(peaks > 0.0, peaks / float(qmax), 1.0).astype("<f4")
                # Scale = absmax / (2^(q-1)-1); clip to signed range [-2^(q-1), 2^(q-1)-1].
                quant_2d = np.clip(
                    np.rint(grouped / scales_np[:, None]),
                    qmin,
                    qmax,
                ).astype(np.int8)
                quant = quant_2d.reshape(-1)[:count]
                scales = scales_np.tobytes(order="C")
                header["scales_bytes"] = len(scales)
                if bits == 8:
                    codes = quant.tobytes(order="C")
                else:
                    # Signed 4-bit two's-complement values [-8, 7], two nibbles per byte.
                    nibbles = (quant.astype(np.int16) & 0x0F).astype(np.uint8)
                    if len(nibbles) % 2:
                        nibbles = np.pad(nibbles, (0, 1))
                    codes = (nibbles[0::2] | (nibbles[1::2] << 4)).tobytes(order="C")

        h = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
        prefix = struct.pack("<I", len(h))
        raw = prefix + h + scales + codes
        encode_ms = (time.perf_counter() - enc_start) * 1000.0
        checksum = hashlib.sha256(raw).hexdigest()

        return EncodedPayload(
            raw=raw,
            codec=self.name,
            nbytes=len(raw),
            encode_ms=encode_ms,
            input_dtype=str(tensor.dtype),
            shape=shape,
            group_size=self.group_size,
            header_bytes=len(prefix) + len(h),
            scales_bytes=len(scales),
            data_bytes=len(codes),
            staging_ms=staging_ms,
            checksum=checksum,
            schema_version=1,
        )

    @staticmethod
    def decode(
        payload: EncodedPayload | bytes,
        device: str = "cpu",
        dtype=None,
        *,
        verify_checksum: bool = False,
    ) -> DecodeResult:
        import torch

        dec_start = time.perf_counter()
        expected_checksum = payload.checksum if isinstance(payload, EncodedPayload) else ""
        raw = payload.raw if isinstance(payload, EncodedPayload) else payload
        if len(raw) < 4:
            raise ValueError("Corrupt payload: shorter than 4-byte header length")

        checksum_verified = True
        if verify_checksum and expected_checksum:
            actual = hashlib.sha256(raw).hexdigest()
            checksum_verified = actual == expected_checksum
            if not checksum_verified:
                raise ValueError("Payload SHA-256 checksum mismatch")

        (nhead,) = struct.unpack_from("<I", raw, 0)
        offset = 4 + nhead
        if offset > len(raw):
            raise ValueError("Corrupt payload: header exceeds buffer length")
        head = json.loads(raw[4:offset])
        n = int(head["n"])
        group_size = int(head["group_size"])
        name = str(head["codec"])

        if name == "fp16":
            arr = np.frombuffer(raw, dtype="<f2", count=n, offset=offset).copy().astype(np.float32)
        else:
            groups = int(math.ceil(n / group_size)) if n > 0 else 0
            scales = np.frombuffer(raw, dtype="<f4", count=groups, offset=offset).copy()
            offset += 4 * groups
            if name == "int8":
                codes = np.frombuffer(raw, dtype=np.int8, count=n, offset=offset).copy()
            elif name == "int4":
                packed = np.frombuffer(raw, dtype=np.uint8, count=int(math.ceil(n / 2)), offset=offset)
                nibs = np.empty(len(packed) * 2, dtype=np.uint8)
                nibs[0::2] = packed & 0x0F
                nibs[1::2] = (packed >> 4) & 0x0F
                nibs = nibs[:n].astype(np.int16)
                codes = np.where(nibs >= 8, nibs - 16, nibs).astype(np.int8)
            else:
                raise ValueError(f"invalid payload codec {name}")
            if n > 0:
                arr = codes.astype(np.float32) * np.repeat(scales, group_size)[:n]
            else:
                arr = np.empty(0, dtype=np.float32)

        cpu_tensor = torch.from_numpy(arr.reshape(head["shape"]).copy())
        decode_ms = (time.perf_counter() - dec_start) * 1000.0

        # Separate staging to target device/dtype
        stage_start = time.perf_counter()
        target_dtype = dtype or torch.float32
        tensor = cpu_tensor.to(device=device, dtype=target_dtype)
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.synchronize()
        staging_ms = (time.perf_counter() - stage_start) * 1000.0

        return DecodeResult(
            tensor=tensor,
            decode_ms=decode_ms,
            staging_ms=staging_ms,
            checksum_verified=checksum_verified,
        )


def approx_payload_bytes(n: int, codec: str, group_size: int = 64, header_bytes: int = 0) -> int:
    """Accounting model matching manuscript Eqs. (8)-(9): B_q(N) and B_16(N)."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if codec == "fp16":
        return 2 * n + header_bytes
    if codec not in ("int8", "int4"):
        raise ValueError(codec)
    q = 8 if codec == "int8" else 4
    return math.ceil(n * q / 8) + 4 * math.ceil(n / group_size) + header_bytes


def compression_ratio(fp16_bytes: int, codec_bytes: int) -> float:
    """Actual serialized compression ratio rho_q(N) = B_16(N) / B_q(N) (Eq. 10)."""
    if fp16_bytes <= 0 or codec_bytes <= 0:
        raise ValueError("Byte counts must be positive")
    return float(fp16_bytes) / float(codec_bytes)


def asymptotic_compression_ratio(codec: str, group_size: int = 64) -> float:
    """Large-N asymptotic ratio 2 / (q/8 + 4/g) from Proposition 2 (Eq. 29)."""
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if codec == "fp16":
        return 1.0
    if codec == "int8":
        q = 8.0
    elif codec == "int4":
        q = 4.0
    else:
        raise ValueError(codec)
    return 2.0 / (q / 8.0 + 4.0 / float(group_size))


def predict_byte_reduction(
    n: int,
    codec: str,
    group_size: int = 64,
    header_bytes_q: int = 0,
    header_bytes_16: int = 0,
) -> bool:
    """Proposition 2 exact payload-reduction condition: B_q(N) < B_16(N)."""
    if codec == "fp16":
        return False
    bq = approx_payload_bytes(n, codec, group_size=group_size, header_bytes=header_bytes_q)
    b16 = approx_payload_bytes(n, "fp16", group_size=group_size, header_bytes=header_bytes_16)
    return bq < b16


def encode_token_return(token_id: int) -> bytes:
    """Serialize returned token ID as a 4-byte little-endian signed int32."""
    return struct.pack("<i", int(token_id))


def decode_token_return(raw: bytes) -> int:
    if len(raw) != 4:
        raise ValueError(f"Expected 4-byte token return payload, got {len(raw)}")
    return int(struct.unpack("<i", raw)[0])
