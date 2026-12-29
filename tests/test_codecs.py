import math
import pytest
import torch
from paces.codecs import (
    ActivationCodec,
    approx_payload_bytes,
    asymptotic_compression_ratio,
    compression_ratio,
    decode_token_return,
    encode_token_return,
    predict_byte_reduction,
)


@pytest.mark.parametrize("name,tol", [("fp16", 0.005), ("int8", 0.08), ("int4", 1.5)])
@pytest.mark.parametrize("shape", [(1, 1, 65), (1, 8, 64), (2, 9, 7), (1, 1, 1), (2, 17, 1536)])
def test_roundtrip(name, tol, shape):
    torch.manual_seed(5)
    x = torch.randn(shape, dtype=torch.float32)
    enc = ActivationCodec(name, 64).encode(x)
    result = ActivationCodec.decode(enc, device="cpu", verify_checksum=True)
    assert tuple(result.tensor.shape) == shape
    assert enc.nbytes == len(enc.raw)
    assert enc.nbytes == enc.header_bytes + enc.scales_bytes + enc.data_bytes
    assert result.checksum_verified
    assert result.tensor.isfinite().all()
    assert torch.max(torch.abs(result.tensor - x)) <= tol
    assert enc.nbytes == approx_payload_bytes(x.numel(), name, group_size=64, header_bytes=enc.header_bytes)
    assert enc.encode_ms >= 0.0 and enc.staging_ms >= 0.0
    assert result.decode_ms >= 0.0 and result.staging_ms >= 0.0


def test_fp16_exact_on_fp16_tensor():
    x = torch.tensor([-100.0, 0.0, 1.0, 0.3125], dtype=torch.float16)
    y = ActivationCodec.decode(ActivationCodec("fp16").encode(x), dtype=torch.float16).tensor
    assert torch.equal(x, y)


def test_zero_tensor_scales():
    x = torch.zeros((2, 9, 17))
    for name in ("int4", "int8"):
        y = ActivationCodec.decode(ActivationCodec(name).encode(x)).tensor
        assert torch.count_nonzero(y) == 0


def test_int4_signed_extremes():
    x = torch.tensor([-8.0, -7.0, -1.0, 0.0, 1.0, 7.0, 8.0])
    y = ActivationCodec.decode(ActivationCodec("int4", group_size=64).encode(x)).tensor
    assert y[0] < 0 and y[-1] > 0


def test_checksum_tamper_detected():
    x = torch.randn((1, 4, 32))
    enc = ActivationCodec("int8", 16).encode(x)
    corrupted = enc.__class__(
        raw=enc.raw[:-1] + bytes([enc.raw[-1] ^ 0xFF]),
        codec=enc.codec,
        nbytes=enc.nbytes,
        encode_ms=enc.encode_ms,
        input_dtype=enc.input_dtype,
        checksum=enc.checksum,
    )
    with pytest.raises(ValueError, match="checksum"):
        ActivationCodec.decode(corrupted, verify_checksum=True)


def test_proposition2_byte_reduction_and_ratios():
    # Small tensor: scales + header can eliminate saving
    assert not predict_byte_reduction(n=4, codec="int8", group_size=64, header_bytes_q=120, header_bytes_16=110)
    # Large tensor: both int8 and int4 strictly reduce serialized bytes
    assert predict_byte_reduction(n=1536, codec="int8", group_size=64, header_bytes_q=120, header_bytes_16=110)
    assert predict_byte_reduction(n=1536, codec="int4", group_size=64, header_bytes_q=120, header_bytes_16=110)
    # Asymptotic ratios strictly below ideal 2x / 4x due to FP32 scales (4/g)
    assert asymptotic_compression_ratio("int8", 64) == pytest.approx(2.0 / (1.0 + 4.0 / 64.0))
    assert asymptotic_compression_ratio("int4", 64) == pytest.approx(2.0 / (0.5 + 4.0 / 64.0))
    assert asymptotic_compression_ratio("int4", 64) < 4.0
    assert compression_ratio(1000, 500) == pytest.approx(2.0)


def test_token_return_framing():
    raw = encode_token_return(42195)
    assert len(raw) == 4
    assert decode_token_return(raw) == 42195
    with pytest.raises(ValueError):
        decode_token_return(b"\x00\x01")


def test_property_based_codec_invariants():
    hypothesis = pytest.importorskip("hypothesis")
    st = hypothesis.strategies

    @hypothesis.given(
        d0=st.integers(min_value=1, max_value=3),
        d1=st.integers(min_value=1, max_value=9),
        d2=st.integers(min_value=1, max_value=67),
        codec=st.sampled_from(["fp16", "int8", "int4"]),
        group_size=st.sampled_from([8, 16, 64]),
    )
    @hypothesis.settings(max_examples=25, deadline=None)
    def _check(d0, d1, d2, codec, group_size):
        x = torch.randn((d0, d1, d2), dtype=torch.float32)
        enc = ActivationCodec(codec, group_size=group_size).encode(x)
        dec = ActivationCodec.decode(enc, device="cpu", verify_checksum=True)
        assert tuple(dec.tensor.shape) == (d0, d1, d2)
        assert enc.nbytes == len(enc.raw)
        assert enc.nbytes == approx_payload_bytes(x.numel(), codec, group_size=group_size, header_bytes=enc.header_bytes)
        assert dec.tensor.isfinite().all()

    _check()

