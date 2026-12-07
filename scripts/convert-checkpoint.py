#!/usr/bin/env python3
"""Safe, reproducible converter from upstream NeDO PyTorch checkpoint (.pt) to browser .nedw binary.

Does NOT call pickle.load() or require PyTorch. Parses archive/data.pkl opcodes safely via
stdlib pickletools, verifies input SHA-256 and exact tensor shapes, and writes:
  - <out_dir>/nedo-2026-12-05.fp32.nedw
  - <out_dir>/nedo-2026-12-05.fp16.nedw
  - <out_dir>/nedo-2026-12-05.manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickletools
import struct
import zipfile
import zlib
from pathlib import Path

EXPECTED_INPUT_SHA256 = "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f"
UPSTREAM_REPO = "https://github.com/zhojyu/nedo"
UPSTREAM_COMMIT = "df8f8945dabcc45cb35e5b664cddb71f00b40c61"

# Canonical tensor order and expected shapes for LearnedOptimizer(width=96, depth=1)
CANONICAL_TENSORS: list[tuple[str, tuple[int, ...]]] = [
    ("input_encoder.0.weight", (96, 9)),
    ("input_encoder.0.bias", (96,)),
    ("input_encoder.2.weight", (96, 96)),
    ("input_encoder.2.bias", (96,)),
    ("blocks.0.norm1.weight", (96,)),
    ("blocks.0.norm1.bias", (96,)),
    ("blocks.0.projection.weight", (96, 96)),
    ("blocks.0.projection.bias", (96,)),
    ("blocks.0.norm2.weight", (96,)),
    ("blocks.0.norm2.bias", (96,)),
    ("blocks.0.mlp.0.weight", (384, 96)),
    ("blocks.0.mlp.0.bias", (384,)),
    ("blocks.0.mlp.2.weight", (96, 384)),
    ("blocks.0.mlp.2.bias", (96,)),
    ("output_norm.weight", (96,)),
    ("output_norm.bias", (96,)),
    ("direction_head.0.weight", (96, 96)),
    ("direction_head.0.bias", (96,)),
    ("direction_head.2.weight", (3, 96)),
    ("direction_head.2.bias", (3,)),
    ("scale_head.0.weight", (96, 96)),
    ("scale_head.0.bias", (96,)),
    ("scale_head.2.weight", (3, 96)),
    ("scale_head.2.bias", (3,)),
]

MAGIC = b"NEDW"
FORMAT_VERSION = 1
DTYPE_FP32 = 0
DTYPE_FP16 = 1


def float32_to_float16_bits(val: float) -> int:
    """IEEE-754 round-to-nearest-even float32 -> float16 uint16."""
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    sign = (bits >> 16) & 0x8000
    exp = ((bits >> 23) & 0xFF) - 127
    frac = bits & 0x7FFFFF

    if exp == 128:  # Inf / NaN
        return sign | 0x7C00 | (0x0200 if frac else 0)
    if exp > 15:  # Overflow -> Inf
        return sign | 0x7C00
    if exp >= -14:  # Normalized
        # Round to nearest even
        round_bit = 1 << 12
        lsb = (frac >> 13) & 1
        rounded = frac + (round_bit - 1) + lsb
        if rounded >= (1 << 23):
            exp += 1
            rounded = 0
            if exp > 15:
                return sign | 0x7C00
        return sign | ((exp + 15) << 10) | (rounded >> 13)
    if exp >= -24:  # Subnormal
        shift = -14 - exp
        mant = (0x800000 | frac)
        half = 1 << (shift + 12)
        lsb = (mant >> (shift + 13)) & 1
        rounded = (mant + (half - 1) + lsb) >> (shift + 13)
        return sign | rounded
    return sign


def parse_checkpoint_metadata(pkl_bytes: bytes) -> tuple[dict[str, dict], dict]:
    """Extract tensor storage IDs, shapes, and network config safely without unpickling."""
    ops = list(pickletools.genops(pkl_bytes))
    tensors: dict[str, dict] = {}
    config: dict[str, float | int] = {}

    i = 0
    while i < len(ops):
        op, arg, _ = ops[i]
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE") and arg in dict(CANONICAL_TENSORS):
            name = arg
            # Find storage id, numel, shape tuple inside the following opcodes before next tensor
            storage_id = None
            ints: list[int] = []
            j = i + 1
            while j < len(ops):
                op2, arg2, _ = ops[j]
                if op2.name in ("SHORT_BINUNICODE", "BINUNICODE"):
                    if arg2 in dict(CANONICAL_TENSORS) or arg2 == "_metadata":
                        break
                    if arg2.isdigit() and storage_id is None:
                        storage_id = arg2
                elif op2.name in ("BININT", "BININT1", "BININT2"):
                    ints.append(int(arg2))
                j += 1
            if storage_id is None or len(ints) < 3:
                raise ValueError(f"Failed to parse tensor metadata for {name}: ints={ints}")
            # Pattern from torch._utils._rebuild_tensor_v2: [numel, offset, *shape, *stride]
            expected_shape = dict(CANONICAL_TENSORS)[name]
            ndim = len(expected_shape)
            numel = ints[0]
            offset = ints[1]
            shape = tuple(ints[2 : 2 + ndim])
            if shape != expected_shape:
                raise ValueError(f"Shape mismatch for {name}: got {shape}, expected {expected_shape}")
            if offset != 0:
                raise ValueError(f"Unexpected non-zero storage offset {offset} for {name}")
            if numel != math.prod(shape):
                raise ValueError(f"Numel mismatch for {name}: {numel} != {math.prod(shape)}")
            tensors[name] = {"storage_id": storage_id, "shape": list(shape), "numel": numel}
            i = j
            continue

        if op.name in ("SHORT_BINUNICODE", "BINUNICODE") and arg in ("width", "depth", "initial_scale"):
            if i + 1 < len(ops):
                next_op, next_arg, _ = ops[i + 1]
                if next_op.name in ("BININT", "BININT1", "BININT2", "BINFLOAT"):
                    config[arg] = next_arg
        i += 1

    if len(tensors) != len(CANONICAL_TENSORS):
        missing = [n for n, _ in CANONICAL_TENSORS if n not in tensors]
        raise ValueError(f"Missing tensors in checkpoint: {missing}")
    return tensors, config


def pack_nedw(
    payload: bytes,
    dtype_code: int,
    width: int,
    depth: int,
    param_count: int,
    initial_scale: float,
) -> bytes:
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    # 32-byte little-endian header:
    # 0..4:   magic 'NEDW'
    # 4..8:   u32 version (1)
    # 8..12:  u32 dtype (0=fp32, 1=fp16)
    # 12..16: u32 width (96)
    # 16..20: u32 depth (1)
    # 20..24: u32 paramCount (113574)
    # 24..28: f32 initialScale (1e-4)
    # 28..32: u32 payloadCrc32
    header = struct.pack(
        "<4sIIIIIfI",
        MAGIC,
        FORMAT_VERSION,
        dtype_code,
        width,
        depth,
        param_count,
        initial_scale,
        crc,
    )
    assert len(header) == 32
    return header + payload


def convert(input_path: Path, out_dir: Path, verify_sha256: bool = True) -> None:
    raw_pt = input_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_pt).hexdigest()
    if verify_sha256 and actual_sha256 != EXPECTED_INPUT_SHA256:
        raise ValueError(
            f"Input SHA-256 mismatch!\n  got:      {actual_sha256}\n  expected: {EXPECTED_INPUT_SHA256}"
        )

    with zipfile.ZipFile(input_path, "r") as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]
        byteorder = zf.read(f"{prefix}byteorder").decode("ascii").strip()
        if byteorder != "little":
            raise ValueError(f"Unsupported checkpoint byteorder: {byteorder}")

        tensor_meta, net_config = parse_checkpoint_metadata(zf.read(pkl_name))
        width = int(net_config.get("width", 96))
        depth = int(net_config.get("depth", 1))
        initial_scale = float(net_config.get("initial_scale", 1e-4))
        if width != 96 or depth != 1:
            raise ValueError(f"Unexpected network config: {net_config}")

        fp32_chunks: list[bytes] = []
        fp16_u16: list[int] = []
        manifest_tensors: list[dict] = []
        elem_offset = 0

        for name, expected_shape in CANONICAL_TENSORS:
            info = tensor_meta[name]
            blob = zf.read(f"{prefix}data/{info['storage_id']}")
            numel = info["numel"]
            if len(blob) != numel * 4:
                raise ValueError(f"Blob size mismatch for {name}: {len(blob)} != {numel * 4}")
            floats = struct.unpack(f"<{numel}f", blob)
            for v in floats:
                if not math.isfinite(v):
                    raise ValueError(f"Non-finite weight in {name}: {v}")
                fp16_u16.append(float32_to_float16_bits(v))
            fp32_chunks.append(blob)
            manifest_tensors.append(
                {
                    "name": name,
                    "shape": list(expected_shape),
                    "numel": numel,
                    "elementOffset": elem_offset,
                    "fp32ByteOffset": 32 + elem_offset * 4,
                    "fp16ByteOffset": 32 + elem_offset * 2,
                }
            )
            elem_offset += numel

    fp32_payload = b"".join(fp32_chunks)
    fp16_payload = struct.pack(f"<{len(fp16_u16)}H", *fp16_u16)

    fp32_bin = pack_nedw(fp32_payload, DTYPE_FP32, width, depth, elem_offset, initial_scale)
    fp16_bin = pack_nedw(fp16_payload, DTYPE_FP16, width, depth, elem_offset, initial_scale)

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "nedo-2026-12-05.fp32.nedw"
    fp16_path = out_dir / "nedo-2026-12-05.fp16.nedw"
    manifest_path = out_dir / "nedo-2026-12-05.manifest.json"

    fp32_path.write_bytes(fp32_bin)
    fp16_path.write_bytes(fp16_bin)

    manifest = {
        "format": "NEDW",
        "version": FORMAT_VERSION,
        "checkpoint": "2026-12-05",
        "license": "Apache-2.0",
        "upstream": {
            "repository": UPSTREAM_REPO,
            "commit": UPSTREAM_COMMIT,
            "sourcePath": "checkpoints/2026-12-05.pt",
            "sourceSha256": actual_sha256,
        },
        "network": {
            "width": width,
            "depth": depth,
            "initialScale": initial_scale,
            "paramCount": elem_offset,
            "layerNormEps": 1e-5,
            "minLogScale": -20.0,
        },
        "artifacts": {
            "fp32": {
                "file": fp32_path.name,
                "byteLength": len(fp32_bin),
                "sha256": hashlib.sha256(fp32_bin).hexdigest(),
                "payloadCrc32": zlib.crc32(fp32_payload) & 0xFFFFFFFF,
            },
            "fp16": {
                "file": fp16_path.name,
                "byteLength": len(fp16_bin),
                "sha256": hashlib.sha256(fp16_bin).hexdigest(),
                "payloadCrc32": zlib.crc32(fp16_payload) & 0xFFFFFFFF,
            },
        },
        "tensors": manifest_tensors,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {fp32_path} ({len(fp32_bin)} B)")
    print(f"Wrote {fp16_path} ({len(fp16_bin)} B)")
    print(f"Wrote {manifest_path} ({elem_offset} params)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Path to upstream checkpoints/2026-12-05.pt")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("assets/weights"),
        help="Output directory for .nedw files and manifest",
    )
    parser.add_argument("--no-verify-sha256", action="store_true")
    args = parser.parse_args()
    convert(args.input, args.out_dir, verify_sha256=not args.no_verify_sha256)


if __name__ == "__main__":
    main()
