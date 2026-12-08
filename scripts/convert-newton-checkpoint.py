#!/usr/bin/env python3
"""Safe, reproducible converter from newton-neural PR #8 NeDO checkpoints (.pt)
to browser-ready NEDW v2 binary weights (.nedw) + JSON manifest, and safe
extractor for PR #8 golden parity fixtures (without pickle.load or PyTorch).

Supported checkpoints (Apache-2.0, The Newton Developers):
  - nedo_rigid.pt      (SHA-256: 1fd90fe10844e9aa858500e9fa2243c9273fc727d7dcd8e10f8027f074fad4be)
  - nedo_deformable.pt (SHA-256: 11fa281bfa2ab8ab1f95cc37f8f547c54a741297f90e9ccb58b104c077806005)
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

UPSTREAM_REPO = "https://github.com/newton-physics/newton-neural/pull/8"
UPSTREAM_COMMIT = "64911417bcb9b3fcd5105087c52ba47da4ac3733"

KNOWN_CHECKPOINTS = {
    "rigid": {
        "sha256": "1fd90fe10844e9aa858500e9fa2243c9273fc727d7dcd8e10f8027f074fad4be",
        "out_stem": "nedo-rigid-pr8",
        "model_kind": 1,  # rigid
        "input_size": 42,
        "width": 192,
        "depth": 1,
        "vector_size": 6,
        "scale_size": 2,
        "history_window": 3,
        "scale_response": 1,  # log_reciprocal
        "initial_scale": 1e-4,
        "initial_rotational_scale": 1e-4,
        "scale_carry_ratio": 1e8,
        "source_path": "newton_neural/_src/nedo/weights/nedo_rigid.pt",
    },
    "deformable-local": {
        "sha256": "11fa281bfa2ab8ab1f95cc37f8f547c54a741297f90e9ccb58b104c077806005",
        "out_stem": "nedo-deformable-local-pr8",
        "model_kind": 2,  # deformable-local
        "input_size": 9,
        "width": 96,
        "depth": 1,
        "vector_size": 3,
        "scale_size": 1,
        "history_window": 1,
        "scale_response": 0,  # original
        "initial_scale": 1e-4,
        "initial_rotational_scale": 0.0,
        "scale_carry_ratio": 0.0,
        "source_path": "newton_neural/_src/nedo/weights/nedo_deformable.pt",
    },
}

MAGIC = b"NEDW"
FORMAT_VERSION_V2 = 2
HEADER_BYTES_V2 = 64
DTYPE_FP32 = 0
DTYPE_FP16 = 1


def canonical_tensors(input_size: int, width: int, vector_size: int, scale_size: int) -> list[tuple[str, tuple[int, ...]]]:
    return [
        ("input_encoder.0.weight", (width, input_size)),
        ("input_encoder.0.bias", (width,)),
        ("input_encoder.2.weight", (width, width)),
        ("input_encoder.2.bias", (width,)),
        ("blocks.0.norm1.weight", (width,)),
        ("blocks.0.norm1.bias", (width,)),
        ("blocks.0.projection.weight", (width, width)),
        ("blocks.0.projection.bias", (width,)),
        ("blocks.0.norm2.weight", (width,)),
        ("blocks.0.norm2.bias", (width,)),
        ("blocks.0.mlp.0.weight", (4 * width, width)),
        ("blocks.0.mlp.0.bias", (4 * width,)),
        ("blocks.0.mlp.2.weight", (width, 4 * width)),
        ("blocks.0.mlp.2.bias", (width,)),
        ("output_norm.weight", (width,)),
        ("output_norm.bias", (width,)),
        ("direction_head.0.weight", (width, width)),
        ("direction_head.0.bias", (width,)),
        ("direction_head.2.weight", (vector_size, width)),
        ("direction_head.2.bias", (vector_size,)),
        ("scale_head.0.weight", (width, width)),
        ("scale_head.0.bias", (width,)),
        ("scale_head.2.weight", (scale_size, width)),
        ("scale_head.2.bias", (scale_size,)),
    ]


def float32_to_float16_bits(val: float) -> int:
    """IEEE-754 round-to-nearest-even float32 -> float16 uint16."""
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    sign = (bits >> 16) & 0x8000
    exp = ((bits >> 23) & 0xFF) - 127
    frac = bits & 0x7FFFFF

    if exp == 128:
        return sign | 0x7C00 | (0x0200 if frac else 0)
    if exp > 15:
        return sign | 0x7C00
    if exp >= -14:
        round_bit = 1 << 12
        lsb = (frac >> 13) & 1
        rounded = frac + (round_bit - 1) + lsb
        if rounded >= (1 << 23):
            exp += 1
            rounded = 0
            if exp > 15:
                return sign | 0x7C00
        return sign | ((exp + 15) << 10) | (rounded >> 13)
    if exp >= -24:
        shift = -14 - exp
        mant = 0x800000 | frac
        half = 1 << (shift + 12)
        lsb = (mant >> (shift + 13)) & 1
        rounded = (mant + (half - 1) + lsb) >> (shift + 13)
        return sign | rounded
    return sign


def parse_checkpoint_tensors(pkl_bytes: bytes, expected: list[tuple[str, tuple[int, ...]]]) -> dict[str, dict]:
    ops = list(pickletools.genops(pkl_bytes))
    expected_map = dict(expected)
    tensors: dict[str, dict] = {}
    i = 0
    while i < len(ops):
        op, arg, _ = ops[i]
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE") and arg in expected_map:
            name = arg
            storage_id = None
            ints: list[int] = []
            j = i + 1
            while j < len(ops):
                op2, arg2, _ = ops[j]
                if op2.name in ("SHORT_BINUNICODE", "BINUNICODE"):
                    if arg2 in expected_map or arg2 == "_metadata":
                        break
                    if arg2.isdigit() and storage_id is None:
                        storage_id = arg2
                elif op2.name in ("BININT", "BININT1", "BININT2"):
                    ints.append(int(arg2))
                j += 1
            if storage_id is None or len(ints) < 3:
                raise ValueError(f"Failed to parse tensor metadata for {name}: ints={ints}")
            expected_shape = expected_map[name]
            ndim = len(expected_shape)
            numel = ints[0]
            offset = ints[1]
            shape = tuple(ints[2 : 2 + ndim])
            if shape != expected_shape:
                raise ValueError(f"Shape mismatch for {name}: got {shape}, expected {expected_shape}")
            if offset != 0:
                raise ValueError(f"Non-zero storage offset {offset} for {name}")
            if numel != math.prod(shape):
                raise ValueError(f"Numel mismatch for {name}: {numel} != {math.prod(shape)}")
            tensors[name] = {"storage_id": storage_id, "shape": list(shape), "numel": numel}
            i = j
            continue
        i += 1

    if len(tensors) != len(expected):
        missing = [n for n, _ in expected if n not in tensors]
        raise ValueError(f"Missing tensors: {missing}")
    return tensors


def pack_nedw_v2(
    payload: bytes,
    dtype_code: int,
    spec: dict,
    param_count: int,
) -> bytes:
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    # 64-byte little-endian NEDW v2 header:
    # 0..32:  same layout as v1 (magic, version=2, dtype, width, depth, paramCount, initialScale, crc32)
    # 32..36: u32 modelKind (0=deformable-v1, 1=rigid, 2=deformable-local)
    # 36..40: u32 inputSize
    # 40..44: u32 vectorSize
    # 44..48: u32 scaleSize
    # 48..52: u32 historyWindow
    # 52..56: u32 scaleResponse (0=original, 1=log_reciprocal)
    # 56..60: f32 initialRotationalScale
    # 60..64: f32 scaleCarryRatio
    header = struct.pack(
        "<4sIIIIIfIIIIIIIff",
        MAGIC,
        FORMAT_VERSION_V2,
        dtype_code,
        spec["width"],
        spec["depth"],
        param_count,
        float(spec["initial_scale"]),
        crc,
        spec["model_kind"],
        spec["input_size"],
        spec["vector_size"],
        spec["scale_size"],
        spec["history_window"],
        spec["scale_response"],
        float(spec["initial_rotational_scale"]),
        float(spec["scale_carry_ratio"]),
    )
    assert len(header) == HEADER_BYTES_V2
    return header + payload


def convert_checkpoint(kind: str, input_path: Path, out_dir: Path, verify_sha256: bool = True) -> None:
    spec = KNOWN_CHECKPOINTS[kind]
    raw_pt = input_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_pt).hexdigest()
    if verify_sha256 and actual_sha256 != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {kind}: got {actual_sha256}, expected {spec['sha256']}")

    expected = canonical_tensors(spec["input_size"], spec["width"], spec["vector_size"], spec["scale_size"])

    with zipfile.ZipFile(input_path, "r") as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]
        byteorder = zf.read(f"{prefix}byteorder").decode("ascii").strip()
        if byteorder != "little":
            raise ValueError(f"Unsupported byteorder: {byteorder}")

        tensor_meta = parse_checkpoint_tensors(zf.read(pkl_name), expected)
        fp32_chunks: list[bytes] = []
        fp16_u16: list[int] = []
        manifest_tensors: list[dict] = []
        elem_offset = 0

        for name, shape in expected:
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
                    "shape": list(shape),
                    "numel": numel,
                    "elementOffset": elem_offset,
                    "fp32ByteOffset": HEADER_BYTES_V2 + elem_offset * 4,
                    "fp16ByteOffset": HEADER_BYTES_V2 + elem_offset * 2,
                }
            )
            elem_offset += numel

    fp32_payload = b"".join(fp32_chunks)
    fp16_payload = struct.pack(f"<{len(fp16_u16)}H", *fp16_u16)

    fp32_bin = pack_nedw_v2(fp32_payload, DTYPE_FP32, spec, elem_offset)
    fp16_bin = pack_nedw_v2(fp16_payload, DTYPE_FP16, spec, elem_offset)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = spec["out_stem"]
    fp32_path = out_dir / f"{stem}.fp32.nedw"
    fp16_path = out_dir / f"{stem}.fp16.nedw"
    manifest_path = out_dir / f"{stem}.manifest.json"

    fp32_path.write_bytes(fp32_bin)
    fp16_path.write_bytes(fp16_bin)

    manifest = {
        "format": "NEDW",
        "version": FORMAT_VERSION_V2,
        "kind": kind,
        "license": "Apache-2.0",
        "upstream": {
            "repository": UPSTREAM_REPO,
            "commit": UPSTREAM_COMMIT,
            "sourcePath": spec["source_path"],
            "sourceSha256": actual_sha256,
        },
        "network": {
            "modelKind": kind,
            "inputSize": spec["input_size"],
            "width": spec["width"],
            "depth": spec["depth"],
            "vectorSize": spec["vector_size"],
            "scaleSize": spec["scale_size"],
            "historyWindow": spec["history_window"],
            "scaleResponse": "log_reciprocal" if spec["scale_response"] == 1 else "original",
            "initialScale": spec["initial_scale"],
            "initialRotationalScale": spec["initial_rotational_scale"],
            "scaleCarryRatio": spec["scale_carry_ratio"],
            "paramCount": elem_offset,
            "layerNormEps": 1e-5,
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
    print(f"Wrote {fp32_path} ({len(fp32_bin)} B), {fp16_path} ({len(fp16_bin)} B), {elem_offset} params")


def _safe_eval_torch_pickle(zf: zipfile.ZipFile, prefix: str, pkl_bytes: bytes):
    """Minimal safe stack evaluator for PyTorch weights_only dict/tensor pickles (no code execution)."""
    STORAGE_DTYPES = {
        "FloatStorage": ("<f", 4),
        "DoubleStorage": ("<d", 8),
        "LongStorage": ("<q", 8),
        "IntStorage": ("<i", 4),
        "BoolStorage": ("<?", 1),
        "ByteStorage": ("<B", 1),
    }

    def decode_storage(dtype_name: str, storage_id: str, numel: int):
        fmt, item_sz = STORAGE_DTYPES[dtype_name]
        raw = zf.read(f"{prefix}data/{storage_id}")
        count = len(raw) // item_sz
        vals = list(struct.unpack(f"<{count}{fmt[1]}", raw))
        return {"__storage__": True, "dtype": dtype_name, "data": vals[:numel]}

    stack: list = []
    memo: dict[int, object] = {}
    mark = object()

    for op, arg, _ in pickletools.genops(pkl_bytes):
        name = op.name
        if name in ("PROTO", "FRAME"):
            continue
        elif name == "STOP":
            break
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name == "MARK":
            stack.append(mark)
        elif name in ("SHORT_BINUNICODE", "BINUNICODE", "BININT", "BININT1", "BININT2", "BINFLOAT", "LONG1", "INT"):
            stack.append(arg)
        elif name == "NEWTRUE":
            stack.append(True)
        elif name == "NEWFALSE":
            stack.append(False)
        elif name == "NONE":
            stack.append(None)
        elif name == "GLOBAL":
            stack.append(("__global__", arg))
        elif name == "STACK_GLOBAL":
            attr = stack.pop()
            mod = stack.pop()
            stack.append(("__global__", f"{mod}.{attr}"))
        elif name == "BINPUT":
            memo[arg] = stack[-1]
        elif name == "LONG_BINPUT":
            memo[arg] = stack[-1]
        elif name == "BINGET":
            stack.append(memo[arg])
        elif name == "LONG_BINGET":
            stack.append(memo[arg])
        elif name == "TUPLE":
            items = []
            while stack[-1] is not mark:
                items.append(stack.pop())
            stack.pop()
            stack.append(tuple(reversed(items)))
        elif name == "TUPLE1":
            stack.append((stack.pop(),))
        elif name == "TUPLE2":
            b, a = stack.pop(), stack.pop()
            stack.append((a, b))
        elif name == "TUPLE3":
            c, b, a = stack.pop(), stack.pop(), stack.pop()
            stack.append((a, b, c))
        elif name == "BINPERSID":
            pid = stack.pop()
            # ('storage', ('__global__', 'torch.FloatStorage'), '0', 'cpu', numel)
            dtype_global = pid[1][1]
            dtype_name = dtype_global.replace(" ", ".").split(".")[-1]
            storage_id = pid[2]
            numel = pid[4]
            stack.append(decode_storage(dtype_name, storage_id, numel))
        elif name == "REDUCE":
            args = stack.pop()
            func = stack.pop()
            fn_name = func[1] if isinstance(func, tuple) and func[0] == "__global__" else str(func)
            if "_rebuild_tensor_v2" in fn_name:
                storage, offset, shape, stride = args[0], args[1], args[2], args[3]
                data = storage["data"]
                # Extract contiguous slice following stride if needed
                if len(shape) == 0:
                    flat = [data[offset]]
                else:
                    def gather(dim: int, base: int, out: list):
                        if dim == len(shape) - 1:
                            s = stride[dim]
                            for k in range(shape[dim]):
                                out.append(data[base + k * s])
                        else:
                            s = stride[dim]
                            for k in range(shape[dim]):
                                gather(dim + 1, base + k * s, out)
                    flat = []
                    gather(0, offset, flat)
                stack.append({"shape": list(shape), "dtype": storage["dtype"], "data": flat})
            elif "OrderedDict" in fn_name:
                stack.append({})
            else:
                raise ValueError(f"Unsupported pickle REDUCE callable: {fn_name}")
        elif name == "SETITEM":
            v = stack.pop()
            k = stack.pop()
            stack[-1][k] = v
        elif name == "SETITEMS":
            items = []
            while stack[-1] is not mark:
                items.append(stack.pop())
            stack.pop()
            items.reverse()
            d = stack[-1]
            for idx in range(0, len(items), 2):
                d[items[idx]] = items[idx + 1]
        elif name == "APPEND":
            v = stack.pop()
            stack[-1].append(v)
        elif name == "APPENDS":
            items = []
            while stack[-1] is not mark:
                items.append(stack.pop())
            stack.pop()
            items.reverse()
            stack[-1].extend(items)
        else:
            raise ValueError(f"Unhandled pickle opcode: {name} ({arg})")
    return stack[-1]


def extract_parity_fixture(pt_path: Path, out_json: Path) -> None:
    with zipfile.ZipFile(pt_path, "r") as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]
        parsed = _safe_eval_torch_pickle(zf, prefix, zf.read(pkl_name))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(parsed, indent=2) + "\n")
    print(f"Extracted parity fixture {out_json} ({out_json.stat().st_size} B)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Convert a newton-neural checkpoint to NEDW v2")
    p_conv.add_argument("kind", choices=list(KNOWN_CHECKPOINTS.keys()))
    p_conv.add_argument("input", type=Path)
    p_conv.add_argument("--out-dir", type=Path, default=Path("assets/weights"))
    p_conv.add_argument("--no-verify-sha256", action="store_true")

    p_fix = sub.add_parser("fixture", help="Extract a parity .pt file to JSON safely")
    p_fix.add_argument("input", type=Path)
    p_fix.add_argument("output", type=Path)

    args = parser.parse_args()
    if args.cmd == "convert":
        convert_checkpoint(args.kind, args.input, args.out_dir, verify_sha256=not args.no_verify_sha256)
    elif args.cmd == "fixture":
        extract_parity_fixture(args.input, args.output)


if __name__ == "__main__":
    main()
