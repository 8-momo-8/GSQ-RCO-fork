#!/usr/bin/env python3
"""Convert a native NemoChonk/Breadchonk safetensors directory to the GGUF
layout loaded by the optimized nemochonk_nano extension.

The architecture and tensor names follow the reference NemoChonk-Nano model.
An existing GGUF pair (nemo-trunk.gguf / nemo-mtp.gguf) is used as the
metadata/tensor-layout template, while all weights and tokenizer data of the
new checkpoint are read from the source directory.

Usage:
  convert_safetensors_to_gguf.py SOURCE_DIR TEMPLATE_GGUF_DIR OUTPUT_DIR
                                  [--name NAME]
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

GGML_F32 = 0
GGML_Q8_0 = 8
GGML_MXFP4 = 39
SCALAR_FMT = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}


class GgufTemplate:
    """GGUF v3 metadata and tensor table, enough to serialize a header."""

    def __init__(self, path: Path):
        self.path = path
        self.f = open(path, "rb")
        magic = self.f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        self.version = self._u32()
        self.tensor_count = self._u64()
        self.kv_count = self._u64()
        self.meta = []
        for _ in range(self.kv_count):
            key = self._str()
            typ = self._u32()
            self.meta.append([key, typ, self._value(typ)])
        self.tensors = []
        for _ in range(self.tensor_count):
            name = self._str()
            nd = self._u32()
            dims = [self._u64() for _ in range(nd)]
            typ = self._u32()
            off = self._u64()
            self.tensors.append((name, dims, typ, off))
        pos = self.f.tell()
        self.data_off = (pos + 31) // 32 * 32
        self.f.close()
        self.f = None

    def _read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(self.path)
        return b

    def _u32(self):
        return struct.unpack("<I", self._read(4))[0]

    def _u64(self):
        return struct.unpack("<Q", self._read(8))[0]

    def _str(self):
        n = self._u64()
        return self._read(n).decode("utf-8")

    def _value(self, typ):
        if typ in SCALAR_FMT:
            fmt, size = SCALAR_FMT[typ]
            return struct.unpack(fmt, self._read(size))[0]
        if typ == 8:
            return self._str()
        if typ == 9:
            elem = self._u32()
            count = self._u64()
            return (elem, [self._value(elem) for _ in range(count)])
        raise ValueError(f"unsupported GGUF metadata type {typ}")

    def set_meta(self, key, typ, value):
        for item in self.meta:
            if item[0] == key:
                item[1] = typ
                item[2] = value
                return
        self.meta.append([key, typ, value])

    def serialize_header(self) -> bytes:
        out = bytearray()
        out += b"GGUF"
        out += struct.pack("<IQQ", self.version, len(self.tensors), len(self.meta))

        def put_str(s):
            b = s.encode("utf-8")
            out.extend(struct.pack("<Q", len(b)))
            out.extend(b)

        def put_val(t, v):
            if t in SCALAR_FMT:
                out.extend(struct.pack(SCALAR_FMT[t][0], v))
            elif t == 8:
                put_str(v)
            elif t == 9:
                elem, vals = v
                out.extend(struct.pack("<IQ", elem, len(vals)))
                for x in vals:
                    put_val(elem, x)
            else:
                raise ValueError(t)

        for key, typ, value in self.meta:
            put_str(key)
            out.extend(struct.pack("<I", typ))
            put_val(typ, value)
        for name, dims, typ, off in self.tensors:
            put_str(name)
            out.extend(struct.pack("<I", len(dims)))
            for d in dims:
                out.extend(struct.pack("<Q", d))
            out.extend(struct.pack("<IQ", typ, off))
        while len(out) % 32:
            out.append(0)
        return bytes(out)


class SafetensorsSource:
    def __init__(self, root: Path):
        self.root = root
        index = json.load(open(root / "consolidated.safetensors.index.json"))
        self.weight_map = index["weight_map"]
        self.headers = {}
        self.maps = {}
        for shard in sorted(set(self.weight_map.values())):
            f = open(root / shard, "rb")
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            self.headers[shard] = (header, 8 + n, f)
            self.maps[shard] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def tensor(self, name: str) -> np.ndarray:
        shard = self.weight_map[name]
        header, payload, _ = self.headers[shard]
        ent = header[name]
        start, end = ent["data_offsets"]
        dt = ent["dtype"]
        shape = tuple(ent["shape"])
        buf = self.maps[shard]
        if dt == "BF16":
            return np.frombuffer(buf, dtype="<u2", count=end // 2 - start // 2,
                                 offset=payload + start).reshape(shape)
        if dt == "F32":
            return np.frombuffer(buf, dtype="<f4", count=(end - start) // 4,
                                 offset=payload + start).reshape(shape)
        if dt == "U8":
            return np.frombuffer(buf, dtype=np.uint8, count=end - start,
                                 offset=payload + start).reshape(shape)
        raise ValueError(f"{name}: unsupported dtype {dt}")

    def shape(self, name: str):
        shard = self.weight_map[name]
        header, _, _ = self.headers[shard]
        return tuple(header[name]["shape"])


def bf16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def f32_tensor(src: SafetensorsSource, name: str) -> np.ndarray:
    arr = src.tensor(name)
    if arr.dtype == np.uint16:
        return bf16_to_f32(arr).reshape(arr.shape)
    if arr.dtype == np.float32:
        return np.array(arr, dtype=np.float32, copy=True)
    raise ValueError(f"{name}: expected BF16 or F32, got {arr.dtype}")


def reorder_rows(mat: np.ndarray, heads: int, steps: int, dim: int) -> np.ndarray:
    """Map safetensors [head, step, dim] rows to GGUF [step, head, dim] rows."""
    idx = np.arange(heads * steps * dim)
    step = idx // (heads * dim)
    rem = idx % (heads * dim)
    head = rem // dim
    d = rem % dim
    src_rows = head * (steps * dim) + step * dim + d
    return mat[src_rows]


def q8_block_bytes(f32: np.ndarray) -> bytes:
    rows, cols = f32.shape
    kb = cols // 32
    vals = f32.reshape(rows, kb, 32)
    amax = np.max(np.abs(vals), axis=2).astype(np.float32)
    raw_scale = amax / np.float32(127.0)
    d16 = raw_scale.astype(np.float16)
    scale = d16.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(scale > 0, np.float32(1.0) / scale, np.float32(0.0))
    inv = inv.astype(np.float32)
    q = np.rint(vals * inv[:, :, None]).astype(np.int32)
    q = np.clip(q, -127, 127).astype(np.int8)
    out = np.empty((rows, kb, 34), dtype=np.uint8)
    out[:, :, :2] = d16.view(np.uint16).astype("<u2").view(np.uint8).reshape(
        rows, kb, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out.tobytes()


def write_all(fd: int, data: bytes, offset: int):
    view = memoryview(data)
    pos = 0
    while pos < len(view):
        n = os.pwrite(fd, view[pos:], offset + pos)
        if n <= 0:
            raise OSError("short write")
        pos += n


def write_q8(fd: int, dst: int, src: SafetensorsSource, name: str,
             dims, order=None, chunk_rows=4096):
    u = src.tensor(name)
    assert u.dtype == np.uint16, (name, u.dtype)
    rows = dims[1]
    cols = dims[0]
    assert u.shape == (rows, cols), (name, u.shape, dims)
    kb = cols // 32
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        if order is None:
            uu = u[r0:r1]
        else:
            heads, steps, hd = order
            assert rows == heads * steps * hd
            idx = np.arange(r0, r1)
            step = idx // (heads * hd)
            rem = idx % (heads * hd)
            head = rem // hd
            d = rem % hd
            src_rows = head * (steps * hd) + step * hd + d
            uu = u[src_rows]
        f = bf16_to_f32(uu)
        data = q8_block_bytes(f)
        write_all(fd, data, dst + r0 * kb * 34)


def write_f32(fd: int, dst: int, src: SafetensorsSource, name: str,
              transform="identity", dims=None):
    arr = src.tensor(name)
    if arr.dtype == np.uint16:
        x = bf16_to_f32(arr).reshape(-1)
    elif arr.dtype == np.float32:
        x = np.array(arr, dtype=np.float32, copy=True).reshape(-1)
    else:
        raise ValueError((name, arr.dtype))
    x = x.astype(np.float32)
    if transform == "identity":
        y = x
    elif transform == "sigmoid":
        y = (np.float32(1.0) / (np.float32(1.0) + np.exp(-x))).astype(np.float32)
    elif transform == "two_sigmoid":
        y = (np.float32(2.0) * (np.float32(1.0) /
             (np.float32(1.0) + np.exp(-x)))).astype(np.float32)
    elif transform == "neg_exp":
        y = (-np.exp(x)).astype(np.float32)
    elif transform == "mix_diag":
        r = np.array(x, dtype=np.float32)
        diag = (np.float32(1.0) - np.float32(0.1) *
                (np.float32(1.0) / (np.float32(1.0) + np.exp(r)))).astype(np.float32)
        y = np.zeros(9, dtype=np.float32)
        y[0], y[4], y[8] = diag
    else:
        raise ValueError(transform)
    data = y.astype("<f4").tobytes()
    if dims is not None:
        count = 1
        for d in dims:
            count *= d
        assert len(y) == count, (name, len(y), dims)
    write_all(fd, data, dst)


def write_conv(fd: int, dst: int, src: SafetensorsSource, layer: int):
    q = f32_tensor(src, f"layers.{layer}.attention.q_conv1d.weight")
    k = f32_tensor(src, f"layers.{layer}.attention.k_conv1d.weight")
    v = f32_tensor(src, f"layers.{layer}.attention.v_conv1d.weight")
    assert q.shape == (3072, 4) and k.shape == (9216, 4) and v.shape == (4608, 4)
    k = reorder_rows(k, 24, 3, 128)
    v = reorder_rows(v, 24, 3, 64)
    out = np.concatenate([q, k, v], axis=0).astype("<f4")
    assert out.shape == (16896, 4)
    write_all(fd, out.tobytes(), dst)


def pack_expert(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    rows, half_bytes = w.shape
    blocks = half_bytes // 16
    q = w.reshape(rows, blocks, 16)
    a = q[:, :, :8]
    c = q[:, :, 8:]
    out = np.empty((rows, blocks, 17), dtype=np.uint8)
    out[:, :, 0] = s
    out[:, :, 1::2] = (a & 0x0F) | ((c & 0x0F) << 4)
    out[:, :, 2::2] = (a >> 4) | (c & 0xF0)
    return out


def write_experts(fd: int, dst: int, src: SafetensorsSource, prefix: str,
                  up: bool, total_bytes: int):
    if up:
        rows, k = 4096, 768
    else:
        rows, k = 768, 4096
    blocks = k // 32
    expert_bytes = rows * blocks * 17
    assert expert_bytes * 512 == total_bytes, (prefix, up, expert_bytes * 512, total_bytes)
    for e in range(512):
        if up:
            w = src.tensor(f"{prefix}.experts.{e}.w1.weight")
            s = src.tensor(f"{prefix}.experts.{e}.w1.weight_scale")
        else:
            w = src.tensor(f"{prefix}.experts.{e}.w2.weight")
            s = src.tensor(f"{prefix}.experts.{e}.w2.weight_scale")
        assert w.shape == (rows, k // 2) and s.shape == (rows, blocks)
        packed = pack_expert(w, s)
        write_all(fd, packed.tobytes(), dst + e * expert_bytes)


def parse_pattern(pattern: str):
    blocks = []
    pos = 0
    while pos < len(pattern):
        if pattern[pos] not in "M*":
            raise ValueError(f"bad hybrid_layer_pattern at {pos}")
        src = pos
        mixer = pattern[pos]
        pos += 1
        ffn = "none"
        if pos < len(pattern) and pattern[pos] in "-E":
            ffn = "dense" if pattern[pos] == "-" else "moe"
            pos += 1
        blocks.append((src, "gdp" if mixer == "M" else "mqa", ffn))
    return blocks


class Converter:
    def __init__(self, src: SafetensorsSource, params, template_path: Path,
                 out_path: Path, name: str):
        self.src = src
        self.params = params
        self.template = GgufTemplate(template_path)
        self.template.set_meta("general.name", 8, name)
        chat_template = src.root / "chat_template.jinja"
        if chat_template.is_file():
            self.template.set_meta("tokenizer.chat_template", 8,
                                   chat_template.read_text(encoding="utf-8"))
        self.out_path = out_path
        self.header = self.template.serialize_header()
        # Replacing strings can change the header size; keep the payload
        # aligned after the serialized header instead of the template offset.
        self.data_off = len(self.header)
        self.out_fd = None

    def open_output(self):
        self.out_fd = os.open(self.out_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        write_all(self.out_fd, self.header, 0)

    def finish_output(self, total_data: int):
        end = (self.data_off + total_data + 31) // 32 * 32
        os.ftruncate(self.out_fd, end)
        os.close(self.out_fd)
        self.out_fd = None

    def tensor_size(self, dims, typ):
        count = 1
        for d in dims:
            count *= d
        if typ == GGML_F32:
            return count * 4
        if typ == GGML_Q8_0:
            assert count % 32 == 0
            return count // 32 * 34
        if typ == GGML_MXFP4:
            assert count % 32 == 0
            return count // 32 * 17
        raise ValueError(typ)


def convert_trunk(src: SafetensorsSource, params, template_path: Path,
                  out_path: Path, name: str):
    blocks = parse_pattern(params["hybrid_layer_pattern"])
    conv = Converter(src, params, template_path, out_path, name)
    conv.open_output()
    total = 0
    t0 = time.time()
    for name_t, dims, typ, off in conv.template.tensors:
        dst = conv.data_off + off
        size = conv.tensor_size(dims, typ)
        total = max(total, off + size)
        if name_t == "token_embd.weight":
            write_q8(conv.out_fd, dst, src, "tok_embeddings.weight", dims)
        elif name_t == "output.weight":
            write_q8(conv.out_fd, dst, src, "output.weight", dims)
        elif name_t == "output_norm.weight":
            write_f32(conv.out_fd, dst, src, "norm.weight", dims=dims)
        elif name_t == "hc_head_read.weight":
            write_f32(conv.out_fd, dst, src, "wide_residual_readout.read_logit",
                      "sigmoid", dims)
        elif name_t.startswith("blk."):
            parts = name_t.split(".", 2)
            bi = int(parts[1])
            leaf = parts[2]
            layer, mixer, ffn = blocks[bi]
            pre = f"layers.{layer}"
            if leaf == "attn_norm.weight":
                write_f32(conv.out_fd, dst, src, f"{pre}.attention_norm.weight", dims=dims)
            elif leaf == "hc_attn_read.weight":
                write_f32(conv.out_fd, dst, src,
                          f"{pre}.attention_connection.reader.read_logit", "sigmoid", dims)
            elif leaf == "hc_attn_write.weight":
                write_f32(conv.out_fd, dst, src,
                          f"{pre}.attention_connection.writer.write_logit", "two_sigmoid", dims)
            elif leaf == "hc_attn_mix.weight":
                write_f32(conv.out_fd, dst, src,
                          f"{pre}.attention_connection.writer.discount.retention_logit",
                          "mix_diag", dims)
            elif leaf == "attn_q.weight":
                write_q8(conv.out_fd, dst, src, f"{pre}.attention.wq.weight", dims)
            elif leaf == "attn_k.weight":
                order = (24, 3, 128) if mixer == "gdp" else None
                write_q8(conv.out_fd, dst, src, f"{pre}.attention.wk.weight", dims, order)
            elif leaf == "attn_v.weight":
                order = (24, 3, 64) if mixer == "gdp" else None
                write_q8(conv.out_fd, dst, src, f"{pre}.attention.wv.weight", dims, order)
            elif leaf == "attn_gate.weight":
                write_q8(conv.out_fd, dst, src, f"{pre}.attention.wo_gate.weight", dims)
            elif leaf == "attn_output.weight":
                write_q8(conv.out_fd, dst, src, f"{pre}.attention.wo.weight", dims)
            elif leaf == "ssm_alpha.weight":
                write_q8(conv.out_fd, dst, src, f"{pre}.attention.w_decay.weight", dims)
            elif leaf == "ssm_beta.weight":
                write_q8(conv.out_fd, dst, src, f"{pre}.attention.w_beta.weight",
                         dims, (24, 3, 1))
            elif leaf == "ssm_conv1d.weight":
                write_conv(conv.out_fd, dst, src, layer)
            elif leaf == "ssm_a.weight":
                write_f32(conv.out_fd, dst, src, f"{pre}.attention.decay.A_log",
                          "neg_exp", dims)
            elif leaf == "ssm_dt.bias":
                write_f32(conv.out_fd, dst, src, f"{pre}.attention.decay.dt_bias", dims=dims)
            elif leaf == "ssm_norm.weight":
                write_f32(conv.out_fd, dst, src, f"{pre}.attention.o_norm.weight", dims=dims)
            elif leaf == "indexer.attn_k.weight":
                write_q8(conv.out_fd, dst, src, f"{pre}.attention.indexer.wk.weight", dims)
            elif leaf == "indexer.attn_q_b.weight":
                write_q8(conv.out_fd, dst, src, f"{pre}.attention.indexer.wq_b.weight", dims)
            elif leaf == "indexer.k_norm.weight":
                write_f32(conv.out_fd, dst, src,
                          f"{pre}.attention.indexer.k_norm.weight", dims=dims)
            elif leaf == "indexer.k_norm.bias":
                write_f32(conv.out_fd, dst, src,
                          f"{pre}.attention.indexer.k_norm.bias", dims=dims)
            elif leaf == "indexer.q_norm.weight":
                write_f32(conv.out_fd, dst, src,
                          f"{pre}.attention.indexer.q_input_norm.weight", dims=dims)
            elif leaf == "indexer.q_norm.bias":
                write_f32(conv.out_fd, dst, src,
                          f"{pre}.attention.indexer.q_input_norm.bias", dims=dims)
            elif leaf == "indexer.proj.weight":
                write_f32(conv.out_fd, dst, src,
                          f"{pre}.attention.indexer.weights_proj.weight", dims=dims)
            else:
                ffn_layer = layer + 1 if ffn == "dense" else layer
                fpre = f"layers.{ffn_layer}"
                if leaf == "ffn_norm.weight":
                    write_f32(conv.out_fd, dst, src, f"{fpre}.ffn_norm.weight", dims=dims)
                elif leaf == "hc_ffn_read.weight":
                    write_f32(conv.out_fd, dst, src,
                              f"{fpre}.ffn_connection.reader.read_logit", "sigmoid", dims)
                elif leaf == "hc_ffn_write.weight":
                    write_f32(conv.out_fd, dst, src,
                              f"{fpre}.ffn_connection.writer.write_logit", "two_sigmoid", dims)
                elif leaf == "hc_ffn_mix.weight":
                    write_f32(conv.out_fd, dst, src,
                              f"{fpre}.ffn_connection.writer.discount.retention_logit",
                              "mix_diag", dims)
                elif leaf == "ffn_up.weight":
                    write_q8(conv.out_fd, dst, src, f"{fpre}.ffn.ffn.w1.weight", dims)
                elif leaf == "ffn_down.weight":
                    write_q8(conv.out_fd, dst, src, f"{fpre}.ffn.ffn.w2.weight", dims)
                elif leaf == "hc_moe_read.weight":
                    write_f32(conv.out_fd, dst, src,
                              f"{fpre}.shortcut_moe_reader.read_logit", "sigmoid", dims)
                elif leaf == "ffn_pre_exp_norm.weight":
                    write_f32(conv.out_fd, dst, src,
                              f"{fpre}.shortcut_moe_pre_norm.weight", dims=dims)
                elif leaf == "ffn_gate_inp.weight":
                    write_f32(conv.out_fd, dst, src, f"{fpre}.gate.weight", dims=dims)
                elif leaf == "exp_probs_b.bias":
                    write_f32(conv.out_fd, dst, src, f"{fpre}.router_biases", dims=dims)
                elif leaf == "ffn_latent_down.weight":
                    write_q8(conv.out_fd, dst, src,
                             f"{fpre}.routed_expert_down_proj.weight", dims)
                elif leaf == "ffn_latent_up.weight":
                    write_q8(conv.out_fd, dst, src,
                             f"{fpre}.routed_expert_up_proj.weight", dims)
                elif leaf == "ffn_routed_norm.weight":
                    write_f32(conv.out_fd, dst, src,
                              f"{fpre}.routed_expert_norm.weight", dims=dims)
                elif leaf == "ffn_up_shexp.weight":
                    write_q8(conv.out_fd, dst, src, f"{fpre}.shared_experts.w1.weight", dims)
                elif leaf == "ffn_down_shexp.weight":
                    write_q8(conv.out_fd, dst, src, f"{fpre}.shared_experts.w2.weight", dims)
                elif leaf == "ffn_up_exps.weight":
                    write_experts(conv.out_fd, dst, src, fpre, True, size)
                elif leaf == "ffn_down_exps.weight":
                    write_experts(conv.out_fd, dst, src, fpre, False, size)
                else:
                    raise KeyError(f"unhandled tensor {name_t}")
        else:
            raise KeyError(f"unhandled tensor {name_t}")
        if typ == GGML_MXFP4:
            print(f"  {name_t}: done ({time.time()-t0:.1f}s)", flush=True)
    conv.finish_output(total)
    print(f"trunk -> {out_path} tensors={len(conv.template.tensors)} "
          f"data={total} elapsed={time.time()-t0:.1f}s", flush=True)


def convert_mtp(src: SafetensorsSource, params, template_path: Path,
                out_path: Path, name: str):
    conv = Converter(src, params, template_path, out_path, name)
    conv.open_output()
    pre = "mtp_layers.0"
    total = 0
    t0 = time.time()
    for name_t, dims, typ, off in conv.template.tensors:
        dst = conv.data_off + off
        size = conv.tensor_size(dims, typ)
        total = max(total, off + size)
        assert name_t.startswith("blk.40.")
        leaf = name_t[len("blk.40."):]
        if leaf == "attn_q.weight":
            write_q8(conv.out_fd, dst, src, f"{pre}.attention.wq.weight", dims)
        elif leaf == "attn_k.weight":
            write_q8(conv.out_fd, dst, src, f"{pre}.attention.wk.weight", dims)
        elif leaf == "attn_v.weight":
            write_q8(conv.out_fd, dst, src, f"{pre}.attention.wv.weight", dims)
        elif leaf == "attn_output.weight":
            write_q8(conv.out_fd, dst, src, f"{pre}.attention.wo.weight", dims)
        elif leaf == "attn_norm.weight":
            write_f32(conv.out_fd, dst, src, f"{pre}.attention_norm.weight", dims=dims)
        elif leaf == "ffn_norm.weight":
            write_f32(conv.out_fd, dst, src, f"{pre}.ffn_norm.weight", dims=dims)
        elif leaf == "indexer.attn_k.weight":
            write_q8(conv.out_fd, dst, src, f"{pre}.attention.indexer.wk.weight", dims)
        elif leaf == "indexer.attn_q_b.weight":
            write_q8(conv.out_fd, dst, src, f"{pre}.attention.indexer.wq_b.weight", dims)
        elif leaf == "indexer.k_norm.weight":
            write_f32(conv.out_fd, dst, src,
                      f"{pre}.attention.indexer.k_norm.weight", dims=dims)
        elif leaf == "indexer.k_norm.bias":
            write_f32(conv.out_fd, dst, src,
                      f"{pre}.attention.indexer.k_norm.bias", dims=dims)
        elif leaf == "indexer.q_norm.weight":
            write_f32(conv.out_fd, dst, src,
                      f"{pre}.attention.indexer.q_input_norm.weight", dims=dims)
        elif leaf == "indexer.q_norm.bias":
            write_f32(conv.out_fd, dst, src,
                      f"{pre}.attention.indexer.q_input_norm.bias", dims=dims)
        elif leaf == "indexer.proj.weight":
            write_f32(conv.out_fd, dst, src,
                      f"{pre}.attention.indexer.weights_proj.weight", dims=dims)
        elif leaf == "nextn.eh_proj.weight":
            write_q8(conv.out_fd, dst, src, "mtp_linear.weight", dims)
        elif leaf == "nextn.enorm.weight":
            write_f32(conv.out_fd, dst, src, "mtp_norm_e.weight", dims=dims)
        elif leaf == "nextn.hnorm.weight":
            write_f32(conv.out_fd, dst, src, "mtp_norm_h.weight", dims=dims)
        elif leaf == "nextn.shared_head_norm.weight":
            write_f32(conv.out_fd, dst, src, "mtp_norm.weight", dims=dims)
        elif leaf == "ffn_pre_exp_norm.weight":
            write_f32(conv.out_fd, dst, src,
                      f"{pre}.shortcut_moe_pre_norm.weight", dims=dims)
        elif leaf == "ffn_gate_inp.weight":
            write_f32(conv.out_fd, dst, src, f"{pre}.gate.weight", dims=dims)
        elif leaf == "exp_probs_b.bias":
            write_f32(conv.out_fd, dst, src, f"{pre}.router_biases", dims=dims)
        elif leaf == "ffn_latent_down.weight":
            write_q8(conv.out_fd, dst, src,
                     f"{pre}.routed_expert_down_proj.weight", dims)
        elif leaf == "ffn_latent_up.weight":
            write_q8(conv.out_fd, dst, src,
                     f"{pre}.routed_expert_up_proj.weight", dims)
        elif leaf == "ffn_routed_norm.weight":
            write_f32(conv.out_fd, dst, src,
                      f"{pre}.routed_expert_norm.weight", dims=dims)
        elif leaf == "ffn_up_shexp.weight":
            write_q8(conv.out_fd, dst, src, f"{pre}.shared_experts.w1.weight", dims)
        elif leaf == "ffn_down_shexp.weight":
            write_q8(conv.out_fd, dst, src, f"{pre}.shared_experts.w2.weight", dims)
        elif leaf == "ffn_up_exps.weight":
            write_experts(conv.out_fd, dst, src, pre, True, size)
        elif leaf == "ffn_down_exps.weight":
            write_experts(conv.out_fd, dst, src, pre, False, size)
        else:
            raise KeyError(f"unhandled MTP tensor {name_t}")
        if typ == GGML_MXFP4:
            print(f"  {name_t}: done ({time.time()-t0:.1f}s)", flush=True)
    conv.finish_output(total)
    print(f"mtp -> {out_path} tensors={len(conv.template.tensors)} "
          f"data={total} elapsed={time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("template", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--name", default="breadchonk-nano-95b")
    args = ap.parse_args()
    params = json.load(open(args.source / "params.json"))
    args.output.mkdir(parents=True, exist_ok=True)
    src = SafetensorsSource(args.source)
    convert_trunk(src, params, args.template / "nemo-trunk.gguf",
                  args.output / "nemo-trunk.gguf", args.name)
    convert_mtp(src, params, args.template / "nemo-mtp.gguf",
                args.output / "nemo-mtp.gguf", args.name)


if __name__ == "__main__":
    main()
