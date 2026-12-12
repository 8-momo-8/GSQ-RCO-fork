"""DEPRECATED — DO NOT RUN. LOSSY TEST SCRIPT.

This script decoded the native I8 G4-vperm packs and requantized them to Q8_0
(or F16 with `CONV_F16=1`), losing 0.56–0.68 % relative RMS. It existed only
because the GGUF-only engine rejects the native I8 storage. The converted
GGUFs were deleted on 2026-12-12 and must not be recreated. The project
requires native engine support with no model conversion. Kept only as
historical evidence.

Convert Ciru MASTERCLASS packed shards to a standard GGUF loadable by the
qwen4exp GGUF engine (which already has proven XDNA NPU offload).

- Metadata/KV: raw-copied from UD-Q4_K_XL shard 1 (tokenizer included),
  patched: qwen4exp.block_count=40, drop nextn_predict_layers + split.* +
  quantize.imatrix.* (blk.40 MTP tensors are not in Ciru's shards).
- Tensors: copied raw from Ciru winner/PLE shards, except the 201 I8
  "G4-vperm" packs, which are decoded (g4_dense_dec_grp_le4 layout:
  32-row groups, per-256-tile code words + packed tier indices, NF4-like
  codebook x tier gain 2^(-t/4) x f32 row scale), inverse-Hadamard H256
  per 256-block undone, and requantized to standard Q8_0.
"""
import mmap
import os
import struct
import sys
import time

sys.path.insert(0, '/nix/store/9ssj9zy5nl7wm9jxzn65iykdq6mm3xpc-python3.14-numpy-2.5.3/lib/python3.14/site-packages')
sys.path.insert(0, '/home/mo/ai/gufolab/GSQ-RCO-fork/tools/gufo')
import numpy as np
from gguf import GGML_TYPE_BLOCK, parse_gguf

BOOK = np.array([-127, -99, -79, -61, -46, -32, -19, -6, 6, 19, 32, 46, 61, 79, 99, 127],
                dtype=np.float32)
GAIN = np.array([2.0 ** (-t / 4) for t in range(16)], dtype=np.float32)
IDX256 = np.arange(256)
AR8 = np.arange(8) * 4

UD1 = '/home/mo/ai/Qwen4-UD-Q4_K_XL-uncensored/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
UD2 = '/home/mo/ai/Qwen4-UD-Q4_K_XL-uncensored/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf'
CIRU = '/home/mo/ai/ciru-uncensored/parameter/winner-v5e-core-00001-of-00002.gguf'
PLE = '/home/mo/ai/ciru-uncensored/parameter/ple-00002-of-00002.gguf'
import os as _os
F16_MODE = _os.environ.get('CONV_F16') == '1'
OUT = ('/home/mo/ai/ciru-masterclass-gguf/Qwen4-35B-A3B-Ciru-MASTERCLASS-F16.gguf'
       if F16_MODE else
       '/home/mo/ai/ciru-masterclass-gguf/Qwen4-35B-A3B-Ciru-MASTERCLASS.gguf')

DROP_KEYS = {'split.no', 'split.count', 'split.tensors.count',
             'qwen4exp.nextn_predict_layers'}
# value sizes for skip: tag -> byte width (scalar tags)
TAG_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read_kv_raw(path):
    """Return list of (key, tag, raw_value_bytes) preserving exact encoding."""
    with open(path, 'rb') as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        assert data[0:4] == b'GGUF'
        pos = 8
        n_tensors, n_kv = struct.unpack_from('<QQ', data, pos)
        pos += 16

        def rdstr(p):
            n = struct.unpack_from('<Q', data, p)[0]
            p += 8
            return data[p:p + n].decode('utf-8', 'replace'), p + n

        def skip(p, tag):
            if tag == 8:
                n = struct.unpack_from('<Q', data, p)[0]
                return p + 8 + n
            if tag == 9:
                et = struct.unpack_from('<I', data, p)[0]
                n = struct.unpack_from('<Q', data, p + 4)[0]
                p += 12
                for _ in range(n):
                    p = skip(p, et)
                return p
            return p + TAG_SIZE[tag]

        out = []
        for _ in range(n_kv):
            key, pos = rdstr(pos)
            tag = struct.unpack_from('<I', data, pos)[0]
            pos += 4
            vstart = pos
            pos = skip(pos, tag)
            out.append((key, tag, bytes(data[vstart:pos])))
        return out


def encode_value(tag, val):
    fmt = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f',
           7: '<B', 10: '<Q', 11: '<q', 12: '<d'}[tag]
    return struct.pack(fmt, val)


def tensor_map(path):
    m = parse_gguf(path)
    return m, {t['name']: t for t in m['tensors']}


def decode_g4_chunk(pack, rows0, nrows, cols):
    """pack: uint8 array [groups_total, grp_bytes] (memmap view). rows0 multiple of 32."""
    tiles = cols // 256
    groups = nrows // 32
    g0 = rows0 // 32
    a = pack[g0:g0 + groups]
    codes = a[:, :tiles * 4224].reshape(groups, tiles, 4224)
    words = codes.view('<u4').reshape(groups, tiles, 33, 32)
    tiers = words[:, :, 32, :]
    tier_idx = ((tiers[:, :, :, None] >> AR8) & 15)
    scales = a[:, tiles * 4224:].copy().view('<f4').reshape(groups, 32)
    cw = words[:, :, :32, :]
    b = cw.view('<u1').reshape(groups, tiles, 8, 4, 32, 4)
    b = b.transpose(0, 1, 2, 4, 3, 5).reshape(groups, tiles, 8, 32, 16)
    gain = GAIN[tier_idx] * scales[:, None, :, None]          # [g,tile,lane,sb]
    gain = gain.transpose(0, 1, 3, 2)[:, :, :, :, None]       # [g,tile,sb,lane,1]
    out = np.empty((groups, tiles, 8, 32, 32), dtype=np.float32)
    out[..., :16] = BOOK[b & 15] * gain
    out[..., 16:] = BOOK[(b >> 4) & 15] * gain
    return out.transpose(0, 3, 1, 2, 4).reshape(nrows, cols)


def had_inv_inplace(x):
    """Inverse (self-inverse) normalized FWHT per 256-block over last dim. x: (...,256).
    In-place reshape-pair stages (kernel butterfly order); no fancy indexing."""
    for b in (4, 3, 2, 1, 0, 5, 6, 7):
        step = 1 << b
        v = x.reshape(x.shape[:-1] + (256 // (2 * step), 2, step))
        u = v[..., 0, :].copy()
        w = v[..., 1, :].copy()
        v[..., 0, :] = u + w
        v[..., 1, :] = u - w
    x *= (1.0 / 16.0)
    return x


def quantize_q8_0(vals):
    """vals: (rows, cols) float32 -> bytes of Q8_0 blocks (f16 scale + 32xi8)."""
    rows, cols = vals.shape
    v = vals.reshape(rows, cols // 32, 32)
    amax = np.abs(v).max(axis=2)
    scale = (amax / 127.0).astype(np.float32)
    inv = np.where(scale > 0, 1.0 / np.where(scale > 0, scale, 1.0), 0.0)
    codes = np.clip(np.rint(v * inv[:, :, None]), -127, 127).astype(np.int8)
    out = np.empty((rows, cols // 32, 34), dtype=np.uint8)
    out[:, :, 0:2] = scale.astype('<f2').view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 2:34] = codes.view(np.uint8)
    return out.tobytes()


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    t_start = time.time()

    # UD tensor dims (ne order) for I8 targets
    _, ud1 = tensor_map(UD1)
    _, ud2 = tensor_map(UD2)
    ud = {**ud1, **ud2}

    ciru_info, ciru = tensor_map(CIRU)
    ple_info, ple = tensor_map(PLE)
    tensors = []  # (name, ne_dims, type_id, source) source: ('raw', path, abs_off, nbytes) | ('g4', path, abs_off, rows, cols)
    for t in ciru_info['tensors']:
        name = t['name']
        abs_off = ciru_info['data_offset'] + t['offset']
        ne = list(reversed(t['shape']))
        n_elems = 1
        for d in ne:
            n_elems *= d
        bs, ts = GGML_TYPE_BLOCK[t['type']] if t['type'] in GGML_TYPE_BLOCK else (1, 1)
        nbytes = n_elems // bs * ts if t['type'] != 24 else n_elems  # I8: 1 elem/byte
        if t['type'] == 24:
            une = list(reversed(ud[name]['shape']))
            cols = une[0]
            rows = 1
            for d in une[1:]:
                rows *= d
            tensors.append((name, une, 1 if F16_MODE else 8, ('g4', CIRU, abs_off, rows, cols)))
        else:
            tensors.append((name, ne, t['type'], ('raw', CIRU, abs_off, nbytes)))
    for t in ple_info['tensors']:
        ne = list(reversed(t['shape']))
        n_elems = 1
        for d in ne:
            n_elems *= d
        bs, ts = GGML_TYPE_BLOCK[t['type']]
        tensors.append((t['name'], ne, t['type'],
                        ('raw', PLE, ple_info['data_offset'] + t['offset'], n_elems // bs * ts)))

    # KV from UD1, patched
    kv = []
    for key, tag, raw in read_kv_raw(UD1):
        if key in DROP_KEYS or key.startswith('quantize.imatrix.'):
            continue
        if key == 'qwen4exp.block_count':
            raw = encode_value(tag, 40)
        if key in ('qwen4exp.attention.compress_ratios', 'qwen4exp.attention.recurrent_layers'):
            et = struct.unpack_from('<I', raw, 0)[0]
            n = struct.unpack_from('<Q', raw, 4)[0]
            esz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
            raw = raw[:4] + struct.pack('<Q', n - 1) + raw[12:12 + (n - 1) * esz]
        kv.append((key, tag, raw))
    # ensure no nextn key
    assert all(k != 'qwen4exp.nextn_predict_layers' for k, _, _ in kv)

    if only:
        tensors = [t for t in tensors if only in t[0]]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    align = 32

    # header size: compute to know data offset alignment
    def kv_bytes():
        b = bytearray()
        for key, tag, raw in kv:
            kb = key.encode('utf-8')
            b += struct.pack('<Q', len(kb)) + kb
            b += struct.pack('<I', tag) + raw
        return bytes(b)

    def ti_bytes(offsets):
        b = bytearray()
        for (name, ne, typ, _), off in zip(tensors, offsets):
            nb = name.encode('utf-8')
            b += struct.pack('<Q', len(nb)) + nb
            b += struct.pack('<I', len(ne))
            for d in ne:
                b += struct.pack('<Q', d)
            b += struct.pack('<I', typ)
            b += struct.pack('<Q', off)
        return bytes(b)

    # sizes first (offsets depend only on sizes)
    sizes = []
    for name, ne, typ, src in tensors:
        if src[0] == 'raw':
            sizes.append(src[3])
        else:
            rows, cols = src[3], src[4]
            sizes.append(rows * cols * 2 if F16_MODE else rows * (cols // 32) * 34)
    offsets = []
    acc = 0
    for s in sizes:
        acc = (acc + align - 1) // align * align
        offsets.append(acc)
        acc += s

    header = bytearray()
    header += b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(kv))
    header += kv_bytes()
    # tensor infos after kv; data starts aligned. Offset values in TI are
    # relative to data start; compute data start from sizes of header+TI.
    ti_len = len(ti_bytes(offsets))
    data_start = (len(header) + ti_len + align - 1) // align * align

    with open(OUT, 'wb') as fout:
        fout.write(header)
        fout.write(ti_bytes(offsets))
        fout.write(b'\0' * (data_start - len(header) - ti_len))
        assert fout.tell() == data_start

        files = {}
        mmaps = {}
        for (name, ne, typ, src), off, size in zip(tensors, offsets, sizes):
            pad = off - (fout.tell() - data_start)
            if pad > 0:
                fout.write(b'\0' * pad)
            assert fout.tell() - data_start == off, (name, fout.tell() - data_start, off)
            if src[0] == 'raw':
                _, path, abs_off, nb = src
                if path not in files:
                    files[path] = open(path, 'rb')
                f = files[path]
                f.seek(abs_off)
                left = nb
                while left:
                    chunk = f.read(min(left, 1 << 24))
                    fout.write(chunk)
                    left -= len(chunk)
            else:
                _, path, abs_off, rows, cols = src
                if path not in mmaps:
                    mm = mmap.mmap(os.open(path, os.O_RDONLY), 0, access=mmap.ACCESS_READ)
                    mmaps[path] = mm
                mm = mmaps[path]
                tiles = cols // 256
                grp_bytes = tiles * 4224 + 128
                groups_total = rows // 32
                pack = np.frombuffer(mm, dtype=np.uint8, count=groups_total * grp_bytes,
                                     offset=abs_off).reshape(groups_total, grp_bytes)
                CH = 8192
                for r0 in range(0, rows, CH):
                    n = min(CH, rows - r0)
                    vals = decode_g4_chunk(pack, r0, n, cols)
                    vals = vals.reshape(n, cols // 256, 256)
                    had_inv_inplace(vals)
                    if F16_MODE:
                        fout.write(vals.reshape(n, cols).astype('<f2').tobytes())
                    else:
                        fout.write(quantize_q8_0(vals.reshape(n, cols)))
            print(f'{name}: wrote {size} bytes ({time.time()-t_start:.0f}s)', flush=True)

    print(f'DONE {OUT} tensors={len(tensors)} size={os.path.getsize(OUT)} elapsed={time.time()-t_start:.0f}s')


if __name__ == '__main__':
    main()
