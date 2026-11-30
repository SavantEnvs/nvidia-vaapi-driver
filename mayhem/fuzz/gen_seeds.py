#!/usr/bin/env python3
"""Write the seed inputs for the nv-decode-<codec> targets (format: mayhem/fuzz/nv_decode_fuzzer.c).

Run from the repo root: python3 mayhem/fuzz/gen_seeds.py. The output is committed; build.sh does not
run this. Buffer-type selectors index the per-codec kBufs table in the harness.
"""
import os
import struct

# codec: (picture-param sel, slice-param sel, slice-data sel, extra buffer sels)
CODECS = {
    "jpeg": (0, 3, 4, [1, 2]),
    "vc1": (0, 1, 2, [3]),
    "av1": (0, 1, 2, []),
    "hevc": (0, 2, 3, [1]),
    "vp9": (0, 1, 2, []),
    "vp8": (0, 3, 4, [1, 2]),
    "h264": (0, 2, 3, [1]),
    "mpeg2": (0, 2, 3, [1]),
}


def hdr(prof=0, flags=0, w=48, h=32, nsurf=3, rt=0):
    return struct.pack("<BBHHBB", prof, flags, w, h, nsurf, rt)


def create(sel, data):
    return bytes([0, sel]) + struct.pack("<H", len(data)) + data


def slice_param(size, offset=0):
    return struct.pack("<III", size, offset, 0)


def payload(codec, n, salt):
    start = {"vc1": b"\x00\x00\x01\x0d", "jpeg": b"", "hevc": b"\x26\x01", "h264": b"\x65\x88"}.get(codec, b"")
    body = bytes(((i * 37 + salt) & 0xFF) for i in range(n))
    return (start + body)[:n]


def pic_param(codec):
    if codec == "jpeg":
        # 64x48, one component (id 1, 1x1 sampling, quant table 0)
        return struct.pack("<HH", 64, 48) + bytes([1, 1, 1, 0]) + bytes(254 * 4) + bytes([1])
    if codec == "vc1":
        # three reference surface ids, sequence_fields (profile 0 = Simple), coded 64x48
        return struct.pack("<IIIIHH", 0, 0, 0, 0, 64, 48) + bytes(48)
    return struct.pack("<HH", 64, 48) + bytes(60)


def picture(codec, sels, salt, n=48):
    pic, sp, sd, extra = sels
    out = create(pic, pic_param(codec))
    for e in extra:
        out += create(e, bytes(((i + salt) & 0x7F) for i in range(64)))
    sp_bytes = slice_param(n)
    if codec == "jpeg":
        # h/v position, components[0] = {selector 1, dc 0, ac 0}, num_components 1, restart 0, num_mcus 12
        sp_bytes += struct.pack("<II", 0, 0) + bytes([1, 0, 0]) + bytes(9) + struct.pack("<BxHI", 1, 0, 12)
    out += create(sp, sp_bytes) + create(sd, payload(codec, n, salt)) + b"\x01"
    return out


def main():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    for codec, sels in CODECS.items():
        d = os.path.join(root, "nv-decode-" + codec, "testsuite")
        os.makedirs(d, exist_ok=True)
        seeds = {
            "one-picture": hdr() + picture(codec, sels, 1),
            "two-pictures": hdr() + picture(codec, sels, 2) + b"\x02\x01" + picture(codec, sels, 3, 64),
            "profile1-reuse": hdr(prof=1, nsurf=35, rt=1) + picture(codec, sels, 4)
            + b"\x02\x05" + picture(codec, sels, 5) + b"\x03\x00\x04\x01" + b"\x02\x02" + picture(codec, sels, 6),
            "caps-unsupported": hdr(flags=1) + picture(codec, sels, 7),
        }
        for name, data in seeds.items():
            with open(os.path.join(d, name + ".bin"), "wb") as f:
                f.write(data)


if __name__ == "__main__":
    main()
