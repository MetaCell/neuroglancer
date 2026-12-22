#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "imagecodecs",
# ]
# ///

# @license
# Copyright 2026 Google Inc.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This file generates the inputs of
# src/datasource/zarr/codec/tiff_strips/decode.spec.ts: the strips of one
# image, LZW-compressed one strip at a time as a TIFF writer stores them, and
# laid end to end as a byte range of the file would read them.
#
# The cases mimic the Opera Phenix TIFFs written by Revvity Acapella, whose
# virtual chunk references are made from object sizes alone, without reading
# each file's IFD, so that a reference may run past the last strip:
#
#   expected.bin                  the decoded image, uint16 little endian
#   lzw_exact.bin                 the strips and nothing else
#   lzw_trailing.bin              the strips, then bytes standing for the IFD
#   lzw_malformed_trailing.bin    as above, with the end-of-information code
#                                 of the last strip overwritten
#
# This should be run from within the testdata/ directory.

import json
import pathlib

import imagecodecs
import numpy as np

HEIGHT = 200
WIDTH = 160
ROWS_PER_STRIP = 48
TRAILING_BYTES = 2053

CLEAR = 256
EOI = 257


def end_of_information_bit(data: bytes) -> int:
    """Return the bit offset of the end-of-information code of a strip."""
    bit = 0
    width = 9
    next_code = 258
    first = True
    while bit + width <= len(data) * 8:
        code = int.from_bytes(data[bit >> 3 : (bit >> 3) + 3].ljust(3, b"\0"), "big")
        code = (code >> (24 - (bit & 7) - width)) & ((1 << width) - 1)
        if code == EOI:
            return bit
        bit += width
        if code == CLEAR:
            width = 9
            next_code = 258
            first = True
            continue
        if first:
            first = False
            continue
        next_code += 1
        if next_code >= (1 << width) - 1 and width < 12:
            width += 1
    raise ValueError("no end-of-information code")


def main() -> None:
    out_dir = pathlib.Path("codec/tiff_strips")
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    background = 400 + 3 * x + 2 * y
    image = rng.poisson(background).astype("<u2")
    strips = [
        imagecodecs.lzw_encode(image[row : row + ROWS_PER_STRIP].tobytes())
        for row in range(0, HEIGHT, ROWS_PER_STRIP)
    ]
    # imagecodecs adds a zero byte after an end-of-information code that ends
    # on a byte boundary; the decoder must step over it to the next strip.
    if not any(
        len(strip) * 8 - end_of_information_bit(strip) > 12 for strip in strips[:-1]
    ):
        raise ValueError("no strip but the last has a padding byte")
    trailing = rng.integers(0, 256, TRAILING_BYTES, dtype=np.uint8).tobytes()

    last = bytearray(strips[-1])
    eoi_bit = end_of_information_bit(bytes(last))
    junk = rng.integers(0, 256, len(last) - (eoi_bit >> 3), dtype=np.uint8)
    keep = 0xFF << (8 - (eoi_bit & 7)) & 0xFF
    first_byte = eoi_bit >> 3
    last[first_byte] = (last[first_byte] & keep) | (int(junk[0]) & ~keep & 0xFF)
    last[first_byte + 1 :] = junk[1:].tobytes()
    malformed = b"".join(strips[:-1]) + bytes(last)

    (out_dir / "expected.bin").write_bytes(image.tobytes())
    (out_dir / "lzw_exact.bin").write_bytes(b"".join(strips))
    (out_dir / "lzw_trailing.bin").write_bytes(b"".join(strips) + trailing)
    (out_dir / "lzw_malformed_trailing.bin").write_bytes(malformed + trailing)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "decoded_size": image.nbytes,
                "strip_size": ROWS_PER_STRIP * WIDTH * image.itemsize,
                "strip_lengths": [len(strip) for strip in strips],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
