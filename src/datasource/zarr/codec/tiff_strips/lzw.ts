/**
 * @license
 * Copyright 2026 Google Inc.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// TIFF LZW (compression 5): codes of 9 to 12 bits, most significant bit
// first, widening one code early, as libtiff writes them.

const CLEAR = 256;
const END_OF_INFORMATION = 257;
const FIRST_FREE = 258;
const MAX_CODES = 4096;

class BitReader {
  bit = 0;
  private data: Uint8Array;
  constructor(data: Uint8Array) {
    this.data = data;
  }

  read(width: number): number {
    const { data, bit } = this;
    if (bit + width > data.length * 8) {
      throw new Error("LZW stream ends before its strip is complete");
    }
    const byte = bit >>> 3;
    const word =
      (data[byte] << 16) | ((data[byte + 1] ?? 0) << 8) | (data[byte + 2] ?? 0);
    this.bit = bit + width;
    return (word >>> (24 - (bit & 7) - width)) & ((1 << width) - 1);
  }

  // Moves to the next strip, which starts on a byte boundary. Some writers
  // (imagecodecs among them) add a zero byte when the end-of-information code
  // ends on a byte boundary; a strip starts with a Clear code, never with 0.
  nextStrip() {
    let byte = (this.bit + 7) >>> 3;
    if (this.data[byte] === 0) ++byte;
    this.bit = byte * 8;
  }
}

/**
 * Decodes one strip into `out[start, end)`. Decoding stops as soon as the
 * strip is full, so whatever follows its last data code is never read.
 */
function decodeStrip(
  reader: BitReader,
  out: Uint8Array,
  start: number,
  end: number,
  prefix: Uint16Array,
  suffix: Uint8Array,
  first: Uint8Array,
  lengths: Uint16Array,
) {
  let width = 9;
  let next = FIRST_FREE;
  let previous = -1;
  let pos = start;
  while (pos < end) {
    const code = reader.read(width);
    if (code === CLEAR) {
      width = 9;
      next = FIRST_FREE;
      previous = -1;
      continue;
    }
    if (code === END_OF_INFORMATION) {
      throw new Error(
        `LZW strip ends after ${pos - start} of ${end - start} bytes`,
      );
    }
    if (previous === -1) {
      if (code > 255) throw new Error(`Invalid LZW code ${code} after Clear`);
      out[pos++] = code;
      previous = code;
      continue;
    }
    let length: number;
    let firstByte: number;
    if (code < next) {
      length = code < 256 ? 1 : lengths[code];
      firstByte = code < 256 ? code : first[code];
      if (pos + length > end) {
        throw new Error("LZW code runs past the end of its strip");
      }
      writeString(out, pos, code, length, prefix, suffix);
    } else if (code === next) {
      length = (previous < 256 ? 1 : lengths[previous]) + 1;
      firstByte = previous < 256 ? previous : first[previous];
      if (pos + length > end) {
        throw new Error("LZW code runs past the end of its strip");
      }
      writeString(out, pos, previous, length - 1, prefix, suffix);
      out[pos + length - 1] = firstByte;
    } else {
      throw new Error(`Invalid LZW code ${code}, table holds ${next}`);
    }
    pos += length;
    if (next < MAX_CODES) {
      prefix[next] = previous;
      suffix[next] = firstByte;
      first[next] = previous < 256 ? previous : first[previous];
      lengths[next] = (previous < 256 ? 1 : lengths[previous]) + 1;
      ++next;
      if (next >= (1 << width) - 1 && width < 12) ++width;
    }
    previous = code;
  }
  return width;
}

function writeString(
  out: Uint8Array,
  pos: number,
  code: number,
  length: number,
  prefix: Uint16Array,
  suffix: Uint8Array,
) {
  let i = pos + length - 1;
  while (code > 255) {
    out[i--] = suffix[code];
    code = prefix[code];
  }
  out[i] = code;
}

/**
 * Decodes TIFF strips laid end to end, each `stripSize` bytes when decoded
 * except a shorter last one, into `decodedSize` bytes.
 *
 * Each strip but the last must end with an end-of-information code, which
 * tells where the next one starts. The last strip is read only until it is
 * full: what follows may be a malformed final code or the rest of the file,
 * which lets a chunk reference run from the first strip to the end of the
 * file without knowing where the strips end.
 */
export function decodeTiffLzwStrips(
  encoded: Uint8Array,
  decodedSize: number,
  stripSize: number,
): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(decodedSize);
  const prefix = new Uint16Array(MAX_CODES);
  const suffix = new Uint8Array(MAX_CODES);
  const first = new Uint8Array(MAX_CODES);
  const lengths = new Uint16Array(MAX_CODES);
  const reader = new BitReader(encoded);
  for (let start = 0; start < decodedSize; start += stripSize) {
    const end = Math.min(start + stripSize, decodedSize);
    const width = decodeStrip(
      reader,
      out,
      start,
      end,
      prefix,
      suffix,
      first,
      lengths,
    );
    if (end === decodedSize) break;
    let code = reader.read(width);
    // A writer whose table filled at the strip's last code clears it first.
    if (code === CLEAR) code = reader.read(9);
    if (code !== END_OF_INFORMATION) {
      throw new Error(
        `Expected an end-of-information code after strip ${start / stripSize}, but read ${code}`,
      );
    }
    reader.nextStrip();
  }
  return out;
}
