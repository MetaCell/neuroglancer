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

// Reads maps and strings from FlexBuffers data
// (https://flatbuffers.dev/internals/#flexbuffers), lazily, so values of other
// types are only rejected when read.

const MAX_SAFE_INTEGER_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);

enum FlexBuffersType {
  NULL = 0,
  STRING = 5,
  MAP = 9,
}

const textDecoder = new TextDecoder("utf-8", { fatal: true });

// Reads past the end of the content throw, as `DataView` checks every access.
export class FlexBuffersValue {
  constructor(
    private readonly view: DataView,
    private readonly position: number,
    private readonly parentWidth: number,
    private readonly packedType: number,
  ) {}

  static root(content: Uint8Array<ArrayBuffer>): FlexBuffersValue {
    const view = new DataView(
      content.buffer,
      content.byteOffset,
      content.byteLength,
    );
    const rootWidth = view.getUint8(content.byteLength - 1);
    const packedType = view.getUint8(content.byteLength - 2);
    return new FlexBuffersValue(
      view,
      content.byteLength - 2 - rootWidth,
      rootWidth,
      packedType,
    );
  }

  private get type(): FlexBuffersType {
    return this.packedType >> 2;
  }

  // Width of the elements and length prefix of the vector, map or string this
  // value refers to.
  private get byteWidth(): number {
    return 1 << (this.packedType & 3);
  }

  get isNull(): boolean {
    return this.type === FlexBuffersType.NULL;
  }

  string(): string {
    this.expectType(FlexBuffersType.STRING);
    const start = this.target();
    const length = this.uintAt(start - this.byteWidth, this.byteWidth);
    return textDecoder.decode(
      new Uint8Array(this.view.buffer, this.view.byteOffset + start, length),
    );
  }

  get(key: string): FlexBuffersValue | undefined {
    for (const [entryKey, value] of this.entries()) {
      if (entryKey === key) return value;
    }
    return undefined;
  }

  *entries(): IterableIterator<[string, FlexBuffersValue]> {
    this.expectType(FlexBuffersType.MAP);
    const { byteWidth } = this;
    const valuesStart = this.target();
    const length = this.uintAt(valuesStart - byteWidth, byteWidth);
    const keysStart = this.indirect(valuesStart - 3 * byteWidth, byteWidth);
    const keyWidth = this.uintAt(valuesStart - 2 * byteWidth, byteWidth);
    const typesStart = valuesStart + length * byteWidth;
    for (let i = 0; i < length; ++i) {
      yield [
        this.keyAt(this.indirect(keysStart + i * keyWidth, keyWidth)),
        new FlexBuffersValue(
          this.view,
          valuesStart + i * byteWidth,
          byteWidth,
          this.view.getUint8(typesStart + i),
        ),
      ];
    }
  }

  private expectType(type: FlexBuffersType) {
    if (this.type !== type) {
      throw new Error(
        `Expected FlexBuffers ${FlexBuffersType[type]}, but received type ${this.type}`,
      );
    }
  }

  private target(): number {
    return this.indirect(this.position, this.parentWidth);
  }

  private indirect(position: number, width: number): number {
    return position - this.uintAt(position, width);
  }

  private keyAt(start: number): string {
    let end = start;
    while (this.view.getUint8(end) !== 0) ++end;
    return textDecoder.decode(
      new Uint8Array(
        this.view.buffer,
        this.view.byteOffset + start,
        end - start,
      ),
    );
  }

  private uintAt(position: number, width: number): number {
    switch (width) {
      case 1:
        return this.view.getUint8(position);
      case 2:
        return this.view.getUint16(position, true);
      case 4:
        return this.view.getUint32(position, true);
      default: {
        const value = this.view.getBigUint64(position, true);
        if (value > MAX_SAFE_INTEGER_BIGINT) {
          throw new Error(`Number outside supported range: ${value}`);
        }
        return Number(value);
      }
    }
  }
}
