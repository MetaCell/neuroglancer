/**
 * @license
 * Copyright 2026 Google Inc.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

export type XYZ = readonly [number, number, number];

export type SwcRow = readonly [
  id: number,
  type: number,
  x: number,
  y: number,
  z: number,
  radius: number,
  parent: number,
];

function formatDecimal(value: number): string {
  if (!Number.isFinite(value)) {
    throw new Error("SWC fields must be finite numbers");
  }
  const str = value.toString();
  if (!str.includes("e")) return str;

  // Expand the shortest round-tripping decimal representation without rounding.
  const sign = value < 0 ? "-" : "";
  const [mantissa, exponent] = Math.abs(value).toString().split("e");
  const [integer, fraction = ""] = mantissa.split(".");
  const digits = integer + fraction;
  const decimalPosition = integer.length + Number(exponent);
  if (decimalPosition <= 0) {
    return `${sign}0.${"0".repeat(-decimalPosition)}${digits}`;
  }
  if (decimalPosition >= digits.length) {
    return sign + digits + "0".repeat(decimalPosition - digits.length);
  }
  return `${sign}${digits.slice(0, decimalPosition)}.${digits.slice(decimalPosition)}`;
}

export function serializeSwc(
  rows: readonly SwcRow[],
  headers: readonly string[],
): string {
  const lines = headers.map((header) => {
    // eslint-disable-next-line no-control-regex -- Python splitlines() treats U+001C through U+001E as line breaks.
    if (/[\n\r\v\f\u001c-\u001e\u0085\u2028\u2029]/.test(header)) {
      throw new Error("SWC headers must be single-line strings");
    }
    return `# ${header}`;
  });
  for (const row of rows) {
    lines.push(row.map(formatDecimal).join(" "));
  }
  return lines.join("\n") + "\n";
}
