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

import {
  KnownSkeletonNodeAttribute,
  type SkeletonNode,
} from "#src/skeleton/api.js";
import type { VertexAttributeInfo } from "#src/skeleton/base.js";
import type { PackedSkeletonGeometry } from "#src/skeleton/frontend.js";
import { getSkeletonNodeRadius } from "#src/skeleton/node_attributes.js";
import type { SwcSample } from "#src/skeleton/swc/export.js";
import type { XYZ } from "#src/skeleton/swc/serialize.js";
import { DATA_TYPE_BYTES, DataType } from "#src/util/data_type.js";
import { ENDIANNESS, Endianness } from "#src/util/endian.js";

export interface SkeletonExportGeometry {
  readonly toNanometers: ArrayLike<number>;
  readonly packed?: {
    readonly chunk: PackedSkeletonGeometry;
    readonly attributes: ReadonlyMap<string, VertexAttributeInfo>;
  };
}

function validateAffine(matrix: ArrayLike<number>): void {
  if (
    matrix.length !== 16 ||
    !Array.from(matrix).every(Number.isFinite) ||
    matrix[3] !== 0 ||
    matrix[7] !== 0 ||
    matrix[11] !== 0 ||
    matrix[15] !== 1
  ) {
    throw new Error("Invalid skeleton transform to nanometers");
  }
}

function radiusScale(matrix: ArrayLike<number>, nodeId: bigint): number {
  const tolerance = 1e-6;
  const columns = [
    [matrix[0], matrix[1], matrix[2]],
    [matrix[4], matrix[5], matrix[6]],
    [matrix[8], matrix[9], matrix[10]],
  ];
  const lengths = columns.map((column) => Math.hypot(...column));
  const largest = Math.max(...lengths);
  if (
    lengths.some(
      (length) =>
        !Number.isFinite(length) ||
        length === 0 ||
        (largest - length) / largest > tolerance,
    )
  ) {
    throw new Error(
      `Cannot scale the radius of skeleton node ${nodeId} without a uniform transform`,
    );
  }
  // Normalize before taking dot products to test orthogonality at any scale.
  const [a, b, c] = columns.map((column, i) =>
    column.map((component) => component / lengths[i]),
  );
  const dot = (u: number[], v: number[]) =>
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  if (
    [dot(a, b), dot(a, c), dot(b, c)].some(
      (value) => Math.abs(value) > tolerance,
    )
  ) {
    throw new Error(
      `Cannot scale the radius of skeleton node ${nodeId} with a sheared transform`,
    );
  }
  return lengths[0] / 1000;
}

function transformPosition(
  position: ArrayLike<number>,
  matrix: ArrayLike<number>,
  nodeId: bigint,
): XYZ {
  const x = position[0],
    y = position[1],
    z = position[2];
  if (position.length !== 3 || ![x, y, z].every(Number.isFinite)) {
    throw new Error(`Invalid skeleton position for node ${nodeId}`);
  }
  const xyz: XYZ = [
    (matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12]) / 1000,
    (matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13]) / 1000,
    (matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14]) / 1000,
  ];
  if (!xyz.every(Number.isFinite)) {
    throw new Error(`Nonfinite physical skeleton position for node ${nodeId}`);
  }
  return xyz;
}

function validatePackedEdges(chunk: PackedSkeletonGeometry): void {
  const { indices, numVertices } = chunk;
  if (indices.length % 2 !== 0) {
    throw new Error("Packed skeleton has an incomplete edge");
  }
  for (let i = 0; i < indices.length; i += 2) {
    const first = indices[i];
    const second = indices[i + 1];
    if (first === second || first >= numVertices || second >= numVertices) {
      throw new Error(`Invalid packed skeleton edge (${first}, ${second})`);
    }
  }
}

function packedReader(
  nodes: readonly SkeletonNode[],
  { chunk, attributes }: NonNullable<SkeletonExportGeometry["packed"]>,
) {
  const { numVertices, vertexAttributes, vertexAttributeOffsets } = chunk;
  if (numVertices !== nodes.length) {
    throw new Error("Packed skeleton vertex count does not match the snapshot");
  }
  validatePackedEdges(chunk);
  const data = new DataView(
    vertexAttributes.buffer,
    vertexAttributes.byteOffset,
    vertexAttributes.byteLength,
  );

  const radius = attributes.get(KnownSkeletonNodeAttribute.RADIUS);
  if (
    radius !== undefined &&
    (radius.dataType !== DataType.FLOAT32 || radius.numComponents !== 1)
  ) {
    throw new Error("Packed skeleton radius must be scalar float32");
  }
  if (vertexAttributeOffsets.length !== attributes.size + 1) {
    throw new Error("Invalid packed skeleton vertex attribute offsets");
  }
  const checkExtent = (i: number, bytesPerVertex: number, name: string) => {
    const start = vertexAttributeOffsets[i];
    const end = vertexAttributeOffsets[i + 1] ?? data.byteLength;
    if (
      !Number.isSafeInteger(bytesPerVertex) ||
      bytesPerVertex <= 0 ||
      end > data.byteLength ||
      end - start !== numVertices * bytesPerVertex
    ) {
      throw new Error(`Invalid packed skeleton ${name} storage`);
    }
    return start;
  };
  const positionOffset = checkExtent(0, 12, "position");
  let radiusOffset: number | undefined;
  let i = 1;
  for (const [name, descriptor] of attributes) {
    const offset = checkExtent(
      i++,
      DATA_TYPE_BYTES[descriptor.dataType] * descriptor.numComponents,
      name,
    );
    if (name === KnownSkeletonNodeAttribute.RADIUS) radiusOffset = offset;
  }
  const littleEndian = ENDIANNESS === Endianness.LITTLE;
  return (node: SkeletonNode) => {
    const vertex = Number(node.nodeId);
    if (!Number.isSafeInteger(vertex) || vertex < 0 || vertex >= numVertices) {
      throw new Error(`Invalid packed skeleton vertex ${node.nodeId}`);
    }
    const offset = positionOffset + vertex * 12;
    return {
      position: [
        data.getFloat32(offset, littleEndian),
        data.getFloat32(offset + 4, littleEndian),
        data.getFloat32(offset + 8, littleEndian),
      ],
      radius:
        radiusOffset === undefined
          ? undefined
          : data.getFloat32(radiusOffset + vertex * 4, littleEndian),
    };
  };
}

export function physicalSamples(
  nodes: readonly SkeletonNode[],
  geometry: SkeletonExportGeometry,
): readonly SwcSample[] {
  const { toNanometers, packed } = geometry;
  validateAffine(toNanometers);
  const readPacked =
    packed === undefined ? undefined : packedReader(nodes, packed);
  let scale: number | undefined;
  return nodes.map((node) => {
    const { position, radius } =
      readPacked === undefined
        ? { position: node.position, radius: getSkeletonNodeRadius(node) }
        : readPacked(node);
    const xyz = transformPosition(position, toNanometers, node.nodeId);
    let radiusMicrometers: number | undefined;
    if (radius !== undefined) {
      if (!Number.isFinite(radius) || (packed !== undefined && radius < 0)) {
        throw new Error(`Invalid skeleton radius for node ${node.nodeId}`);
      }
      if (radius >= 0) {
        scale ??= radiusScale(toNanometers, node.nodeId);
        radiusMicrometers = radius * scale;
        if (!Number.isFinite(radiusMicrometers)) {
          throw new Error(
            `Nonfinite physical skeleton radius for node ${node.nodeId}`,
          );
        }
      }
    }
    return { node, xyz, radiusMicrometers };
  });
}
