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

import { describe, expect, it } from "vitest";
import type { SkeletonNode } from "#src/skeleton/api.js";
import type { VertexAttributeInfo } from "#src/skeleton/base.js";
import type { PackedSkeletonGeometry } from "#src/skeleton/frontend.js";
import {
  physicalSamples,
  type SkeletonExportGeometry,
} from "#src/skeleton/swc/geometry.js";
import { getSkeletonChunkNodes } from "#src/skeleton/topology.js";
import { DataType } from "#src/util/data_type.js";
import { ENDIANNESS, Endianness } from "#src/util/endian.js";

const identity = {
  toNanometers: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
};

function makePackedSkeletonChunk(
  positions: readonly (readonly number[])[],
  indices: readonly number[],
  radii?: readonly number[],
): PackedSkeletonGeometry {
  const positionBytes = positions.length * 12;
  // The byte view begins at offset 4 and a uint8 attribute precedes radius.
  const data = new Uint8Array(
    new ArrayBuffer(4 + positionBytes + (radii ? positions.length * 5 : 0)),
    4,
  );
  data.set(new Uint8Array(new Float32Array(positions.flat()).buffer));
  if (radii !== undefined) {
    const radiusOffset = positionBytes + positions.length;
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    radii.forEach((radius, index) => {
      view.setFloat32(
        radiusOffset + 4 * index,
        radius,
        ENDIANNESS === Endianness.LITTLE,
      );
    });
  }
  return {
    numVertices: positions.length,
    vertexAttributes: data,
    vertexAttributeOffsets: new Uint32Array(
      radii ? [0, positionBytes, positionBytes + positions.length] : [0],
    ),
    indices: new Uint32Array(indices),
  };
}

const radiusAttributes = new Map<string, VertexAttributeInfo>([
  ["other", { dataType: DataType.UINT8, numComponents: 1 }],
  ["radius", { dataType: DataType.FLOAT32, numComponents: 1 }],
]);

function packedGeometry(
  chunk: PackedSkeletonGeometry,
  toNanometers: ArrayLike<number> = identity.toNanometers,
  attributes: ReadonlyMap<string, VertexAttributeInfo> = chunk
    .vertexAttributeOffsets.length === 1
    ? new Map()
    : radiusAttributes,
): SkeletonExportGeometry {
  return { toNanometers, packed: { chunk, attributes } };
}

const catmaid: readonly SkeletonNode[] = [
  {
    nodeId: 7n,
    segmentId: 1n,
    position: [1000, 2000, 3000],
    attributes: { radius: [250] },
  },
];

describe("physical skeleton samples", () => {
  it("converts both sources exactly once, including unaligned radius", () => {
    const chunk = makePackedSkeletonChunk([[100, 200, 300]], [], [125]);
    const vertices = getSkeletonChunkNodes(1n, chunk).nodes;
    const packed = packedGeometry(
      chunk,
      [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 800, 1600, 2400, 1],
    );
    expect(Array.from(chunk.vertexAttributeOffsets)).toEqual([0, 12, 13]);
    for (const sample of [
      physicalSamples(catmaid, identity)[0],
      physicalSamples(vertices, packed)[0],
    ]) {
      expect(sample.xyz).toEqual([1, 2, 3]);
      expect(sample.radiusMicrometers).toBe(0.25);
    }
  });

  it("preserves missing radius for the resolver default", () => {
    const unsetRadius = [{ ...catmaid[0], attributes: { radius: [-1] } }];
    expect(
      physicalSamples(unsetRadius, identity)[0].radiusMicrometers,
    ).toBeUndefined();
    expect(
      physicalSamples([{ ...catmaid[0], attributes: undefined }], identity)[0]
        .radiusMicrometers,
    ).toBeUndefined();
  });

  it("permits nonuniform positions only when no measured radius needs scaling", () => {
    const withRadius = makePackedSkeletonChunk([[100, 200, 300]], [], [125]);
    const vertices = getSkeletonChunkNodes(1n, withRadius).nodes;
    const shearedWithRadius = packedGeometry(
      withRadius,
      [1, 0, 0, 0, 0.6, 0.8, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    );
    const anisotropicWithoutRadius = packedGeometry(
      makePackedSkeletonChunk([[100, 200, 300]], []),
      [1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 1],
    );
    expect(() => physicalSamples(vertices, shearedWithRadius)).toThrow(
      /radius/i,
    );
    expect(() =>
      physicalSamples(
        vertices,
        packedGeometry(withRadius, anisotropicWithoutRadius.toNanometers),
      ),
    ).toThrow(/radius/i);
    const sample = physicalSamples(vertices, anisotropicWithoutRadius)[0];
    expect(sample.radiusMicrometers).toBeUndefined();
    expect(sample.xyz).toEqual([0.1, 0.4, 0.9]);
  });

  it("accepts reversed duplicates but rejects raw self-edges and out-of-range endpoints", () => {
    const positions = [
      [0, 0, 0],
      [1, 0, 0],
    ];
    const duplicateEdges = packedGeometry(
      makePackedSkeletonChunk(positions, [0, 1, 1, 0]),
    );
    const pair = getSkeletonChunkNodes(1n, duplicateEdges.packed!.chunk).nodes;
    expect(() => physicalSamples(pair, duplicateEdges)).not.toThrow();
    for (const indices of [
      [0, 1, 1, 1],
      [0, 1, 1, 2],
      [0, 1, 0],
    ]) {
      const malformedEdges = packedGeometry(
        makePackedSkeletonChunk(positions, indices),
      );
      expect(() => physicalSamples(pair, malformedEdges)).toThrow(/edge/i);
    }
  });

  it("uses original vertex IDs for packed samples and accepts a rotated uniform scale", () => {
    const chunk = makePackedSkeletonChunk(
      [
        [100, 200, 300],
        [400, 500, 600],
      ],
      [0, 1],
      [125, 250],
    );
    const vertices = getSkeletonChunkNodes(1n, chunk).nodes;
    const matrix = Float32Array.from([
      Math.SQRT2,
      Math.SQRT2,
      0,
      0,
      -Math.SQRT2,
      Math.SQRT2,
      0,
      0,
      0,
      0,
      2,
      0,
      0,
      0,
      0,
      1,
    ]);
    const packed = { ...packedGeometry(chunk), toNanometers: matrix };
    const [second, first] = physicalSamples([...vertices].reverse(), packed);
    expect(second.node.nodeId).toBe(1n);
    expect(second.radiusMicrometers).toBeCloseTo(0.5);
    expect(first.radiusMicrometers).toBeCloseTo(0.25);
    expect(first.xyz[0]).toBeCloseTo(-Math.SQRT2 / 10);
  });

  it("rejects invalid scalar radius layouts and truncated byte views", () => {
    const chunk = makePackedSkeletonChunk([[100, 200, 300]], [], [125]);
    const vertices = getSkeletonChunkNodes(1n, chunk).nodes;
    for (const descriptor of [
      { dataType: DataType.UINT32, numComponents: 1 },
      { dataType: DataType.FLOAT32, numComponents: 2 },
    ]) {
      const attributes = new Map(radiusAttributes).set("radius", descriptor);
      expect(() =>
        physicalSamples(
          vertices,
          packedGeometry(chunk, identity.toNanometers, attributes),
        ),
      ).toThrow(/radius/i);
    }
    for (const length of [11, 16]) {
      const truncated = {
        ...chunk,
        vertexAttributes: chunk.vertexAttributes.subarray(0, length),
      };
      expect(() =>
        physicalSamples(vertices, packedGeometry(truncated)),
      ).toThrow();
    }
    const overlapping = {
      ...chunk,
      vertexAttributeOffsets: Uint32Array.of(0, 12, 12),
    };
    expect(() =>
      physicalSamples(vertices, packedGeometry(overlapping)),
    ).toThrow();
  });

  it("rejects nonfinite or invalid geometry", () => {
    for (const radius of [NaN, Infinity, -Infinity]) {
      expect(() =>
        physicalSamples(
          [{ ...catmaid[0], attributes: { radius: [radius] } }],
          identity,
        ),
      ).toThrow(/radius/i);
    }
    for (const radius of [NaN, -1, Infinity]) {
      const chunk = makePackedSkeletonChunk([[100, 200, 300]], [], [radius]);
      expect(() =>
        physicalSamples(
          getSkeletonChunkNodes(1n, chunk).nodes,
          packedGeometry(chunk),
        ),
      ).toThrow(/radius/i);
    }
    expect(() =>
      physicalSamples(
        [{ ...catmaid[0], position: [0, Infinity, 0] }],
        identity,
      ),
    ).toThrow(/position.*node 7/i);
    const projective = { toNanometers: [...identity.toNanometers] };
    projective.toNanometers[3] = 1;
    expect(() => physicalSamples(catmaid, projective)).toThrow(/transform/i);
    const collapsed = {
      toNanometers: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    };
    expect(() => physicalSamples(catmaid, collapsed)).toThrow(/radius/i);
    const chunk = makePackedSkeletonChunk([[0, NaN, 0]], []);
    expect(() =>
      physicalSamples(
        getSkeletonChunkNodes(1n, chunk).nodes,
        packedGeometry(chunk),
      ),
    ).toThrow(/position.*node 0/i);
  });
});
