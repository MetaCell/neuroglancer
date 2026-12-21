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

import { resolveSpatiallyIndexedSkeletonSegmentPick } from "#src/skeleton/spatial/picking.js";

function makePickGeometry(
  nodes: readonly {
    nodeId: bigint;
    segmentId: bigint;
    position: readonly number[];
  }[],
  indices: readonly number[] = [],
) {
  return {
    indices: Uint32Array.from(indices),
    numVertices: nodes.length,
    nodeIds: BigUint64Array.from(nodes.map((node) => node.nodeId)),
    segmentIds: BigUint64Array.from(nodes.map((node) => node.segmentId)),
    nodePositions: Float32Array.from(nodes.flatMap((node) => node.position)),
  };
}

describe("resolveSpatiallyIndexedSkeletonSegmentPick", () => {
  it("a click on an edge selects the skeleton of the end that has one", () => {
    const geometry = makePickGeometry(
      [
        { nodeId: 1n, segmentId: 0n, position: [0, 0, 0] },
        { nodeId: 2n, segmentId: 9n, position: [1, 0, 0] },
      ],
      [0, 1],
    );

    expect(
      resolveSpatiallyIndexedSkeletonSegmentPick(geometry, 0, "edge"),
    ).toBe(9n);
  });
});
