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

import type { SpatialSkeletonFindPathEndpoint } from "#src/skeleton/find_path/find_path.js";
import {
  SpatialSkeletonDataSourceState,
  SpatialSkeletonFindPathState,
} from "#src/skeleton/find_path/find_path.js";

function makeEndpoint(
  nodeId: bigint,
  position: ArrayLike<number>,
  segmentId = 100n,
): SpatialSkeletonFindPathEndpoint {
  return {
    nodeId,
    segmentId,
    position: new Float32Array(position),
  };
}

describe("SpatialSkeletonFindPathState", () => {
  it("saves and restores segment ids above 2^53", () => {
    const state = new SpatialSkeletonFindPathState();
    const largeSegmentId = 9_007_199_254_740_993n;
    state.setEndpoints(
      makeEndpoint(1n, [1, 2, 3], largeSegmentId),
      makeEndpoint(4n, [4, 5, 6], largeSegmentId),
    );

    const json = state.toJSON();
    expect(json).toEqual({
      source: {
        nodeId: "1",
        segmentId: largeSegmentId.toString(),
        position: [1, 2, 3],
      },
      target: {
        nodeId: "4",
        segmentId: largeSegmentId.toString(),
        position: [4, 5, 6],
      },
    });

    const restored = new SpatialSkeletonFindPathState();
    restored.restoreState(json);
    expect(restored.toJSON()).toEqual(json);
  });

  it.each([
    {
      name: "a zero node id",
      json: { source: { nodeId: "0", segmentId: "1", position: [1, 2, 3] } },
    },
    {
      name: "a position with two coordinates",
      json: { source: { nodeId: "1", segmentId: "1", position: [1, 2] } },
    },
    { name: "endpoints that are not an object", json: [] },
  ])("refuses saved state with $name", ({ json }) => {
    expect(() =>
      new SpatialSkeletonFindPathState().restoreState(json),
    ).toThrow();
  });
});

describe("SpatialSkeletonDataSourceState", () => {
  it("saves nothing before a node is selected or after Clear", () => {
    const state = new SpatialSkeletonDataSourceState();

    expect(state.toJSON()).toBeUndefined();

    state.findPathState.setSource(makeEndpoint(1n, [1, 2, 3]));
    expect(state.toJSON()?.findPath?.source?.nodeId).toBe("1");

    state.findPathState.clear();
    expect(state.toJSON()).toBeUndefined();
  });
});
