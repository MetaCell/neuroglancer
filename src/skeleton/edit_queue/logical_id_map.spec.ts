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

import {
  SpatialSkeletonLogicalIdMap,
  spatialSkeletonLogicalNode,
  spatialSkeletonLogicalSegment,
} from "#src/skeleton/edit_queue/logical_id_map.js";

describe("logical node and skeleton ids", () => {
  it("renumbering a node and a skeleton together counts as one change", () => {
    const idMap = new SpatialSkeletonLogicalIdMap<number, number>();
    const node = spatialSkeletonLogicalNode("created:1");
    const segment = spatialSkeletonLogicalSegment("created:segment");
    idMap.bindNodes([[node, -1]]);
    idMap.bindSegment(segment, -2);
    const generation = idMap.generation;

    expect(
      idMap.apply({ nodes: [[node, 101]], segments: [[segment, 202]] }),
    ).toBe(true);
    expect(idMap.generation).toBe(generation + 1);
    expect(idMap.resolveNode(node)).toBe(101);
    expect(idMap.resolveSegment(segment)).toBe(202);
  });

  it("both old names of a merged skeleton point at the survivor", () => {
    const idMap = new SpatialSkeletonLogicalIdMap<number, number>();
    const firstSegment = spatialSkeletonLogicalSegment("merge:first");
    const secondSegment = spatialSkeletonLogicalSegment("merge:second");

    idMap.apply({
      segments: [
        [firstSegment, 202],
        [secondSegment, 202],
      ],
    });

    expect(idMap.resolveSegment(firstSegment)).toBe(202);
    expect(idMap.resolveSegment(secondSegment)).toBe(202);
    expect(idMap.findSegments(202)).toEqual([firstSegment, secondSegment]);
  });

  it("restoring a backup brings back the earlier IDs and invalidates later previews", () => {
    const idMap = new SpatialSkeletonLogicalIdMap<number, number>();
    const node = spatialSkeletonLogicalNode("created:1");
    const firstSegment = spatialSkeletonLogicalSegment("merge:first");
    const secondSegment = spatialSkeletonLogicalSegment("merge:second");
    idMap.bindNodes([[node, -1]]);
    idMap.bindSegment(firstSegment, -2);
    const backup = idMap.backup();
    idMap.apply({
      nodes: [[node, 101]],
      segments: [
        [firstSegment, 202],
        [secondSegment, 202],
      ],
    });
    const generation = idMap.generation;

    idMap.restore(backup);

    expect(idMap.resolveNode(node)).toBe(-1);
    expect(idMap.resolveSegment(firstSegment)).toBe(-2);
    expect(idMap.resolveSegment(secondSegment)).toBeUndefined();
    expect(idMap.generation).toBeGreaterThan(generation);
  });

  it("naming every node of a loaded skeleton counts as one change, and repeating it counts as none", () => {
    const idMap = new SpatialSkeletonLogicalIdMap<number, number>();
    const bindings = Array.from(
      { length: 5_000 },
      (_, index) =>
        [spatialSkeletonLogicalNode(`node:${index}`), index + 1] as const,
    );

    expect(idMap.bindNodes(bindings)).toBe(true);
    expect(idMap.generation).toBe(1);
    expect(idMap.bindNodes(bindings)).toBe(false);
    expect(idMap.generation).toBe(1);
    expect(idMap.resolveNode(bindings.at(-1)![0])).toBe(5_000);
  });

  it("looking up many server IDs returns the oldest name for each", () => {
    const idMap = new SpatialSkeletonLogicalIdMap<number, number>();
    const first = spatialSkeletonLogicalNode("first");
    const alias = spatialSkeletonLogicalNode("alias");
    const second = spatialSkeletonLogicalNode("second");
    idMap.bindNodes([
      [first, 11],
      [alias, 11],
      [second, 12],
    ]);

    expect(idMap.findFirstNodes([12, 11, 99])).toEqual(
      new Map([
        [11, first],
        [12, second],
      ]),
    );
  });

  it("a copy and its original keep their own IDs after either changes, also after many changes", () => {
    const idMap = new SpatialSkeletonLogicalIdMap<number, number>();
    const nodes = Array.from({ length: 2_000 }, (_, index) =>
      spatialSkeletonLogicalNode(`node:${index}`),
    );
    idMap.bindNodes(nodes.map((node, index) => [node, index + 1]));
    for (const [index, node] of nodes.entries()) {
      idMap.bindNodes([[node, 10_000 + index]]);
    }
    const copy = idMap.clone();

    copy.bindNodes([[nodes[0], -1]]);
    idMap.bindNodes([[nodes[1], -2]]);

    expect(idMap.resolveNode(nodes[0])).toBe(10_000);
    expect(copy.resolveNode(nodes[0])).toBe(-1);
    expect(idMap.resolveNode(nodes[1])).toBe(-2);
    expect(copy.resolveNode(nodes[1])).toBe(10_001);
    expect(copy.findFirstNodes([10_000, -2])).toEqual(new Map());
    expect(idMap.findFirstNodes([10_000, -2])).toEqual(
      new Map([
        [10_000, nodes[0]],
        [-2, nodes[1]],
      ]),
    );
  });

  it("a copy that changes nothing keeps the generation of its original", () => {
    const idMap = new SpatialSkeletonLogicalIdMap<number, number>();
    const node = spatialSkeletonLogicalNode("node");
    idMap.bindNodes([[node, 1]]);
    idMap.bindNodes([[node, 2]]);
    const copy = idMap.clone();

    expect(copy.generation).toBe(idMap.generation);
    copy.bindNodes([[node, 3]]);
    expect(copy.generation).toBe(idMap.generation + 1);
  });

  it("undoing a rejected edit removes only the IDs that edit created", () => {
    const idMap = new SpatialSkeletonLogicalIdMap<number, number>();
    const segment = spatialSkeletonLogicalSegment("restored");
    idMap.bindSegment(segment, 17);

    const first = idMap.stage(1, { segments: [[segment, 1001]] });
    const second = idMap.stage(2, { segments: [[segment, 1002]] });
    expect(idMap.resolveSegmentTarget(segment)).toEqual({
      state: "provisional",
      physicalId: 1002,
      ownerIntentId: 2,
    });

    expect(idMap.rollback(first)).toBe(true);
    expect(idMap.resolveSegmentTarget(segment)).toEqual({
      state: "provisional",
      physicalId: 1002,
      ownerIntentId: 2,
    });
    expect(idMap.rollback(first)).toBe(false);

    expect(idMap.commit(second, { segments: [[segment, 202]] })).toBe(true);
    expect(idMap.resolveSegmentTarget(segment)).toEqual({
      state: "authoritative",
      physicalId: 202,
    });
  });

  it("a saved ID still resolves while a pending edit recreates the node", () => {
    const idMap = new SpatialSkeletonLogicalIdMap<number, number>();
    const node = spatialSkeletonLogicalNode("recreated-node");
    const segment = spatialSkeletonLogicalSegment("recreated-segment");
    const first = idMap.stage(1, {
      nodes: [[node, 1001]],
      segments: [[segment, 1010]],
    });
    const later = idMap.stage(3, {
      nodes: [[node, 1003]],
      segments: [[segment, 1030]],
    });
    const firstView = idMap.clone(1);
    expect(firstView.resolveNode(node)).toBe(1001);
    expect(firstView.resolveSegment(segment)).toBe(1010);
    expect(idMap.clone(0).resolveNode(node)).toBeUndefined();
    expect(idMap.resolveAuthoritativeNode(node)).toBeUndefined();
    expect(idMap.resolveAuthoritativeSegment(segment)).toBeUndefined();
    idMap.commit(first, { nodes: [[node, 1]], segments: [[segment, 10]] });
    expect(idMap.resolveNode(node)).toBe(1003);
    expect(idMap.resolveSegment(segment)).toBe(1030);
    expect(idMap.resolveAuthoritativeNode(node)).toBe(1);
    expect(idMap.resolveAuthoritativeSegment(segment)).toBe(10);
    expect(idMap.clone(0).resolveNode(node)).toBe(1);
    expect(firstView.resolveAuthoritativeNode(node)).toBeUndefined();
    idMap.rollback(later);
    expect(idMap.resolveNodeTarget(node)).toEqual({
      state: "authoritative",
      physicalId: 1,
    });
    expect(idMap.resolveSegmentTarget(segment)).toEqual({
      state: "authoritative",
      physicalId: 10,
    });
  });
});
