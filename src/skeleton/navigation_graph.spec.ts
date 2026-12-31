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
import { SkeletonNavigationGraph } from "#src/skeleton/navigation_graph.js";
import { bigintCompare } from "#src/util/bigint.js";

function makeNode(
  nodeId: bigint,
  parentNodeId: bigint | undefined,
  options: { isTrueEnd?: boolean } = {},
): SkeletonNode {
  return {
    nodeId,
    segmentId: 42n,
    position: new Float32Array([
      Number(nodeId),
      Number(nodeId) + 0.5,
      Number(nodeId) + 1,
    ]),
    parentNodeId,
    ...(options.isTrueEnd ? { attributes: { true_end: [1] } } : {}),
  };
}

function getListedNodeIds(graph: SkeletonNavigationGraph) {
  const nodeIds: bigint[] = [];
  graph.visitNodes((node) => {
    nodeIds.push(node.nodeId);
    return true;
  });
  return nodeIds;
}

describe("skeleton list order", () => {
  it("lists branches that end, at a true end too, before branches that split", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 1n),
      makeNode(4n, 1n),
      makeNode(5n, 2n),
      makeNode(6n, 4n),
      makeNode(7n, 4n),
      makeNode(8n, 1n, { isTrueEnd: true }),
      makeNode(9n, 8n),
    ]);

    expect(getListedNodeIds(graph)).toEqual([
      1n,
      3n,
      2n,
      5n,
      8n,
      9n,
      4n,
      6n,
      7n,
    ]);
  });

  it("looks past unbranched nodes to list the branch that ends before the one that splits", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(4n, 3n),
      makeNode(5n, 3n),
      makeNode(6n, 2n),
      makeNode(7n, 6n),
    ]);

    expect(getListedNodeIds(graph)).toEqual([1n, 2n, 6n, 7n, 3n, 4n, 5n]);
  });

  it("keeps a branch adjacent to its own leaf-first descendants", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 1n),
      makeNode(4n, 2n),
      makeNode(5n, 2n),
      makeNode(6n, 3n),
      makeNode(7n, 3n),
    ]);

    expect(getListedNodeIds(graph)).toEqual([1n, 2n, 4n, 5n, 3n, 6n, 7n]);
  });

  it("lists sibling branches by node id when the source gives large ids in mixed order", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(9000000000000000008n, 9000000000000000005n),
      makeNode(9000000000000000002n, 9000000000000000005n),
      makeNode(9000000000000000005n, undefined),
      makeNode(9000000000000000006n, 9000000000000000005n),
    ]);

    expect(getListedNodeIds(graph)).toEqual([
      9000000000000000005n,
      9000000000000000002n,
      9000000000000000006n,
      9000000000000000008n,
    ]);
  });

  it("lists every node once when parents form a cycle or are missing", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 99n),
      makeNode(4n, 6n),
      makeNode(5n, 4n),
      makeNode(6n, 5n),
      makeNode(7n, 7n),
    ]);

    expect(getListedNodeIds(graph).sort(bigintCompare)).toEqual([
      1n,
      2n,
      3n,
      4n,
      5n,
      6n,
      7n,
    ]);
  });

  it("keeps the first copy of a node that the source repeats", () => {
    const first = makeNode(2n, 1n);
    const graph = new SkeletonNavigationGraph([
      makeNode(1n, undefined),
      first,
      makeNode(2n, undefined),
    ]);

    expect(getListedNodeIds(graph)).toEqual([1n, 2n]);
    expect(graph.getNode(2n)).toBe(first);
    expect(graph.connectedPartCount).toBe(1);
  });
});

describe("skeleton navigation graph", () => {
  it("finds a branch end on a skeleton whose parents form a cycle", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(1n, 3n),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
    ]);

    expect(graph.getBranchEnd(1n).nodeId).toBe(1n);
  });

  it("finds a branch start on a skeleton whose parents form a cycle", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(1n, 3n),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
    ]);

    expect(graph.getBranchStart(1n).nodeId).toBe(2n);
  });

  it("finds no next branch on a skeleton whose parents form one unbranched cycle", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(1n, 3n),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
    ]);

    expect(graph.getNextBranchEnd(1n)).toBeUndefined();
  });

  it("finds no node for an id outside a skeleton numbered from zero", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(0n, undefined),
      makeNode(1n, 0n),
    ]);

    expect(graph.getNode(1n)?.nodeId).toBe(1n);
    expect(graph.getNode(2n)).toBeUndefined();
    expect(graph.getNode(-1n)).toBeUndefined();
  });
});
