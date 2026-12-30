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

import { describe, expect, it, vi } from "vitest";

import type { SkeletonNode } from "#src/skeleton/api.js";
import {
  buildSkeletonNavigationGraph,
  getFlatListNodeIds,
  getPathBetweenNodes,
  SkeletonNavigation,
  SkeletonNavigationFailure,
  SkeletonNavigator,
  type SkeletonNavigationResult,
  type SkeletonNodeAccess,
} from "#src/skeleton/navigation.js";
import { WatchableValue } from "#src/trackable_value.js";
import { NullarySignal } from "#src/util/signal.js";

function makeNode(
  nodeId: bigint,
  parentNodeId: bigint | undefined,
  options: {
    description?: string;
    isTrueEnd?: boolean;
  } = {},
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
    description: options.description,
    ...(options.isTrueEnd ? { attributes: { true_end: [1] } } : {}),
  };
}

describe("skeleton list order", () => {
  it("orders flat-list rows in leaf-first pre-order", () => {
    const listGraph = buildSkeletonNavigationGraph([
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

    expect(getFlatListNodeIds(listGraph)).toEqual([
      1n,
      3n,
      8n,
      9n,
      4n,
      6n,
      7n,
      2n,
      5n,
    ]);
  });

  it("orders flat-list rows by collapsed branches in leaf-first pre-order", () => {
    const listGraph = buildSkeletonNavigationGraph([
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(4n, 3n),
      makeNode(5n, 3n),
      makeNode(6n, 2n),
      makeNode(7n, 6n),
    ]);

    expect(
      getFlatListNodeIds(listGraph, {
        collapseRegularNodesForOrdering: true,
      }),
    ).toEqual([1n, 2n, 6n, 7n, 3n, 4n, 5n]);
  });

  it("keeps a branch adjacent to its own leaf-first descendants", () => {
    const listGraph = buildSkeletonNavigationGraph([
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 1n),
      makeNode(4n, 2n),
      makeNode(5n, 2n),
      makeNode(6n, 3n),
      makeNode(7n, 3n),
    ]);

    expect(
      getFlatListNodeIds(listGraph, {
        collapseRegularNodesForOrdering: true,
      }),
    ).toEqual([1n, 2n, 4n, 5n, 3n, 6n, 7n]);
  });
});

describe("path between two nodes", () => {
  const graph = buildSkeletonNavigationGraph([
    makeNode(1n, undefined),
    makeNode(2n, 1n),
    makeNode(3n, 2n),
    makeNode(4n, 3n),
    makeNode(5n, 4n),
    makeNode(6n, 5n),
    makeNode(7n, 3n),
  ]);
  const getNodeIds = (path: ReturnType<typeof getPathBetweenNodes>) =>
    path?.map(({ nodeId }) => nodeId);

  it("the path includes both nodes and passes through the branch point between them", () => {
    expect(getNodeIds(getPathBetweenNodes(graph, 6n, 7n))).toEqual([
      6n,
      5n,
      4n,
      3n,
      7n,
    ]);
  });

  it("the path from the second node to the first is the same path reversed", () => {
    expect(getNodeIds(getPathBetweenNodes(graph, 7n, 6n))).toEqual([
      7n,
      3n,
      4n,
      5n,
      6n,
    ]);
  });

  it("finds no path to a node that is not in the skeleton", () => {
    expect(getPathBetweenNodes(graph, 1n, 99n)).toBeUndefined();
  });

  it("finds no path across separate trees", () => {
    const forestGraph = buildSkeletonNavigationGraph([
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, undefined),
      makeNode(4n, 3n),
    ]);

    expect(getPathBetweenNodes(forestGraph, 2n, 4n)).toBeUndefined();
  });

  it("finds no path when parent links form a loop", () => {
    const cycleGraph = buildSkeletonNavigationGraph([
      makeNode(1n, 4n),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(4n, 3n),
    ]);

    expect(getPathBetweenNodes(cycleGraph, 1n, 3n)).toBeUndefined();
  });

  it("finds a path along a chain of 10 000 nodes", () => {
    const nodeCount = 10_000;
    const chainGraph = buildSkeletonNavigationGraph(
      Array.from({ length: nodeCount }, (_, index) =>
        makeNode(BigInt(index + 1), index === 0 ? undefined : BigInt(index)),
      ),
    );

    const path = getPathBetweenNodes(chainGraph, 1n, BigInt(nodeCount));
    expect(path).toHaveLength(nodeCount);
    expect(path?.[0].nodeId).toBe(1n);
    expect(path?.[nodeCount - 1].nodeId).toBe(BigInt(nodeCount));
  });
});

function makeNodeAccess(
  getSegmentNodes: (segmentId: bigint) => readonly SkeletonNode[] | undefined,
) {
  const access: SkeletonNodeAccess = {
    getSegmentNodes,
    nodesChanged: new NullarySignal(),
    hasPickableNodes: false,
    recordsTrueEndsAndDescriptions: false,
    parentsInferred: false,
    displayState: { transform: new WatchableValue(undefined as any) },
  };
  return new WatchableValue<SkeletonNodeAccess | undefined>(access);
}

function getNodeId(result: SkeletonNavigationResult) {
  return typeof result === "number" ? result : result.nodeId;
}

function navigateFrom(
  nodes: readonly SkeletonNode[],
  navigation: SkeletonNavigation,
  nodeId: bigint,
) {
  const navigator = new SkeletonNavigator(makeNodeAccess(() => nodes));
  return getNodeId(navigator.navigate(navigation, { segmentId: 42n, nodeId }));
}

describe("skeleton navigator", () => {
  it("goes to the parent, child and root of the selected node", () => {
    const nodes = [makeNode(1n, undefined), makeNode(2n, 1n), makeNode(3n, 2n)];
    const navigator = new SkeletonNavigator(makeNodeAccess(() => nodes));
    const selection = { segmentId: 42n, nodeId: 2n };

    expect(
      getNodeId(navigator.navigate(SkeletonNavigation.PARENT, selection)),
    ).toBe(1n);
    expect(
      getNodeId(navigator.navigate(SkeletonNavigation.CHILD, selection)),
    ).toBe(3n);
    expect(
      getNodeId(
        navigator.navigate(SkeletonNavigation.ROOT, {
          segmentId: 42n,
          nodeId: undefined,
        }),
      ),
    ).toBe(1n);
  });

  it("asks to show the skeleton when its nodes are not in memory", () => {
    const navigator = new SkeletonNavigator(makeNodeAccess(() => undefined));

    const result = navigator.navigate(SkeletonNavigation.PARENT, {
      segmentId: 42n,
      nodeId: 2n,
    });

    expect(result).toBe(SkeletonNavigationFailure.NODES_NOT_LOADED);
    expect(
      navigator.describeFailure(
        SkeletonNavigation.PARENT,
        result as SkeletonNavigationFailure,
      ),
    ).toBe(
      "To use skeleton navigation, show this skeleton in Seg, then allow it to finish loading.",
    );
  });

  it("goes to the new parent after the skeleton changes", () => {
    let nodes = [makeNode(1n, undefined), makeNode(2n, 1n), makeNode(3n, 2n)];
    const navigator = new SkeletonNavigator(makeNodeAccess(() => nodes));
    const selection = { segmentId: 42n, nodeId: 3n };
    expect(
      getNodeId(navigator.navigate(SkeletonNavigation.PARENT, selection)),
    ).toBe(2n);

    nodes = [makeNode(1n, undefined), makeNode(2n, 1n), makeNode(3n, 1n)];

    expect(
      getNodeId(navigator.navigate(SkeletonNavigation.PARENT, selection)),
    ).toBe(1n);
  });

  it("reports that the root has no parent", () => {
    const nodes = [makeNode(1n, undefined), makeNode(2n, 1n)];
    const navigator = new SkeletonNavigator(makeNodeAccess(() => nodes));

    const result = navigator.navigate(SkeletonNavigation.PARENT, {
      segmentId: 42n,
      nodeId: 1n,
    });

    expect(result).toBe(SkeletonNavigationFailure.NO_TARGET);
    expect(
      navigator.describeFailure(
        SkeletonNavigation.PARENT,
        result as SkeletonNavigationFailure,
      ),
    ).toBe("Selected node has no parent.");
  });

  it("goes up to the nearest branch point, past unbranched nodes", () => {
    const nodes = [
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(4n, 3n),
      makeNode(5n, 4n),
      makeNode(6n, 3n),
    ];

    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 5n)).toBe(3n);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 3n)).toBe(1n);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 2n)).toBe(1n);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 1n)).toBe(1n);
  });

  it("the branch start of every node in an unbranched skeleton is its root", () => {
    const nodes = [
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(4n, 3n),
    ];

    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 4n)).toBe(1n);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 3n)).toBe(1n);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 2n)).toBe(1n);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 1n)).toBe(1n);
  });

  it("walks past a branch point to the previous branch point or root", () => {
    const nodes = [
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(4n, 2n),
      makeNode(5n, 3n),
      makeNode(6n, 3n),
    ];

    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 6n)).toBe(3n);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 3n)).toBe(2n);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 2n)).toBe(1n);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_START, 1n)).toBe(1n);
  });

  it("prefers a downstream branch point over a leaf as the branch end", () => {
    const nodes = [
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 1n),
      makeNode(4n, 3n),
      makeNode(5n, 4n),
      makeNode(6n, 4n),
    ];

    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_END, 1n)).toBe(4n);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_END, 3n)).toBe(4n);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_END, 2n)).toBe(2n);
  });

  it("picks at random between two equally good branch ends", () => {
    const nodes = [
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(4n, 2n),
      makeNode(5n, 1n),
      makeNode(6n, 5n),
      makeNode(7n, 5n),
    ];
    const random = vi.spyOn(Math, "random");

    random.mockReturnValue(0);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_END, 1n)).toBe(2n);
    random.mockReturnValue(0.99);
    expect(navigateFrom(nodes, SkeletonNavigation.BRANCH_END, 1n)).toBe(5n);
    random.mockRestore();
  });

  it("cycles through collapsed-level nodes and skips regular nodes", () => {
    const nodes = [
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(4n, 1n),
      makeNode(5n, 1n),
      makeNode(6n, 4n),
      makeNode(7n, 4n),
    ];

    expect(navigateFrom(nodes, SkeletonNavigation.NEXT_LEVEL_NODE, 1n)).toBe(
      1n,
    );
    expect(navigateFrom(nodes, SkeletonNavigation.NEXT_LEVEL_NODE, 2n)).toBe(
      2n,
    );
    expect(navigateFrom(nodes, SkeletonNavigation.NEXT_LEVEL_NODE, 5n)).toBe(
      4n,
    );
    expect(navigateFrom(nodes, SkeletonNavigation.NEXT_LEVEL_NODE, 4n)).toBe(
      3n,
    );
    expect(navigateFrom(nodes, SkeletonNavigation.NEXT_LEVEL_NODE, 3n)).toBe(
      5n,
    );
  });

  it("cycles collapsed-level nodes in the collapsed list order", () => {
    const nodes = [
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(4n, 3n),
      makeNode(5n, 3n),
      makeNode(6n, 2n),
      makeNode(7n, 6n),
    ];

    expect(navigateFrom(nodes, SkeletonNavigation.NEXT_LEVEL_NODE, 6n)).toBe(
      6n,
    );
    expect(navigateFrom(nodes, SkeletonNavigation.NEXT_LEVEL_NODE, 7n)).toBe(
      3n,
    );
    expect(navigateFrom(nodes, SkeletonNavigation.NEXT_LEVEL_NODE, 3n)).toBe(
      7n,
    );
  });

  it("goes to the nearest unfinished leaf, up or down the skeleton, and skips true ends", () => {
    const nodes = [
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(4n, 3n, { isTrueEnd: true }),
      makeNode(5n, 3n),
      makeNode(6n, 5n),
      makeNode(7n, 1n),
    ];

    expect(navigateFrom(nodes, SkeletonNavigation.NEAREST_OPEN_LEAF, 3n)).toBe(
      6n,
    );
    expect(navigateFrom(nodes, SkeletonNavigation.NEAREST_OPEN_LEAF, 2n)).toBe(
      7n,
    );
  });

  it("pressed again on the unfinished end it reached, goes to the next nearest one, and wraps around", () => {
    const nodes = [
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(5n, 3n),
      makeNode(6n, 5n),
      makeNode(7n, 1n),
    ];
    const navigator = new SkeletonNavigator(makeNodeAccess(() => nodes));
    const press = (nodeId: bigint) =>
      (
        navigator.navigate(SkeletonNavigation.NEAREST_OPEN_LEAF, {
          segmentId: 42n,
          nodeId,
        }) as SkeletonNode
      ).nodeId;

    expect(press(3n)).toBe(6n);
    expect(press(6n)).toBe(7n);
    expect(press(7n)).toBe(6n);
  });

  it("leaves a selected unfinished end for the nearest other one", () => {
    const nodes = [makeNode(1n, undefined), makeNode(2n, 1n), makeNode(3n, 1n)];

    expect(navigateFrom(nodes, SkeletonNavigation.NEAREST_OPEN_LEAF, 2n)).toBe(
      3n,
    );
  });

  it("reports that no branch is unfinished when every leaf is a true end", () => {
    const nodes = [
      makeNode(1n, undefined),
      makeNode(2n, 1n, { isTrueEnd: true }),
      makeNode(3n, 1n, { isTrueEnd: true }),
    ];
    const navigator = new SkeletonNavigator(makeNodeAccess(() => nodes));

    const result = navigator.navigate(SkeletonNavigation.NEAREST_OPEN_LEAF, {
      segmentId: 42n,
      nodeId: 1n,
    });

    expect(result).toBe(SkeletonNavigationFailure.NO_TARGET);
    expect(
      navigator.describeFailure(
        SkeletonNavigation.NEAREST_OPEN_LEAF,
        result as SkeletonNavigationFailure,
      ),
    ).toBe("No unfinished branch was found in the current skeleton.");
  });
});
