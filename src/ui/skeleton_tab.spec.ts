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
import {
  SkeletonDisplayNodeType,
  SkeletonNodeFilterType,
} from "#src/skeleton/node_attributes.js";
import {
  buildSkeletonListItems,
  buildSkeletonSegmentRows,
  getSkeletonEmptyListText,
} from "#src/ui/skeleton_tab_rows.js";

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
    segmentId: 20380n,
    parentNodeId,
    position: new Float32Array([
      Number(nodeId),
      Number(nodeId) + 1,
      Number(nodeId) + 2,
    ]),
    description: options.description,
    ...(options.isTrueEnd ? { attributes: { true_end: [1] } } : {}),
  };
}

describe("Skeleton tab node list", () => {
  it("lists only the nodes that match the search text, not their ancestors", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
      makeNode(4n, 2n),
    ]);

    const state = buildSkeletonSegmentRows(20380n, graph, {
      filterText: "target",
      nodeFilterType: SkeletonNodeFilterType.NONE,
      getNodeDescription(node) {
        return node.nodeId === 4n ? "target" : undefined;
      },
    });

    expect(state.matchedNodeCount).toBe(1);
    expect(state.displayedNodeCount).toBe(1);
    expect(state.branchCount).toBe(1);
    expect(state.rows.map((row) => row.node.nodeId)).toEqual([4n]);
  });

  it.each([
    ["coordinates", "101 102 103"],
    ["segment id", "20380"],
    ["true end state", "true end"],
  ])("search text does not match a node's %s", (_, filterText) => {
    const graph = new SkeletonNavigationGraph([
      makeNode(101n, undefined, { isTrueEnd: true }),
      makeNode(102n, 101n),
    ]);

    const state = buildSkeletonSegmentRows(20380n, graph, {
      filterText,
      nodeFilterType: SkeletonNodeFilterType.NONE,
      getNodeDescription() {
        return undefined;
      },
    });

    expect(state.matchedNodeCount).toBe(0);
    expect(state.displayedNodeCount).toBe(0);
  });

  it("the Default filter hides unbranched nodes from the list but counts them as matches", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(10n, undefined),
      makeNode(11n, 10n),
      makeNode(12n, 11n),
    ]);

    const state = buildSkeletonSegmentRows(20380n, graph, {
      filterText: "",
      nodeFilterType: SkeletonNodeFilterType.DEFAULT,
      getNodeDescription() {
        return undefined;
      },
    });

    expect(state.matchedNodeCount).toBe(3);
    expect(state.displayedNodeCount).toBe(2);
    expect(state.branchCount).toBe(1);
    expect(state.rows.map((row) => row.node.nodeId)).toEqual([10n, 12n]);
  });

  it("the None filter lists every node, including unbranched ones", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(10n, undefined),
      makeNode(11n, 10n),
      makeNode(12n, 11n),
    ]);

    const state = buildSkeletonSegmentRows(20380n, graph, {
      filterText: "",
      nodeFilterType: SkeletonNodeFilterType.NONE,
      getNodeDescription() {
        return undefined;
      },
    });

    expect(state.matchedNodeCount).toBe(3);
    expect(state.displayedNodeCount).toBe(3);
    expect(state.rows.map((row) => row.node.nodeId)).toEqual([10n, 11n, 12n]);
  });

  it("the Leaf filter counts each listed leaf as its own branch", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(20n, undefined),
      makeNode(21n, 20n),
      makeNode(22n, 20n),
    ]);

    const state = buildSkeletonSegmentRows(20380n, graph, {
      filterText: "",
      nodeFilterType: SkeletonNodeFilterType.LEAF,
      getNodeDescription() {
        return undefined;
      },
    });

    expect(state.matchedNodeCount).toBe(2);
    expect(state.displayedNodeCount).toBe(2);
    expect(state.branchCount).toBe(2);
    expect(state.rows.map((row) => row.node.nodeId)).toEqual([21n, 22n]);
  });

  it("counts branches and finds parents when node ids are large and in mixed order", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(9000000000000000007n, 9000000000000000002n, {
        description: "target",
      }),
      makeNode(9000000000000000005n, 9000000000000000009n, {
        description: "target",
      }),
      makeNode(9000000000000000009n, 9000000000000000001n, {
        description: "target",
      }),
      makeNode(9000000000000000002n, 9000000000000000009n, {
        description: "target",
      }),
      makeNode(9000000000000000003n, 9000000000000000002n),
    ]);

    const state = buildSkeletonSegmentRows(20380n, graph, {
      filterText: "target",
      nodeFilterType: SkeletonNodeFilterType.NONE,
      getNodeDescription: (node) => node.description,
    });

    expect(state.rows.map(({ node, type }) => [node.nodeId, type])).toEqual([
      [9000000000000000009n, SkeletonDisplayNodeType.ROOT],
      [9000000000000000005n, SkeletonDisplayNodeType.LEAF],
      [9000000000000000002n, SkeletonDisplayNodeType.BRANCH_START],
      [9000000000000000007n, SkeletonDisplayNodeType.LEAF],
    ]);
    expect(state.branchCount).toBe(2);
    expect(state.matchedNodeCount).toBe(4);
  });

  it("gives each row the nodes that close a loop with it", () => {
    const graph = new SkeletonNavigationGraph(
      [
        makeNode(0n, undefined),
        makeNode(5n, 0n),
        makeNode(9n, 5n),
        makeNode(2n, 5n),
        makeNode(10n, 2n),
      ],
      [{ firstNodeId: 2n, secondNodeId: 9n }],
    );

    const state = buildSkeletonSegmentRows(20380n, graph, {
      filterText: "",
      nodeFilterType: SkeletonNodeFilterType.NONE,
      getNodeDescription: () => undefined,
    });

    expect(
      new Map(
        state.rows.map((row) => [
          row.node.nodeId,
          row.loopNeighbors.map((neighbor) => neighbor.nodeId),
        ]),
      ),
    ).toEqual(
      new Map([
        [0n, []],
        [5n, []],
        [9n, [2n]],
        [2n, [9n]],
        [10n, []],
      ]),
    );
  });
});

describe("Skeleton tab list items", () => {
  it("lists the selected skeleton's row followed by its node rows", () => {
    const graph = new SkeletonNavigationGraph([
      makeNode(1n, undefined),
      makeNode(2n, 1n),
      makeNode(3n, 2n),
    ]);
    const segmentState = {
      ...buildSkeletonSegmentRows(20380n, graph, {
        filterText: "",
        nodeFilterType: SkeletonNodeFilterType.DEFAULT,
        getNodeDescription() {
          return undefined;
        },
      }),
      segmentLabel: "selected segment",
    };

    const items = buildSkeletonListItems(segmentState, "empty");

    expect(items.map((item) => item.kind)).toEqual(["segment", "node", "node"]);
    expect(
      items
        .filter((item) => item.kind === "node")
        .map((item) => item.row.node.nodeId),
    ).toEqual([1n, 3n]);
  });
});

describe("Skeleton tab empty list message", () => {
  it("reports no matching nodes when a filter excludes all loaded nodes", () => {
    const graph = new SkeletonNavigationGraph([makeNode(1n, undefined)]);
    const segmentState = {
      ...buildSkeletonSegmentRows(20380n, graph, {
        filterText: "no-match",
        nodeFilterType: SkeletonNodeFilterType.DEFAULT,
        getNodeDescription() {
          return undefined;
        },
      }),
      segmentLabel: undefined,
    };

    const text = getSkeletonEmptyListText({
      activeSegmentId: 20380n,
      selectedSegmentDetailsUnavailable: false,
      segmentState,
      filterText: "no-match",
      nodeFilterType: SkeletonNodeFilterType.DEFAULT,
      hasPickableNodes: true,
    });

    expect(text).toBe("No matching nodes.");
  });
});
