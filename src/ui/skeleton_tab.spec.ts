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
import { buildSkeletonNavigationGraph } from "#src/skeleton/navigation.js";
import { SkeletonNodeFilterType } from "#src/skeleton/node_attributes.js";
import {
  buildSkeletonSegmentRows,
  buildSkeletonVirtualListItems,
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
    const graph = buildSkeletonNavigationGraph([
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
    const graph = buildSkeletonNavigationGraph([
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
    const graph = buildSkeletonNavigationGraph([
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
    const graph = buildSkeletonNavigationGraph([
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
    const graph = buildSkeletonNavigationGraph([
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

  it("separates true ends from virtual ends among the leaves", () => {
    const graph = buildSkeletonNavigationGraph([
      makeNode(40n, undefined),
      makeNode(41n, 40n, { isTrueEnd: true }),
      makeNode(42n, 40n),
    ]);
    const listNodeIds = (nodeFilterType: SkeletonNodeFilterType) =>
      buildSkeletonSegmentRows(20380n, graph, {
        filterText: "",
        nodeFilterType,
        getNodeDescription: () => undefined,
      }).rows.map((row) => row.node.nodeId);

    expect(listNodeIds(SkeletonNodeFilterType.TRUE_END)).toEqual([41n]);
    expect(listNodeIds(SkeletonNodeFilterType.VIRTUAL_END)).toEqual([42n]);
  });

  it("the Has description filter lists only nodes whose description is not blank", () => {
    const graph = buildSkeletonNavigationGraph([
      makeNode(30n, undefined),
      makeNode(31n, 30n, { description: "has description" }),
      makeNode(32n, 30n, { description: "" }),
      makeNode(33n, 30n, { description: "   " }),
    ]);

    const state = buildSkeletonSegmentRows(20380n, graph, {
      filterText: "",
      nodeFilterType: SkeletonNodeFilterType.HAS_DESCRIPTION,
      getNodeDescription: (node) => node.description,
    });

    expect(state.rows.map((row) => row.node.nodeId)).toEqual([31n]);
  });

  it("gives each row the nodes that close a loop with it", () => {
    const graph = buildSkeletonNavigationGraph(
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
    const graph = buildSkeletonNavigationGraph([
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

    const flattened = buildSkeletonVirtualListItems(segmentState, "empty");

    expect(flattened.items.map((item) => item.kind)).toEqual([
      "segment",
      "node",
      "node",
    ]);
    expect(
      flattened.items
        .filter((item) => item.kind === "node")
        .map((item) => item.row.node.nodeId),
    ).toEqual([1n, 3n]);
    expect(flattened.listIndexByNodeId.get(1n)).toBe(1);
    expect(flattened.listIndexByNodeId.get(3n)).toBe(2);
  });

  it("shows one message row when no skeleton is shown", () => {
    const flattened = buildSkeletonVirtualListItems(
      undefined,
      "Select a skeleton to view its nodes.",
    );

    expect(flattened.items).toEqual([
      {
        kind: "empty",
        text: "Select a skeleton to view its nodes.",
      },
    ]);
    expect(flattened.listIndexByNodeId.size).toBe(0);
  });

  it("lists more than 10,000 nodes without truncating", () => {
    const leafCount = 10001;
    const nodes = [makeNode(1n, undefined)];
    for (let i = 0; i < leafCount; ++i) {
      nodes.push(makeNode(BigInt(i + 2), 1n));
    }
    const graph = buildSkeletonNavigationGraph(nodes);
    const segmentState = {
      ...buildSkeletonSegmentRows(20380n, graph, {
        filterText: "",
        nodeFilterType: SkeletonNodeFilterType.NONE,
        getNodeDescription() {
          return undefined;
        },
      }),
      segmentLabel: undefined,
    };

    const flattened = buildSkeletonVirtualListItems(segmentState, "empty");

    expect(segmentState.displayedNodeCount).toBeGreaterThan(10_000);
    expect(flattened.items.length).toBe(segmentState.displayedNodeCount + 1);
    expect(flattened.listIndexByNodeId.get(BigInt(leafCount + 1))).toBe(
      leafCount + 1,
    );
  });
});

describe("Skeleton tab empty list message", () => {
  it("explains how to obtain node details when a hovered or selected skeleton has no complete details", () => {
    const text = getSkeletonEmptyListText({
      activeSegmentId: undefined,
      selectedSegmentDetailsUnavailable: true,
      segmentState: undefined,
      filterText: "",
      nodeFilterType: SkeletonNodeFilterType.DEFAULT,
      hasPickableNodes: true,
    });

    expect(text).toContain("show it in Seg or double-click one of its nodes");
    expect(text).toContain("allow its details to finish loading");
    expect(text).not.toMatch(/is selected|non-visible/i);
  });

  it("asks the user to hover over or select a node when there is no skeleton context", () => {
    const text = getSkeletonEmptyListText({
      activeSegmentId: undefined,
      selectedSegmentDetailsUnavailable: false,
      segmentState: undefined,
      filterText: "",
      nodeFilterType: SkeletonNodeFilterType.DEFAULT,
      hasPickableNodes: true,
    });

    expect(text).toBe(
      "Hover over or select a skeleton node to view its skeleton's nodes.",
    );
  });

  it("reports no loaded nodes for a skeleton whose nodes are not in memory", () => {
    const text = getSkeletonEmptyListText({
      activeSegmentId: 20380n,
      selectedSegmentDetailsUnavailable: false,
      segmentState: undefined,
      filterText: "",
      nodeFilterType: SkeletonNodeFilterType.DEFAULT,
      hasPickableNodes: true,
    });

    expect(text).toBe("No loaded nodes.");
  });

  it("reports no matching nodes when a filter excludes all loaded nodes", () => {
    const graph = buildSkeletonNavigationGraph([makeNode(1n, undefined)]);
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
