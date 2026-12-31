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

/**
 * @file Derives the rows, counts and messages of the Skeleton tab without the DOM.
 */

import type { SkeletonNode } from "#src/skeleton/api.js";
import type { SkeletonNavigationGraph } from "#src/skeleton/navigation_graph.js";
import {
  isSkeletonNodeTrueEnd,
  classifySkeletonDisplayNodeType as classifyNodeType,
  matchesSkeletonNodeFilter,
  SkeletonDisplayNodeType,
  SkeletonNodeFilterType,
} from "#src/skeleton/node_attributes.js";

type SkeletonNodeType = SkeletonDisplayNodeType;

function nodeMatchesFilter(
  node: SkeletonNode,
  filterText: string,
  description: string | undefined,
) {
  if (filterText.length === 0) return true;
  if (String(node.nodeId).includes(filterText)) return true;
  return description?.toLowerCase().includes(filterText) ?? false;
}

export interface SkeletonNodeRow {
  node: SkeletonNode;
  type: SkeletonNodeType;
  isLeaf: boolean;
  loopNeighbors: readonly SkeletonNode[];
}

export interface SkeletonSegmentRows {
  segmentId: bigint;
  totalNodeCount: number;
  matchedNodeCount: number;
  displayedNodeCount: number;
  branchCount: number;
  connectedPartCount: number;
  rows: readonly SkeletonNodeRow[];
}

export function buildSkeletonSegmentRows(
  segmentId: bigint,
  graph: SkeletonNavigationGraph,
  options: {
    filterText: string;
    nodeFilterType: SkeletonNodeFilterType;
    getNodeDescription: (node: SkeletonNode) => string | undefined;
  },
): SkeletonSegmentRows {
  const { filterText, nodeFilterType, getNodeDescription } = options;
  // A narrowed view shows every match, including regular chain nodes.
  const hasActiveFilter =
    filterText.length > 0 || nodeFilterType !== SkeletonNodeFilterType.DEFAULT;
  const rows: SkeletonNodeRow[] = [];
  const { matchedNodeCount, branchCount } = graph.visitNodes(
    (node, childCount, parentInTree) => {
      const isLeaf = childCount === 0;
      if (
        hasActiveFilter &&
        !(
          matchesSkeletonNodeFilter(nodeFilterType, { isLeaf }) &&
          nodeMatchesFilter(node, filterText, getNodeDescription(node))
        )
      ) {
        return false;
      }
      const type = classifyNodeType(node, childCount, parentInTree);
      const isCollapsed =
        !hasActiveFilter &&
        type === SkeletonDisplayNodeType.REGULAR &&
        !isSkeletonNodeTrueEnd(node);
      if (!isCollapsed) {
        const loopNeighbors = graph.getLoopNeighbors(node.nodeId);
        rows.push({ node, type, isLeaf, loopNeighbors });
      }
      return true;
    },
  );
  return {
    segmentId,
    totalNodeCount: graph.nodeCount,
    matchedNodeCount,
    displayedNodeCount: rows.length,
    branchCount,
    connectedPartCount: graph.connectedPartCount,
    rows,
  };
}

const SKELETON_DETAILS_UNAVAILABLE_LIST_MESSAGE =
  "To view this skeleton's nodes, show it in Seg, then allow it to finish loading.";
const PICKABLE_SKELETON_DETAILS_UNAVAILABLE_LIST_MESSAGE =
  "To view this skeleton's nodes, show it in Seg or double-click one of its nodes, then allow its details to finish loading.";

export type SegmentDisplayState = SkeletonSegmentRows & {
  segmentLabel: string | undefined;
};

export type SkeletonListItem =
  | { kind: "segment"; segmentState: SegmentDisplayState }
  | { kind: "node"; row: SkeletonNodeRow }
  | { kind: "empty"; text: string };

export function buildSkeletonListItems(
  segmentState: SegmentDisplayState | undefined,
  emptyText: string,
): SkeletonListItem[] {
  if (segmentState === undefined || segmentState.displayedNodeCount === 0) {
    return [{ kind: "empty", text: emptyText }];
  }
  const items: SkeletonListItem[] = [{ kind: "segment", segmentState }];
  for (const row of segmentState.rows) {
    items.push({ kind: "node", row });
  }
  return items;
}

export function getSkeletonEmptyListText(options: {
  activeSegmentId: bigint | undefined;
  selectedSegmentDetailsUnavailable: boolean;
  segmentState: SegmentDisplayState | undefined;
  filterText: string;
  nodeFilterType: SkeletonNodeFilterType;
  hasPickableNodes: boolean;
}): string {
  const {
    activeSegmentId,
    selectedSegmentDetailsUnavailable,
    segmentState,
    filterText,
    nodeFilterType,
    hasPickableNodes,
  } = options;
  if (activeSegmentId === undefined) {
    if (selectedSegmentDetailsUnavailable) {
      return hasPickableNodes
        ? PICKABLE_SKELETON_DETAILS_UNAVAILABLE_LIST_MESSAGE
        : SKELETON_DETAILS_UNAVAILABLE_LIST_MESSAGE;
    }
    return hasPickableNodes
      ? "Hover over or select a skeleton node to view its skeleton's nodes."
      : "Select a skeleton to view its nodes.";
  }
  if (
    segmentState === undefined ||
    segmentState.totalNodeCount === 0 ||
    (filterText.length === 0 &&
      (nodeFilterType === SkeletonNodeFilterType.DEFAULT ||
        nodeFilterType === SkeletonNodeFilterType.NONE))
  ) {
    return "No loaded nodes.";
  }
  return "No matching nodes.";
}
