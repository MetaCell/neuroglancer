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
 * @file Resolves a skeleton navigation to its target node or to the reason it fails.
 */

import type { RenderLayerTransformOrError } from "#src/render_coordinate_transform.js";
import type { SkeletonEdge, SkeletonNode } from "#src/skeleton/api.js";
import { SkeletonNavigationGraph } from "#src/skeleton/navigation_graph.js";
import type { WatchableValueInterface } from "#src/trackable_value.js";
import type { NullaryReadonlySignal } from "#src/util/signal.js";

const NO_SEGMENT_SELECTED_MESSAGE = "No segment/skeleton is selected.";
const NO_NODE_SELECTED_MESSAGE =
  "No skeleton node is selected, only go to root is supported on skeleton edges.";
const NODES_NOT_LOADED_MESSAGE =
  "To use skeleton navigation, show this skeleton in Seg, then allow it to finish loading.";
const PICKABLE_NODES_NOT_LOADED_MESSAGE =
  "To use skeleton navigation, show this skeleton in Seg or double-click one of its nodes, then allow its details to finish loading.";

export interface SkeletonNodeAccess {
  // Undefined until every node of the segment is in memory.
  // Repeated reads of one segment return the same array while its nodes are unchanged.
  // A read of another segment can release that array.
  getSegmentNodes(segmentId: bigint): readonly SkeletonNode[] | undefined;
  // Edges that are not parent links.
  getSegmentLoopEdges?(segmentId: bigint): readonly SkeletonEdge[] | undefined;
  readonly parentsInferred: boolean;
  readonly nodesChanged: NullaryReadonlySignal;
  readonly hasPickableNodes: boolean;
  readonly displayState: {
    readonly transform: WatchableValueInterface<RenderLayerTransformOrError>;
  };
}

export enum SkeletonNavigation {
  ROOT,
  PARENT,
  CHILD,
  BRANCH_START,
  BRANCH_END,
  NEXT_BRANCH_END,
  NEAREST_OPEN_LEAF,
}

export enum SkeletonNavigationFailure {
  NO_SEGMENT_SELECTED,
  NODES_NOT_LOADED,
  NO_NODE_SELECTED,
  NO_TARGET,
}

export type SkeletonNavigationResult = SkeletonNode | SkeletonNavigationFailure;

const NO_TARGET_MESSAGES: Partial<Record<SkeletonNavigation, string>> = {
  [SkeletonNavigation.PARENT]: "Selected node has no parent.",
  [SkeletonNavigation.CHILD]: "Selected node has no child.",
  [SkeletonNavigation.NEXT_BRANCH_END]: "Selected node has no sibling branch.",
  [SkeletonNavigation.NEAREST_OPEN_LEAF]:
    "No unfinished branch was found in the current skeleton.",
};

type TargetFinder = (
  graph: SkeletonNavigationGraph,
  nodeId: bigint,
) => SkeletonNode | undefined;

const TARGET_FINDERS: Record<
  Exclude<
    SkeletonNavigation,
    SkeletonNavigation.ROOT | SkeletonNavigation.NEAREST_OPEN_LEAF
  >,
  TargetFinder
> = {
  [SkeletonNavigation.PARENT]: (graph, nodeId) => graph.getParent(nodeId),
  [SkeletonNavigation.CHILD]: (graph, nodeId) => graph.getRandomChild(nodeId),
  [SkeletonNavigation.BRANCH_START]: (graph, nodeId) =>
    graph.getBranchStart(nodeId),
  [SkeletonNavigation.BRANCH_END]: (graph, nodeId) =>
    graph.getBranchEnd(nodeId),
  [SkeletonNavigation.NEXT_BRANCH_END]: (graph, nodeId) =>
    graph.getNextBranchEnd(nodeId),
};

export class SkeletonNavigator {
  private readonly graphs = new WeakMap<
    readonly SkeletonNode[],
    {
      readonly loopEdges: readonly SkeletonEdge[] | undefined;
      readonly graph: SkeletonNavigationGraph;
    }
  >();
  /** Open leaves by distance from where the cycle started, and the one last visited. */
  private openLeafCycle:
    | {
        readonly graph: WeakRef<SkeletonNavigationGraph>;
        readonly leafNodeIds: readonly bigint[];
        index: number;
      }
    | undefined;

  constructor(
    private readonly nodeAccess: WatchableValueInterface<
      SkeletonNodeAccess | undefined
    >,
  ) {}

  getGraph(segmentId: bigint): SkeletonNavigationGraph | undefined {
    const nodeAccess = this.nodeAccess.value;
    const nodes = nodeAccess?.getSegmentNodes(segmentId);
    if (nodes === undefined || nodes.length === 0) return undefined;
    const loopEdges = nodeAccess?.getSegmentLoopEdges?.(segmentId);
    const cached = this.graphs.get(nodes);
    if (cached !== undefined && cached.loopEdges === loopEdges) {
      return cached.graph;
    }
    const graph = new SkeletonNavigationGraph(nodes, loopEdges);
    this.graphs.set(nodes, { loopEdges, graph });
    return graph;
  }

  describeFailure(
    navigation: SkeletonNavigation,
    failure: SkeletonNavigationFailure,
  ): string {
    switch (failure) {
      case SkeletonNavigationFailure.NO_SEGMENT_SELECTED:
        return NO_SEGMENT_SELECTED_MESSAGE;
      case SkeletonNavigationFailure.NODES_NOT_LOADED:
        return (this.nodeAccess.value?.hasPickableNodes ?? false)
          ? PICKABLE_NODES_NOT_LOADED_MESSAGE
          : NODES_NOT_LOADED_MESSAGE;
      case SkeletonNavigationFailure.NO_NODE_SELECTED:
        return NO_NODE_SELECTED_MESSAGE;
      case SkeletonNavigationFailure.NO_TARGET: {
        const message = NO_TARGET_MESSAGES[navigation];
        if (message === undefined) {
          throw new Error(
            `Skeleton navigation ${SkeletonNavigation[navigation]} always has a target.`,
          );
        }
        return message;
      }
    }
  }

  /** Repeated from the leaf it last returned, it returns the next nearest, and wraps. */
  private getNextOpenLeaf(graph: SkeletonNavigationGraph, nodeId: bigint) {
    const cycle = this.openLeafCycle;
    if (
      cycle !== undefined &&
      cycle.graph.deref() === graph &&
      cycle.leafNodeIds[cycle.index] === nodeId
    ) {
      cycle.index = (cycle.index + 1) % cycle.leafNodeIds.length;
      return graph.getNode(cycle.leafNodeIds[cycle.index]);
    }
    const leafNodeIds = graph.getOpenLeafIds(nodeId);
    if (leafNodeIds.length === 0) {
      this.openLeafCycle = undefined;
      return undefined;
    }
    const index = leafNodeIds[0] === nodeId ? 1 % leafNodeIds.length : 0;
    this.openLeafCycle = { graph: new WeakRef(graph), leafNodeIds, index };
    return graph.getNode(leafNodeIds[index]);
  }

  navigate(
    navigation: SkeletonNavigation,
    selection: {
      readonly segmentId: bigint | undefined;
      readonly nodeId: bigint | undefined;
    },
  ): SkeletonNavigationResult {
    const { segmentId, nodeId } = selection;
    if (segmentId === undefined) {
      return SkeletonNavigationFailure.NO_SEGMENT_SELECTED;
    }
    const graph = this.getGraph(segmentId);
    if (graph === undefined) return SkeletonNavigationFailure.NODES_NOT_LOADED;
    if (navigation === SkeletonNavigation.ROOT) {
      return graph.getRoot();
    }
    if (nodeId === undefined || graph.getNode(nodeId) === undefined) {
      return SkeletonNavigationFailure.NO_NODE_SELECTED;
    }
    const target =
      navigation === SkeletonNavigation.NEAREST_OPEN_LEAF
        ? this.getNextOpenLeaf(graph, nodeId)
        : TARGET_FINDERS[navigation](graph, nodeId);
    return target ?? SkeletonNavigationFailure.NO_TARGET;
  }
}
