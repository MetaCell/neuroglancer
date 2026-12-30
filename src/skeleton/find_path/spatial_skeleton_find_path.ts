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
 * @file Keeps the Find Path endpoints of one spatial skeleton source on their
 * nodes, finds the path between them in the complete skeleton, and shows both.
 */

import type { AnnotationLayerState } from "#src/annotation/annotation_layer_state.js";
import { LocalAnnotationSource } from "#src/annotation/index.js";
import type { SpatialSkeletonResolvedPreviewUiHints } from "#src/skeleton/edit_queue/preview_ui_hints.js";
import type {
  SpatialSkeletonFindPathEndpoint,
  SpatialSkeletonFindPathState,
} from "#src/skeleton/find_path/find_path.js";
import { SpatialSkeletonFindPathAnnotations } from "#src/skeleton/find_path/find_path_annotations.js";
import type {
  SkeletonNavigationGraph,
  SkeletonNavigationTarget,
  SkeletonNavigator,
} from "#src/skeleton/navigation.js";
import { getPathBetweenNodes } from "#src/skeleton/navigation.js";
import type { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import { RefCounted } from "#src/util/disposable.js";
import { NullarySignal } from "#src/util/signal.js";

export enum SpatialSkeletonFindPathStatus {
  SELECT_FIRST_NODE,
  SELECT_SECOND_NODE,
  DIFFERENT_SEGMENTS,
  SKELETON_NOT_LOADED,
  NO_PATH,
  PATH_FOUND,
}

export enum SpatialSkeletonFindPathSelection {
  ACCEPTED,
  BOTH_SELECTED,
  DIFFERENT_SEGMENT,
  SAME_NODE,
}

export interface SpatialSkeletonFindPathOptions {
  readonly state: SpatialSkeletonFindPathState;
  readonly annotationLayerState: AnnotationLayerState;
  readonly navigator: Pick<SkeletonNavigator, "getGraph">;
  readonly skeletonStore: Pick<CompleteSkeletonStore, "changed" | "getNode">;
}

interface ComputedPath {
  readonly source: SpatialSkeletonFindPathEndpoint | undefined;
  readonly target: SpatialSkeletonFindPathEndpoint | undefined;
  readonly sourceGraph: SkeletonNavigationGraph | undefined;
  readonly targetGraph: SkeletonNavigationGraph | undefined;
  readonly status: SpatialSkeletonFindPathStatus;
  readonly path: readonly SkeletonNavigationTarget[] | undefined;
}

function positionsEqual(first: ArrayLike<number>, second: ArrayLike<number>) {
  return (
    first[0] === second[0] && first[1] === second[1] && first[2] === second[2]
  );
}

export class SpatialSkeletonFindPath extends RefCounted {
  readonly changed = new NullarySignal();
  readonly annotationLayerState: AnnotationLayerState;
  readonly annotations: SpatialSkeletonFindPathAnnotations;
  private computed: ComputedPath = {
    source: undefined,
    target: undefined,
    sourceGraph: undefined,
    targetGraph: undefined,
    status: SpatialSkeletonFindPathStatus.SELECT_FIRST_NODE,
    path: undefined,
  };

  constructor(private readonly options: SpatialSkeletonFindPathOptions) {
    super();
    const { state, annotationLayerState, skeletonStore } = options;
    const annotationSource = annotationLayerState.source;
    if (!(annotationSource instanceof LocalAnnotationSource)) {
      throw new Error("Find Path requires a local annotation source.");
    }
    this.annotationLayerState = annotationLayerState;
    this.annotations = this.registerDisposer(
      new SpatialSkeletonFindPathAnnotations({
        annotationSource,
        onSourceDeleted: () => state.setSource(undefined),
        onTargetDeleted: () => state.setTarget(undefined),
        onPathDeleted: () => state.clear(),
      }),
    );
    this.registerDisposer(state.changed.add(() => this.update()));
    this.registerDisposer(skeletonStore.changed.add(() => this.followNodes()));
    this.followNodes();
  }

  get source() {
    return this.options.state.source;
  }

  get target() {
    return this.options.state.target;
  }

  get status() {
    return this.computed.status;
  }

  get path() {
    return this.computed.path;
  }

  selectNode(
    endpoint: SpatialSkeletonFindPathEndpoint,
  ): SpatialSkeletonFindPathSelection {
    const { state } = this.options;
    const { source, target } = state;
    if (source !== undefined && target !== undefined) {
      return SpatialSkeletonFindPathSelection.BOTH_SELECTED;
    }
    const otherEndpoint = source ?? target;
    if (otherEndpoint !== undefined) {
      if (otherEndpoint.segmentId !== endpoint.segmentId) {
        return SpatialSkeletonFindPathSelection.DIFFERENT_SEGMENT;
      }
      if (otherEndpoint.nodeId === endpoint.nodeId) {
        return SpatialSkeletonFindPathSelection.SAME_NODE;
      }
    }
    if (source === undefined) {
      state.setSource(endpoint);
    } else {
      state.setTarget(endpoint);
    }
    return SpatialSkeletonFindPathSelection.ACCEPTED;
  }

  clear() {
    this.options.state.clear();
  }

  applyPreviewUiHints(
    hints: Pick<
      SpatialSkeletonResolvedPreviewUiHints,
      "nodeIdRemappings" | "segmentIdRemappings"
    >,
  ) {
    const remap = (endpoint: SpatialSkeletonFindPathEndpoint | undefined) => {
      if (endpoint === undefined) return undefined;
      const nodeId =
        hints.nodeIdRemappings.get(endpoint.nodeId) ?? endpoint.nodeId;
      const remappedSegmentId = hints.segmentIdRemappings.get(
        endpoint.segmentId,
      );
      const segmentId =
        remappedSegmentId === undefined || remappedSegmentId === 0n
          ? endpoint.segmentId
          : remappedSegmentId;
      if (nodeId === endpoint.nodeId && segmentId === endpoint.segmentId) {
        return endpoint;
      }
      return { nodeId, segmentId, position: endpoint.position };
    };
    const { state } = this.options;
    state.setEndpoints(remap(state.source), remap(state.target));
  }

  // Merge, split and rollback can move a node to another skeleton without an id remap.
  private followNodes() {
    const { state, skeletonStore } = this.options;
    const follow = (endpoint: SpatialSkeletonFindPathEndpoint | undefined) => {
      if (endpoint === undefined) return undefined;
      const node = skeletonStore.getNode(endpoint.nodeId);
      if (
        node === undefined ||
        (node.segmentId === endpoint.segmentId &&
          positionsEqual(node.position, endpoint.position))
      ) {
        return endpoint;
      }
      return {
        nodeId: endpoint.nodeId,
        segmentId: node.segmentId,
        position: new Float32Array(node.position),
      };
    };
    state.setEndpoints(follow(state.source), follow(state.target));
    this.update();
  }

  private update() {
    const { state, navigator } = this.options;
    const { source, target } = state;
    const sourceGraph =
      source === undefined ? undefined : navigator.getGraph(source.segmentId);
    const targetGraph =
      target === undefined
        ? undefined
        : target.segmentId === source?.segmentId
          ? sourceGraph
          : navigator.getGraph(target.segmentId);
    const { computed } = this;
    if (
      computed.source === source &&
      computed.target === target &&
      computed.sourceGraph === sourceGraph &&
      computed.targetGraph === targetGraph
    ) {
      return;
    }
    const sourceRemoved =
      sourceGraph !== undefined && !sourceGraph.nodeById.has(source!.nodeId);
    const targetRemoved =
      targetGraph !== undefined && !targetGraph.nodeById.has(target!.nodeId);
    if (sourceRemoved || targetRemoved) {
      state.setEndpoints(
        sourceRemoved ? undefined : source,
        targetRemoved ? undefined : target,
      );
      return;
    }

    let status: SpatialSkeletonFindPathStatus;
    let path: readonly SkeletonNavigationTarget[] | undefined;
    if (source === undefined) {
      status = SpatialSkeletonFindPathStatus.SELECT_FIRST_NODE;
    } else if (target === undefined) {
      status = SpatialSkeletonFindPathStatus.SELECT_SECOND_NODE;
    } else if (source.segmentId !== target.segmentId) {
      status = SpatialSkeletonFindPathStatus.DIFFERENT_SEGMENTS;
    } else if (sourceGraph === undefined) {
      status = SpatialSkeletonFindPathStatus.SKELETON_NOT_LOADED;
    } else {
      path = getPathBetweenNodes(sourceGraph, source.nodeId, target.nodeId);
      status =
        path === undefined
          ? SpatialSkeletonFindPathStatus.NO_PATH
          : SpatialSkeletonFindPathStatus.PATH_FOUND;
    }
    this.computed = {
      source,
      target,
      sourceGraph,
      targetGraph,
      status,
      path,
    };
    this.annotations.show(source, target, path);
    this.changed.dispatch();
  }
}
