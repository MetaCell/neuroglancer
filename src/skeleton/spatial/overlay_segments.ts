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
 * @file Chooses the skeletons drawn from all their nodes instead of from spatial index chunks.
 */

import type { VisibleSegmentsState } from "#src/segmentation_display_state/base.js";
import { getVisibleSegments } from "#src/segmentation_display_state/base.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import {
  type CompleteSkeletonStore,
  MAX_CONCURRENT_FULL_SEGMENT_NODE_FETCHES,
} from "#src/skeleton/spatial/complete_skeleton_store.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import type { WatchableValueInterface } from "#src/trackable_value.js";
import { WatchableValue } from "#src/trackable_value.js";
import { Uint64Set } from "#src/uint64_set.js";
import { arraysEqual } from "#src/util/array.js";
import { bigintCompare } from "#src/util/bigint.js";
import { RefCounted } from "#src/util/disposable.js";
import { NullarySignal } from "#src/util/signal.js";

export interface SpatiallyIndexedSkeletonOverlayNodeLike {
  nodeId: bigint;
  segmentId: bigint;
  position: ArrayLike<number>;
  parentNodeId?: bigint;
}

export interface SpatiallyIndexedSkeletonOverlayGeometry {
  positions: Float32Array;
  segmentIds: BigUint64Array;
  nodeIds: BigUint64Array;
  indices: Uint32Array;
  numVertices: number;
}

function writeSpatiallyIndexedSkeletonOverlayNodePositions(
  orderedNodes: readonly SpatiallyIndexedSkeletonOverlayNodeLike[],
  positions: Float32Array,
) {
  for (let index = 0; index < orderedNodes.length; ++index) {
    const node = orderedNodes[index];
    const position = node.position;
    const baseOffset = index * 3;
    positions[baseOffset] = Number(position[0] ?? 0);
    positions[baseOffset + 1] = Number(position[1] ?? 0);
    positions[baseOffset + 2] = Number(position[2] ?? 0);
  }
}

export function buildSpatiallyIndexedSkeletonOverlayGeometry(
  segmentNodeSets: readonly (readonly SpatiallyIndexedSkeletonOverlayNodeLike[])[],
): SpatiallyIndexedSkeletonOverlayGeometry {
  const nodeIndex = new Map<bigint, number>();
  const orderedNodes: SpatiallyIndexedSkeletonOverlayNodeLike[] = [];

  for (const segmentNodes of segmentNodeSets) {
    for (const node of segmentNodes) {
      if (nodeIndex.has(node.nodeId)) continue;
      nodeIndex.set(node.nodeId, orderedNodes.length);
      orderedNodes.push(node);
    }
  }

  const numVertices = orderedNodes.length;
  const positions = new Float32Array(numVertices * 3);
  const nodeIds = new BigUint64Array(numVertices);
  const segmentIds = new BigUint64Array(numVertices);
  writeSpatiallyIndexedSkeletonOverlayNodePositions(orderedNodes, positions);
  orderedNodes.forEach((node, index) => {
    segmentIds[index] = node.segmentId;
    nodeIds[index] = node.nodeId;
  });

  const indices: number[] = [];
  orderedNodes.forEach((node, childIndex) => {
    if (node.parentNodeId === undefined) return;
    const parentIndex = nodeIndex.get(node.parentNodeId);
    if (parentIndex === undefined) return;
    indices.push(childIndex, parentIndex);
  });

  return {
    positions,
    segmentIds,
    nodeIds,
    indices: new Uint32Array(indices),
    numVertices,
  };
}

const MAX_RETAINED_OVERLAY_SEGMENTS = 24;

// A node costs about 400 bytes, so this is about 400 MB.
export const COMPLETE_SKELETON_NODE_LIMIT = 1_000_000;

function mergeSpatiallyIndexedSkeletonOverlaySegmentIds(
  activeSegmentIds: readonly bigint[],
  retainedSegmentIds: readonly bigint[],
) {
  const mergedSegmentIds = new Set<bigint>();
  for (const segmentId of [...activeSegmentIds, ...retainedSegmentIds]) {
    if (segmentId === 0n) continue;
    mergedSegmentIds.add(segmentId);
  }
  return [...mergedSegmentIds].sort(bigintCompare);
}

export type SkeletonOverlaySegmentsStore = Pick<
  CompleteSkeletonStore,
  | "changed"
  | "getSegmentNodes"
  | "evictInactive"
  | "fetchSegmentNodes"
  | "getSegmentGeneration"
>;

export interface SkeletonOverlaySegmentsOptions {
  readonly segmentationGroupState: WatchableValueInterface<VisibleSegmentsState>;
  /** Stays downloaded even when it is not drawn. */
  readonly inspectedSegmentId: WatchableValueInterface<bigint | undefined>;
  readonly skeletonStore: SkeletonOverlaySegmentsStore;
  /** No further skeleton loads once the loaded ones reach this, except inspected and retained ones. */
  readonly nodeLimit: number;
}

interface OverlaySegmentEntry {
  readonly nodes: readonly SkeletonNode[];
}

export class SkeletonOverlaySegments extends RefCounted {
  readonly changed = new NullarySignal();
  readonly browseExcludedSegments = this.registerDisposer(new Uint64Set());
  private readonly segmentsOverNodeLimitValue = new WatchableValue<
    readonly bigint[]
  >([]);
  /** Drawn from spatial index chunks, because the node limit is reached. */
  readonly segmentsOverNodeLimit: Readonly<
    WatchableValueInterface<readonly bigint[]>
  > = this.segmentsOverNodeLimitValue;
  // Least recently retained first.
  private readonly retainedSegments = new Set<bigint>();
  private readonly temporaryBrowseExclusions = new Set<{ segmentId: bigint }>();
  private readonly pendingLoads = new Set<bigint>();
  /** The store generation of each skeleton whose load failed. A new generation loads it again. */
  private readonly failedLoads = new Map<bigint, number>();
  // Least recently loaded or inspected first.
  private readonly entries = new Map<bigint, OverlaySegmentEntry>();
  private readonly geometries = new Map<
    bigint,
    SpatiallyIndexedSkeletonOverlayGeometry
  >();
  /** Advances when the pool, an exclusion or the set of built geometries changes. */
  private membershipGeneration = 0;
  private geometriesFrameNumber = -1;
  private renderSegmentIds: bigint[] = [];
  private renderSegmentIdsKey:
    | {
        readonly visibleSegments: Uint64Set;
        readonly generation: number;
        readonly membershipGeneration: number;
      }
    | undefined;
  private browseExclusionKey:
    | {
        readonly visibleSegments: Uint64Set;
        readonly generation: number;
        readonly membershipGeneration: number;
        readonly storeGeneration: number;
      }
    | undefined;

  constructor(private readonly options: SkeletonOverlaySegmentsOptions) {
    super();
  }

  retain(segmentId: bigint): void {
    if (segmentId === 0n) return;
    const { retainedSegments } = this;
    const alreadyRetained = retainedSegments.delete(segmentId);
    retainedSegments.add(segmentId);
    if (alreadyRetained) return;
    if (retainedSegments.size > MAX_RETAINED_OVERLAY_SEGMENTS) {
      retainedSegments.delete(retainedSegments.values().next().value!);
    }
    this.markMembershipChanged();
  }

  clear(): void {
    this.retainedSegments.clear();
    this.temporaryBrowseExclusions.clear();
    this.pendingLoads.clear();
    this.failedLoads.clear();
    this.entries.clear();
    this.geometries.clear();
    this.geometriesFrameNumber = -1;
    this.segmentsOverNodeLimitValue.value = [];
    this.markMembershipChanged();
  }

  getRetainedSegmentIds(): bigint[] {
    return [...this.retainedSegments];
  }

  /** Hides the browse copy without adding the skeleton to the pool. */
  beginTemporaryBrowseExclusion(segmentId: bigint): () => void {
    if (segmentId === 0n) return () => {};
    const exclusion = { segmentId };
    this.temporaryBrowseExclusions.add(exclusion);
    this.markMembershipChanged();
    return () => {
      if (this.temporaryBrowseExclusions.delete(exclusion)) {
        this.markMembershipChanged();
      }
    };
  }

  /**
   * Rebuilds at most once per frame, and loads missing nodes through `skeletonLayer`.
   * Each geometry keeps its identity until its segment's nodes change.
   */
  updateGeometries(
    skeletonLayer: SpatiallyIndexedSkeletonLayer,
    frameNumber: number,
  ): ReadonlyMap<bigint, SpatiallyIndexedSkeletonOverlayGeometry> {
    if (frameNumber === this.geometriesFrameNumber) return this.geometries;
    this.geometriesFrameNumber = frameNumber;
    const { skeletonStore } = this.options;
    const inspectedSegmentId = this.options.inspectedSegmentId.value;
    this.markRecentlyUsed(inspectedSegmentId);
    const segmentIds = this.applyNodeLimit(this.getRenderSegmentIds());
    skeletonStore.evictInactive(
      inspectedSegmentId === undefined
        ? segmentIds
        : [...segmentIds, inspectedSegmentId],
    );
    const desiredSegmentIds = new Set(segmentIds);
    for (const segmentId of this.entries.keys()) {
      if (desiredSegmentIds.has(segmentId)) continue;
      this.entries.delete(segmentId);
      this.geometries.delete(segmentId);
      ++this.membershipGeneration;
    }
    for (const segmentId of this.failedLoads.keys()) {
      if (!desiredSegmentIds.has(segmentId)) this.failedLoads.delete(segmentId);
    }
    for (const segmentId of desiredSegmentIds) {
      const nodes = skeletonStore.getSegmentNodes(segmentId);
      if (nodes === undefined) {
        // The last geometry stays drawn while refreshed nodes load.
        if (
          segmentId === inspectedSegmentId ||
          this.pendingLoads.size < MAX_CONCURRENT_FULL_SEGMENT_NODE_FETCHES
        ) {
          this.requestLoad(skeletonLayer, segmentId);
        }
        continue;
      }
      const entry = this.entries.get(segmentId);
      if (entry !== undefined && entry.nodes === nodes) {
        continue;
      }
      if (entry === undefined) ++this.membershipGeneration;
      this.entries.set(segmentId, { nodes });
      this.geometries.set(
        segmentId,
        buildSpatiallyIndexedSkeletonOverlayGeometry([nodes]),
      );
    }
    return this.geometries;
  }

  private markRecentlyUsed(segmentId: bigint | undefined) {
    if (segmentId === undefined) return;
    const entry = this.entries.get(segmentId);
    if (entry === undefined) return;
    this.entries.delete(segmentId);
    this.entries.set(segmentId, entry);
  }

  /** Returns the given skeletons that may stay loaded or start to load. */
  private applyNodeLimit(segmentIds: readonly bigint[]): readonly bigint[] {
    const { nodeLimit } = this.options;
    const inspectedSegmentId = this.options.inspectedSegmentId.value;
    const isExempt = (segmentId: bigint) =>
      segmentId === inspectedSegmentId || this.retainedSegments.has(segmentId);
    const loadedNodeCounts = this.getLoadedNodeCounts(segmentIds);
    let loadedNodeCount = 0;
    for (const nodeCount of loadedNodeCounts.values()) {
      loadedNodeCount += nodeCount;
    }
    for (const [segmentId, nodeCount] of loadedNodeCounts) {
      // The rest must still reach the limit, or the dropped skeleton would load again.
      if (isExempt(segmentId) || loadedNodeCount - nodeCount < nodeLimit) {
        continue;
      }
      loadedNodeCounts.delete(segmentId);
      loadedNodeCount -= nodeCount;
    }
    const limitReached = loadedNodeCount >= nodeLimit;
    const waitingSegmentIds = segmentIds.filter(
      (segmentId) =>
        !loadedNodeCounts.has(segmentId) && !this.hasFailedToLoad(segmentId),
    );
    // Below the limit, the list only shrinks, so it does not blink while a freed place fills.
    const previous = new Set(this.segmentsOverNodeLimitValue.value);
    const overLimit = waitingSegmentIds.filter(
      (segmentId) =>
        !isExempt(segmentId) && (limitReached || previous.has(segmentId)),
    );
    if (!arraysEqual(overLimit, this.segmentsOverNodeLimitValue.value)) {
      this.segmentsOverNodeLimitValue.value = overLimit;
    }
    if (!limitReached) return segmentIds;
    const overLimitSet = new Set(overLimit);
    return segmentIds.filter((segmentId) => !overLimitSet.has(segmentId));
  }

  /** In the order of `entries`, then the skeletons that are not built yet. */
  private getLoadedNodeCounts(segmentIds: readonly bigint[]) {
    const { skeletonStore } = this.options;
    const nodeCounts = new Map<bigint, number>();
    const candidates = new Set(segmentIds);
    for (const segmentId of [...this.entries.keys(), ...segmentIds]) {
      if (!candidates.has(segmentId) || nodeCounts.has(segmentId)) continue;
      const nodes =
        skeletonStore.getSegmentNodes(segmentId) ??
        this.entries.get(segmentId)?.nodes;
      if (nodes !== undefined) nodeCounts.set(segmentId, nodes.length);
    }
    return nodeCounts;
  }

  updateBrowseExcludedSegments(): void {
    const { skeletonStore, segmentationGroupState } = this.options;
    const visibleSegments = getVisibleSegments(segmentationGroupState.value);
    const key = {
      visibleSegments,
      generation: visibleSegments.hashTable.generation,
      membershipGeneration: this.membershipGeneration,
      storeGeneration: skeletonStore.changed.count,
    };
    const previous = this.browseExclusionKey;
    if (
      previous === undefined ||
      previous.visibleSegments !== key.visibleSegments ||
      previous.generation !== key.generation ||
      previous.membershipGeneration !== key.membershipGeneration ||
      previous.storeGeneration !== key.storeGeneration
    ) {
      this.browseExclusionKey = key;
      // Pooled skeletons own their full copy even off-screen.
      const segmentIds = new Set(this.retainedSegments);
      for (const exclusion of this.temporaryBrowseExclusions) {
        segmentIds.add(exclusion.segmentId);
      }
      // A visible skeleton keeps its browse copy until its full copy can be drawn.
      for (const segmentId of this.getVisibleSegmentIds()) {
        if (
          this.entries.has(segmentId) ||
          skeletonStore.getSegmentNodes(segmentId) !== undefined
        ) {
          segmentIds.add(segmentId);
        }
      }
      this.browseExcludedSegments.clear();
      if (segmentIds.size !== 0) {
        this.browseExcludedSegments.add([...segmentIds].sort(bigintCompare));
      }
    }
  }

  private markMembershipChanged() {
    ++this.membershipGeneration;
    this.changed.dispatch();
  }

  private getVisibleSegmentIds() {
    const segmentIds: bigint[] = [];
    for (const segmentId of getVisibleSegments(
      this.options.segmentationGroupState.value,
    ).keys()) {
      if (segmentId !== 0n) segmentIds.push(segmentId);
    }
    return segmentIds;
  }

  private getRenderSegmentIds() {
    const visibleSegments = getVisibleSegments(
      this.options.segmentationGroupState.value,
    );
    const previous = this.renderSegmentIdsKey;
    const generation = visibleSegments.hashTable.generation;
    if (
      previous === undefined ||
      previous.visibleSegments !== visibleSegments ||
      previous.generation !== generation ||
      previous.membershipGeneration !== this.membershipGeneration
    ) {
      this.renderSegmentIdsKey = {
        visibleSegments,
        generation,
        membershipGeneration: this.membershipGeneration,
      };
      this.renderSegmentIds = mergeSpatiallyIndexedSkeletonOverlaySegmentIds(
        this.getVisibleSegmentIds(),
        [...this.retainedSegments],
      );
    }
    return this.renderSegmentIds;
  }

  private hasFailedToLoad(segmentId: bigint) {
    return (
      this.failedLoads.get(segmentId) ===
      this.options.skeletonStore.getSegmentGeneration(segmentId)
    );
  }

  private requestLoad(
    skeletonLayer: SpatiallyIndexedSkeletonLayer,
    segmentId: bigint,
  ) {
    if (this.pendingLoads.has(segmentId)) return;
    const { skeletonStore } = this.options;
    const generation = skeletonStore.getSegmentGeneration(segmentId);
    if (this.hasFailedToLoad(segmentId)) return;
    this.pendingLoads.add(segmentId);
    void skeletonStore
      .fetchSegmentNodes(skeletonLayer, segmentId)
      .then(
        () => this.failedLoads.delete(segmentId),
        () => this.failedLoads.set(segmentId, generation),
      )
      .finally(() => {
        if (this.wasDisposed) return;
        this.pendingLoads.delete(segmentId);
        this.changed.dispatch();
      });
  }
}
