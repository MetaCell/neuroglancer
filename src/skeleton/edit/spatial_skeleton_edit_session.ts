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
 * @file Holds one layer's spatial skeleton state: its complete skeleton cache
 * and the display of confirmed skeletons.
 */

import type { SkeletonNode } from "#src/skeleton/api.js";
import type {
  CompleteSkeletonDownloadTarget,
  SpatialSkeletonCachedSegmentSnapshot,
} from "#src/skeleton/edit/complete_skeleton_cache.js";
import { CompleteSkeletonCache } from "#src/skeleton/edit/complete_skeleton_cache.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { WatchableValue } from "#src/trackable_value.js";
import { bigintCompare } from "#src/util/bigint.js";
import { RefCounted } from "#src/util/disposable.js";

/**
 * The complete presentation observed by rendering and Skeleton Details.
 */
export interface SpatialSkeletonDisplaySnapshot {
  readonly revision: number;
  /** Explicit preview removals, including pending deletions and retired IDs. */
  readonly removedSegmentIds: readonly bigint[];
}

export class SpatialSkeletonEditSession
  extends RefCounted
  implements CompleteSkeletonDownloadTarget
{
  readonly nodeDataVersion = new WatchableValue(0);
  /**
   * Shared exact topology and structural-preparation presentation.  Rendering
   * and details should subscribe here so they cannot observe cache adoption
   * and preparation removal as two different presentation revisions.
   */
  readonly spatialSkeletonDisplay =
    new WatchableValue<SpatialSkeletonDisplaySnapshot>(
      Object.freeze({
        revision: 0,
        removedSegmentIds: Object.freeze([]),
      }),
    );
  private displayRemovedSegmentIds = new Set<bigint>();
  private readonly completeSkeletons = new CompleteSkeletonCache(this);

  private prepareSpatialSkeletonDisplayPublication(): SpatialSkeletonDisplaySnapshot {
    return Object.freeze({
      revision: this.spatialSkeletonDisplay.value.revision + 1,
      removedSegmentIds: Object.freeze(
        [...this.displayRemovedSegmentIds].sort(bigintCompare),
      ),
    });
  }

  private publishSpatialSkeletonDisplay() {
    this.spatialSkeletonDisplay.value =
      this.prepareSpatialSkeletonDisplayPublication();
  }

  clearRuntimeState() {
    const cacheChanged = !this.completeSkeletons.isEmpty;
    const displayIdentitiesChanged = this.displayRemovedSegmentIds.size !== 0;
    if (displayIdentitiesChanged) {
      this.displayRemovedSegmentIds.clear();
      this.publishSpatialSkeletonDisplay();
    }
    if (cacheChanged) {
      this.completeSkeletons.clear();
      this.markNodeDataChanged();
    }
    return cacheChanged || displayIdentitiesChanged;
  }

  markNodeDataChanged() {
    this.nodeDataVersion.value = this.nodeDataVersion.value + 1;
    this.publishSpatialSkeletonDisplay();
  }

  getCachedSegmentNodes(segmentId: bigint) {
    return this.completeSkeletons.getSegmentNodes(segmentId);
  }

  getCachedSegmentRevision(segmentId: bigint) {
    return this.completeSkeletons.getSegmentRevision(segmentId);
  }

  getCachedNode(nodeId: bigint) {
    return this.completeSkeletons.getNode(nodeId);
  }

  /**
   * Atomically replaces complete cached segments.
   *
   * Each input node and its position are cloned, and its segment id is set to
   * the entry key.  `undefined` deletes a cache entry; `[]` records a known
   * empty segment.  All input is validated before any cache or pending fetch
   * is changed.  Node-data listeners are notified once after the whole
   * replacement unless `notify` is false.
   */
  replaceCachedSegmentSnapshots(
    snapshots: Iterable<
      readonly [bigint, SpatialSkeletonCachedSegmentSnapshot]
    >,
    options: {
      notify?: boolean;
      /**
       * When supplied, no replacement is published unless every affected
       * segment still has the captured revision.  The check and the complete
       * cache replacement occur synchronously as one atomic operation.
       */
      expectedRevisions?: ReadonlyMap<bigint, number>;
    } = {},
  ) {
    const changedSegmentIds = this.completeSkeletons.replaceSnapshots(
      snapshots,
      { expectedRevisions: options.expectedRevisions },
    );
    if (changedSegmentIds.length === 0) return false;
    for (const segmentId of changedSegmentIds) {
      if (this.completeSkeletons.getSegmentNodes(segmentId) !== undefined) {
        this.displayRemovedSegmentIds.delete(segmentId);
      }
    }
    if (options.notify ?? true) {
      this.markNodeDataChanged();
    }
    return true;
  }

  publishAuthoritativeReadSnapshots(
    snapshots: ReadonlyMap<bigint, readonly SkeletonNode[] | undefined>,
    options: {
      readonly notify?: boolean;
      readonly expectedRevisions: ReadonlyMap<bigint, number>;
    },
  ) {
    return this.replaceCachedSegmentSnapshots(snapshots, {
      notify: options.notify,
      expectedRevisions: options.expectedRevisions,
    });
  }

  evictInactiveSegmentNodes(activeSegmentIds: Iterable<bigint>) {
    return this.completeSkeletons.evictInactive(new Set(activeSegmentIds));
  }

  getFullSegmentNodes(
    skeletonLayer: SpatiallyIndexedSkeletonLayer,
    segmentId: bigint,
  ): Promise<SkeletonNode[]> {
    return this.completeSkeletons.fetchSegmentNodes(skeletonLayer, segmentId);
  }
}
