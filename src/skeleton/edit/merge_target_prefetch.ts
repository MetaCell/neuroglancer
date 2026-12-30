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
 * @file Prefetches the complete skeleton of a merge target.
 */

import type {
  CompleteSkeletonStore,
  SpatialSkeletonInputReference,
} from "#src/skeleton/spatial/complete_skeleton_store.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";

type MergeTargetLoad =
  | { readonly kind: "loading"; readonly owner: object }
  | {
      readonly kind: "loaded";
      readonly inputReference: SpatialSkeletonInputReference;
    }
  | { readonly kind: "failed" };

/**
 * Loads a merge target's complete skeleton before the pick that merges into it,
 * and keeps it from eviction while it is the target.
 *
 * A failed load is not retried until the target changes.
 */
export class SpatialSkeletonMergeTargetPrefetch {
  private target:
    | { readonly segmentId: bigint; readonly load: MergeTargetLoad }
    | undefined = undefined;

  constructor(private readonly store: CompleteSkeletonStore) {}

  setTarget(
    skeletonLayer: SpatiallyIndexedSkeletonLayer,
    segmentId: bigint,
  ): void {
    const { target } = this;
    if (
      target?.segmentId === segmentId &&
      !(
        target.load.kind === "loaded" && !target.load.inputReference.isCurrent()
      )
    ) {
      return;
    }
    this.clear();
    // Rendering may evict cached nodes right after a pick, before any promise callback.
    const inputReference = this.store.tryAcquireInputReference({ segmentId });
    if (inputReference !== undefined) {
      this.target = { segmentId, load: { kind: "loaded", inputReference } };
      return;
    }
    const owner = {};
    const load: MergeTargetLoad = { kind: "loading", owner };
    this.target = { segmentId, load };
    const finishLoad = (succeeded: boolean) => {
      if (this.target?.load !== load) return;
      this.store.releaseDownloadOwner(owner);
      const inputReference = succeeded
        ? this.store.tryAcquireInputReference({ segmentId })
        : undefined;
      this.target = {
        segmentId,
        load:
          inputReference === undefined
            ? { kind: "failed" }
            : { kind: "loaded", inputReference },
      };
    };
    void this.store.fetchSegmentNodes(skeletonLayer, segmentId, { owner }).then(
      () => finishLoad(true),
      () => finishLoad(false),
    );
  }

  clear(): void {
    const load = this.target?.load;
    this.target = undefined;
    if (load?.kind === "loading") {
      this.store.releaseDownloadOwner(load.owner);
    } else if (load?.kind === "loaded") {
      load.inputReference.release();
    }
  }
}
