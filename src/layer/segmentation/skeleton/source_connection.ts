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

import type { SpatialSkeletonEditSession } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type { SkeletonNodeAccess } from "#src/skeleton/navigation.js";
import type { MultiscaleSpatiallyIndexedSkeletonSource } from "#src/skeleton/spatial/frontend.js";
import type { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import type { WatchableValueInterface } from "#src/trackable_value.js";
import { RefCounted } from "#src/util/disposable.js";

export interface SkeletonSourceConnectionOptions {
  readonly spatialSkeletonEditSession: SpatialSkeletonEditSession;
  readonly overlaySegments: SkeletonOverlaySegments;
  readonly skeletonNodeAccess: WatchableValueInterface<
    SkeletonNodeAccess | undefined
  >;
  readonly getSkeletonSourceCount: () => number;
  readonly spatiallyIndexedSkeletonLayer: WatchableValueInterface<
    SpatiallyIndexedSkeletonLayer | undefined
  >;
}

export class SkeletonSourceConnection extends RefCounted {
  private activeSource: MultiscaleSpatiallyIndexedSkeletonSource | undefined;

  constructor(private readonly options: SkeletonSourceConnectionOptions) {
    super();
  }

  get spatialSkeletonEditSession() {
    return this.options.spatialSkeletonEditSession;
  }

  getSpatiallyIndexedSkeletonLayer() {
    return this.options.spatiallyIndexedSkeletonLayer.value;
  }

  getInspectionDisabledReason(): string | undefined {
    if (this.options.skeletonNodeAccess.value !== undefined) return undefined;
    const sourceCount = this.options.getSkeletonSourceCount();
    return sourceCount > 1
      ? `Skeleton nodes cannot be listed because this layer has ${sourceCount} skeleton sources. Keep only one enabled in the Source tab.`
      : "This layer has no loaded skeleton source.";
  }

  sourceChanged(
    source: MultiscaleSpatiallyIndexedSkeletonSource | undefined,
  ): void {
    const previousSource = this.activeSource;
    this.activeSource = source;
    if (previousSource !== undefined && previousSource !== source) {
      this.spatialSkeletonEditSession.clearRuntimeState();
      this.options.overlaySegments.clear();
    }
  }
}
