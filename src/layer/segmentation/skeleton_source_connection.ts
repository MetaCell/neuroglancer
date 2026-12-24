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
 * @file Reports whether the active skeleton source of a segmentation layer can
 * be inspected, and forgets the edit session's state when the source changes.
 */

import type { SkeletonNodeSelection } from "#src/layer/segmentation/skeleton_node_selection.js";
import { SkeletonPreviewHintTarget } from "#src/layer/segmentation/skeleton_preview_hint_target.js";
import type { SegmentationGroupState } from "#src/segmentation_display_state/frontend.js";
import type {
  SpatialSkeletonEditSession,
  SpatialSkeletonLayerContext,
} from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type { SkeletonNodeAccess } from "#src/skeleton/navigation.js";
import type { MultiscaleSpatiallyIndexedSkeletonSource } from "#src/skeleton/spatial/frontend.js";
import type { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import type { WatchableValueInterface } from "#src/trackable_value.js";
import { RefCounted } from "#src/util/disposable.js";

export interface SkeletonSourceConnectionOptions {
  readonly spatialSkeletonEditSession: SpatialSkeletonEditSession;
  readonly selection: SkeletonNodeSelection;
  readonly overlaySegments: SkeletonOverlaySegments;
  readonly segmentationGroupState: WatchableValueInterface<SegmentationGroupState>;
  readonly skeletonNodeAccess: WatchableValueInterface<
    SkeletonNodeAccess | undefined
  >;
  readonly spatiallyIndexedSkeletonLayer: WatchableValueInterface<
    SpatiallyIndexedSkeletonLayer | undefined
  >;
}

export class SkeletonSourceConnection
  extends RefCounted
  implements SpatialSkeletonLayerContext
{
  readonly previewHintTarget: SkeletonPreviewHintTarget;
  private activeSource: MultiscaleSpatiallyIndexedSkeletonSource | undefined;

  constructor(private readonly options: SkeletonSourceConnectionOptions) {
    super();
    this.previewHintTarget = new SkeletonPreviewHintTarget(options);
  }

  get spatialSkeletonEditSession() {
    return this.options.spatialSkeletonEditSession;
  }

  getSpatiallyIndexedSkeletonLayer() {
    return this.options.spatiallyIndexedSkeletonLayer.value;
  }

  getInspectionDisabledReason(): string | undefined {
    if (this.options.skeletonNodeAccess.value !== undefined) return undefined;
    return "The active skeleton source does not support full skeleton inspection.";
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
