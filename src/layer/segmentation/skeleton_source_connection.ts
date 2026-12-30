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
 * be inspected and which edit actions it allows, and forgets the edit
 * session's state when the source changes.
 */

import type { SkeletonNodeSelection } from "#src/layer/segmentation/skeleton_node_selection.js";
import { SkeletonPreviewHintTarget } from "#src/layer/segmentation/skeleton_preview_hint_target.js";
import type { SegmentationGroupState } from "#src/segmentation_display_state/frontend.js";
import type {
  SpatialSkeletonEditSession,
  SpatialSkeletonLayerContext,
} from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import {
  getSpatialSkeletonEditCommandFactory,
  getSpatialSkeletonEditPlannerProvider,
} from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type { SpatialSkeletonAction } from "#src/skeleton/edit_queue/edit_commands.js";
import { describeUnsupportedSpatialSkeletonActions } from "#src/skeleton/edit_queue/edit_commands.js";
import { SPATIAL_SKELETON_RELOAD_REQUIRED_EDIT_REASON } from "#src/skeleton/edit_queue/types.js";
import type { SpatialSkeletonFindPath } from "#src/skeleton/find_path/spatial_skeleton_find_path.js";
import type { SkeletonNodeAccess } from "#src/skeleton/navigation.js";
import type { MultiscaleSpatiallyIndexedSkeletonSource } from "#src/skeleton/spatial/frontend.js";
import type { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import type { WatchableValueInterface } from "#src/trackable_value.js";
import { registerNested } from "#src/trackable_value.js";
import { RefCounted } from "#src/util/disposable.js";
import { NullarySignal } from "#src/util/signal.js";

const SPATIAL_SKELETON_EQUIVALENCES_EDIT_REASON =
  "Remove the equivalences of this layer to edit skeletons.";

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
  readonly actionsDisabledReasonChanged = new NullarySignal();
  private activeSource: MultiscaleSpatiallyIndexedSkeletonSource | undefined;
  private findPath: SpatialSkeletonFindPath | undefined;

  constructor(private readonly options: SkeletonSourceConnectionOptions) {
    super();
    this.previewHintTarget = new SkeletonPreviewHintTarget({
      ...options,
      editTool: options.spatialSkeletonEditSession.editTool,
      getFindPath: () => this.findPath,
    });
    const { dispatch } = this.actionsDisabledReasonChanged;
    for (const watchable of [
      options.segmentationGroupState,
      options.skeletonNodeAccess,
      options.spatiallyIndexedSkeletonLayer,
    ]) {
      this.registerDisposer(watchable.changed.add(dispatch));
    }
    this.registerDisposer(
      registerNested((context, groupState) => {
        context.registerDisposer(
          groupState.segmentEquivalences.changed.add(dispatch),
        );
      }, options.segmentationGroupState),
    );
    const session = options.spatialSkeletonEditSession;
    let reloadRequired = session.getReloadRequired();
    this.registerDisposer(
      session.editQueueVersion.changed.add(() => {
        const current = session.getReloadRequired();
        if (current === reloadRequired) return;
        reloadRequired = current;
        dispatch();
      }),
    );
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

  // Every action needs inspection, so an empty list asks for inspection alone.
  getActionsDisabledReason(
    requiredActions: readonly SpatialSkeletonAction[],
  ): string | undefined {
    const inspectionDisabledReason = this.getInspectionDisabledReason();
    if (inspectionDisabledReason !== undefined) return inspectionDisabledReason;
    if (requiredActions.length === 0) return undefined;
    if (this.spatialSkeletonEditSession.getReloadRequired() !== undefined) {
      return SPATIAL_SKELETON_RELOAD_REQUIRED_EDIT_REASON;
    }
    const skeletonLayer = this.getSpatiallyIndexedSkeletonLayer();
    if (
      skeletonLayer !== undefined &&
      skeletonLayer.editableSource === undefined
    ) {
      return "The active spatial skeleton source is read-only.";
    }
    const missingActions = requiredActions.filter(
      (action) => !this.supportsAction(action),
    );
    if (missingActions.length !== 0) {
      return describeUnsupportedSpatialSkeletonActions(missingActions);
    }
    if (
      this.options.segmentationGroupState.value.segmentEquivalences.size > 0
    ) {
      return SPATIAL_SKELETON_EQUIVALENCES_EDIT_REASON;
    }
    return undefined;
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

  attachFindPath(findPath: SpatialSkeletonFindPath, lifetime: RefCounted) {
    this.findPath = findPath;
    lifetime.registerDisposer(() => {
      if (this.findPath === findPath) {
        this.findPath = undefined;
      }
    });
  }

  getFindPath() {
    return this.findPath;
  }

  private supportsAction(action: SpatialSkeletonAction) {
    const source = this.getSpatiallyIndexedSkeletonLayer()?.editableSource;
    return (
      source !== undefined &&
      getSpatialSkeletonEditPlannerProvider(source) !== undefined &&
      getSpatialSkeletonEditCommandFactory(source, action) !== undefined
    );
  }
}
