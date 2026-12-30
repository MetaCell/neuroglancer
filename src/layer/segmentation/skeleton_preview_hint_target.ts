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
 * @file Applies the hints of a shown edit preview to the segments, the node
 * selection, the Find Path endpoints, the overlay skeletons and the dragged
 * node of a segmentation layer.
 */

import type { SkeletonNodeSelection } from "#src/layer/segmentation/skeleton_node_selection.js";
import type { SegmentationGroupState } from "#src/segmentation_display_state/frontend.js";
import type { SpatialSkeletonEditToolState } from "#src/skeleton/edit/edit_tool_state.js";
import type {
  SpatialSkeletonPreviewUiHintHook,
  SpatialSkeletonResolvedPreviewUiHints,
} from "#src/skeleton/edit_queue/preview_ui_hints.js";
import type { SpatialSkeletonFindPath } from "#src/skeleton/find_path/spatial_skeleton_find_path.js";
import type { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import type { WatchableValueInterface } from "#src/trackable_value.js";
import type { Uint64Set } from "#src/uint64_set.js";

function remapSegmentSet(
  set: Pick<Uint64Set, "add" | "delete" | "has">,
  remappings: ReadonlyMap<bigint, bigint>,
) {
  const presentTargets = new Set<bigint>();
  for (const [from, to] of remappings) {
    if (from !== to && to !== 0n && set.has(from)) presentTargets.add(to);
  }
  for (const [from, to] of remappings) {
    if (from !== to && to !== 0n) set.delete(from);
  }
  for (const target of presentTargets) set.add(target);
}

export interface SkeletonPreviewHintTargetOptions {
  readonly selection: SkeletonNodeSelection;
  readonly overlaySegments: SkeletonOverlaySegments;
  readonly editTool: SpatialSkeletonEditToolState;
  readonly segmentationGroupState: WatchableValueInterface<SegmentationGroupState>;
  readonly spatiallyIndexedSkeletonLayer: WatchableValueInterface<
    SpatiallyIndexedSkeletonLayer | undefined
  >;
  readonly getFindPath: () => SpatialSkeletonFindPath | undefined;
}

export class SkeletonPreviewHintTarget implements SpatialSkeletonPreviewUiHintHook {
  constructor(private readonly options: SkeletonPreviewHintTargetOptions) {}

  readSegmentVisibilityState(segmentId: bigint) {
    const group = this.options.segmentationGroupState.value;
    return {
      visible: group.visibleSegments.has(segmentId),
      temporaryVisible: group.temporaryVisibleSegments.has(segmentId),
      starred: group.selectedSegments.has(segmentId),
    };
  }

  apply(hints: SpatialSkeletonResolvedPreviewUiHints): void {
    this.options.editTool.remapDraggedNode(hints.nodeIdRemappings);
    const group = this.options.segmentationGroupState.value;
    for (const set of [
      group.visibleSegments,
      group.temporaryVisibleSegments,
      group.selectedSegments,
    ]) {
      remapSegmentSet(set, hints.segmentIdRemappings);
    }
    for (const visibility of hints.segmentVisibility) {
      if (visibility.unlessHiddenSegmentsDrawn && this.drawsHiddenSegments())
        continue;
      const { segmentId } = visibility;
      group.visibleSegments.set(segmentId, visibility.visible);
      group.temporaryVisibleSegments.set(
        segmentId,
        visibility.temporaryVisible ?? visibility.visible,
      );
      if (visibility.starred !== undefined) {
        group.selectedSegments.set(segmentId, visibility.starred);
      } else if (!visibility.visible && visibility.deselect) {
        group.selectedSegments.delete(segmentId);
      }
    }
    this.options.selection.applyPreviewUiHints(hints);
    this.options.getFindPath()?.applyPreviewUiHints(hints);
    const { overlaySegments } = this.options;
    overlaySegments.remap(hints.segmentIdRemappings);
    for (const segmentId of hints.retainSegmentIds) {
      overlaySegments.retain(segmentId);
    }
  }

  private drawsHiddenSegments() {
    const skeletonLayer = this.options.spatiallyIndexedSkeletonLayer.value;
    return (skeletonLayer?.displayState.hiddenObjectAlpha.value ?? 0) > 0;
  }
}
