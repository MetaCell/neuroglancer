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
 * @file Computes the overlay primitives drawn over skeleton nodes: rings on the
 * selected and hovered nodes, markers on queued edits, and the edge that a
 * split at the hovered node cuts.
 */

import type { VisibleSegmentsState } from "#src/segmentation_display_state/base.js";
import { getVisibleSegments } from "#src/segmentation_display_state/base.js";
import type { SpatialSkeletonEditToolState } from "#src/skeleton/edit/edit_tool_state.js";
import type { PendingEditGlyph } from "#src/skeleton/edit/pending_edit_markers.js";
import {
  buildPendingEditGlyphs,
  getPendingEditGlyphPrimitives,
} from "#src/skeleton/edit/pending_edit_markers.js";
import type {
  SpatialSkeletonDisplaySnapshot,
  SpatialSkeletonEditDisplay,
} from "#src/skeleton/edit/spatial_skeleton_edit_display.js";
import { PROVISIONAL_SEGMENT_COLOR } from "#src/skeleton/provisional_segment_color.js";
import type { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import type {
  SkeletonCutEdge,
  SkeletonNodeRing,
  SkeletonPanelOverlayPrimitive,
} from "#src/skeleton/spatial/skeleton_panel_overlay.js";
import type { WatchableValueInterface } from "#src/trackable_value.js";
import {
  getSaturation,
  pickHighestContrastColor,
  saturateColor,
  serializeColor,
  useWhiteBackground,
} from "#src/util/color.js";
import { RefCounted } from "#src/util/disposable.js";
import { vec3 } from "#src/util/geom.js";
import { NullarySignal } from "#src/util/signal.js";

const OUTLINE_FALLBACK_COLOR = vec3.fromValues(1.0, 0.95, 0.35);

// Muted colours, so a selected node reads as calmer than a hovered one.
const SELECTED_NODE_PALETTE: readonly vec3[] = [
  vec3.fromValues(0.1, 0.1, 0.1),
  vec3.fromValues(0.7, 0.67, 0.6),
  vec3.fromValues(0.5, 0.45, 0.15),
];

// A colour that is already saturated is desaturated instead.
const HOVERED_SATURATION_CHANGE = 0.5;
const HOVERED_SATURATION_THRESHOLD = 0.5;

export interface HighlightedSkeletonNode {
  readonly nodeId: bigint;
  readonly segmentId?: bigint;
  readonly position?: Float32Array;
}

export interface SkeletonNodeHighlightSelection {
  readonly selected: WatchableValueInterface<
    HighlightedSkeletonNode | undefined
  >;
  readonly hovered: WatchableValueInterface<
    HighlightedSkeletonNode | undefined
  >;
  toGlobalPosition(
    modelPosition: ArrayLike<number> | undefined,
  ): Float32Array | undefined;
}

export interface SkeletonOverlayPrimitivesDisplayState {
  readonly objectAlpha: WatchableValueInterface<number>;
  readonly hiddenObjectAlpha: WatchableValueInterface<number>;
  readonly segmentationGroupState: WatchableValueInterface<VisibleSegmentsState>;
  readonly segmentSelectionState: { readonly baseValue: bigint | undefined };
}

export type SkeletonOverlayNodeLookup = Pick<
  CompleteSkeletonStore,
  "getNode" | "generationClock"
>;

export type SkeletonOverlayEditDisplay = Pick<
  SpatialSkeletonEditDisplay,
  "snapshot" | "provisionalSegmentIds"
>;

export type SkeletonOverlayEditTool = Pick<
  SpatialSkeletonEditToolState,
  | "mode"
  | "selectedNodeHighlightHidden"
  | "draggedNode"
  | "getDraggedPosition"
  | "getDisplayedNode"
>;

export interface SkeletonOverlayPrimitivesOptions {
  readonly displayState: SkeletonOverlayPrimitivesDisplayState;
  readonly nodeSelection: SkeletonNodeHighlightSelection;
  readonly skeletonStore: SkeletonOverlayNodeLookup;
  readonly editDisplay: SkeletonOverlayEditDisplay;
  readonly editTool: SkeletonOverlayEditTool;
  readonly getBaseSegmentColor: (segmentId: bigint) => vec3;
}

export class SkeletonOverlayPrimitives extends RefCounted {
  readonly changed = new NullarySignal();
  private pendingEditGlyphs:
    | {
        readonly displaySnapshot: SpatialSkeletonDisplaySnapshot;
        readonly storeGenerationClock: number;
        readonly glyphs: readonly PendingEditGlyph[];
      }
    | undefined;

  constructor(private readonly options: SkeletonOverlayPrimitivesOptions) {
    super();
    const { nodeSelection, editDisplay, editTool } = options;
    for (const signal of [
      nodeSelection.selected.changed,
      nodeSelection.hovered.changed,
      editDisplay.snapshot.changed,
      editTool.mode.changed,
      editTool.selectedNodeHighlightHidden.changed,
      editTool.draggedNode.changed,
    ]) {
      this.registerDisposer(signal.add(this.changed.dispatch));
    }
  }

  /** Omits a node whose position is unavailable or whose skeleton is not drawn. */
  computePrimitives(ring: SkeletonNodeRing): SkeletonPanelOverlayPrimitive[] {
    const { displayState, nodeSelection, editDisplay, editTool } = this.options;
    const objectAlpha = displayState.objectAlpha.value;
    const hiddenObjectAlpha = displayState.hiddenObjectAlpha.value;
    if (objectAlpha <= 0 && hiddenObjectAlpha <= 0) return [];
    const primitives: SkeletonPanelOverlayPrimitive[] = [];
    const selected = editTool.selectedNodeHighlightHidden.value
      ? undefined
      : nodeSelection.selected.value;
    const hovered = nodeSelection.hovered.value;
    // Hovered wins over selected, so one node never shows two rings.
    if (selected !== undefined && selected.nodeId !== hovered?.nodeId) {
      this.addMarker(primitives, selected, ring, (segmentColor) =>
        pickHighestContrastColor(SELECTED_NODE_PALETTE, segmentColor),
      );
    }
    if (hovered !== undefined) {
      const hoveredPosition = this.addMarker(
        primitives,
        hovered,
        ring,
        (segmentColor) =>
          saturateColor(
            segmentColor,
            getSaturation(segmentColor) > HOVERED_SATURATION_THRESHOLD
              ? 1 - HOVERED_SATURATION_CHANGE
              : 1 + HOVERED_SATURATION_CHANGE,
          ),
      );
      const cutEdge =
        hoveredPosition !== undefined && editTool.mode.value === "split"
          ? this.getCutEdge(hovered.nodeId, hoveredPosition, ring)
          : undefined;
      // Under the hovered ring.
      if (cutEdge !== undefined) {
        primitives.splice(primitives.length - 1, 0, cutEdge);
      }
    }
    if (editDisplay.snapshot.value.pendingEdits.length !== 0) {
      primitives.push(
        ...getPendingEditGlyphPrimitives(
          this.getPendingEditGlyphs(),
          ring,
          (modelPosition, nodeId) =>
            nodeSelection.toGlobalPosition(
              editTool.getDraggedPosition(nodeId) ?? modelPosition,
            ),
        ),
      );
    }
    return primitives;
  }

  private getPendingEditGlyphs() {
    const { skeletonStore, editDisplay } = this.options;
    const displaySnapshot = editDisplay.snapshot.value;
    const storeGenerationClock = skeletonStore.generationClock;
    let cached = this.pendingEditGlyphs;
    if (
      cached === undefined ||
      cached.displaySnapshot !== displaySnapshot ||
      cached.storeGenerationClock !== storeGenerationClock
    ) {
      cached = {
        displaySnapshot,
        storeGenerationClock,
        glyphs: buildPendingEditGlyphs(
          displaySnapshot.pendingEdits,
          (nodeId) => skeletonStore.getNode(nodeId)?.position,
        ),
      };
      this.pendingEditGlyphs = cached;
    }
    return cached.glyphs;
  }

  private getDisplayedPosition(nodeId: bigint) {
    const { editTool, skeletonStore } = this.options;
    return editTool.getDisplayedNode(skeletonStore.getNode(nodeId))?.position;
  }

  private getCutEdge(
    nodeId: bigint,
    position: Float32Array,
    ring: SkeletonNodeRing,
  ): SkeletonCutEdge | undefined {
    const { nodeSelection, skeletonStore } = this.options;
    const parentNodeId = skeletonStore.getNode(nodeId)?.parentNodeId;
    if (parentNodeId === undefined) return undefined;
    const parentPosition = nodeSelection.toGlobalPosition(
      this.getDisplayedPosition(parentNodeId),
    );
    if (parentPosition === undefined) return undefined;
    return { kind: "cutEdge", from: parentPosition, to: position, ring };
  }

  /** Returns the position of the drawn ring, in global spatial coordinates. */
  private addMarker(
    primitives: SkeletonPanelOverlayPrimitive[],
    node: HighlightedSkeletonNode,
    ring: SkeletonNodeRing,
    getRingColor: (segmentColor: vec3) => vec3,
  ): Float32Array | undefined {
    const { displayState, nodeSelection } = this.options;
    const { segmentId } = node;
    if (segmentId !== undefined) {
      // Matches the alpha the shader draws the skeleton with.
      const alpha = getVisibleSegments(
        displayState.segmentationGroupState.value,
      ).has(segmentId)
        ? displayState.objectAlpha.value
        : displayState.hiddenObjectAlpha.value;
      if (alpha <= 0) return;
    }
    const position = nodeSelection.toGlobalPosition(
      this.getDisplayedPosition(node.nodeId) ?? node.position,
    );
    if (position === undefined) return;
    const segmentColor = this.getSegmentColor(
      segmentId ?? displayState.segmentSelectionState.baseValue,
    );
    const color =
      segmentColor === undefined
        ? OUTLINE_FALLBACK_COLOR
        : getRingColor(segmentColor);
    primitives.push({
      kind: "marker",
      position,
      color: serializeColor(color),
      outlineColor: useWhiteBackground(color)
        ? "rgba(255, 255, 255, 0.85)"
        : "rgba(0, 0, 0, 0.75)",
      ring,
    });
    return position;
  }

  private getSegmentColor(segmentId: bigint | undefined) {
    if (segmentId === undefined) return undefined;
    if (this.options.editDisplay.provisionalSegmentIds.has(segmentId)) {
      return PROVISIONAL_SEGMENT_COLOR;
    }
    return vec3.clone(this.options.getBaseSegmentColor(segmentId));
  }
}
