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
 * @file Implements the Skeleton edit tool, which turns clicks, drags and held
 * mode keys in a rendered panel into skeleton edits.
 */

import "#src/ui/skeleton_edit_tools.css";

import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { SKELETON_EDIT_TOOL_ID } from "#src/layer/segmentation/json_keys.js";
import { getNodeIdFromLayerSelectionState } from "#src/layer/segmentation/skeleton_node_selection.js";
import { getChunkPositionFromCombinedGlobalLocalPositions } from "#src/render_coordinate_transform.js";
import type { RenderedDataPanel } from "#src/rendered_data_panel.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import type { SpatialSkeletonEditToolMode } from "#src/skeleton/edit/edit_tool_state.js";
import { SpatialSkeletonMergeTargetPrefetch } from "#src/skeleton/edit/merge_target_prefetch.js";
import {
  executeSpatialSkeletonAddNode,
  executeSpatialSkeletonDeleteNode,
  executeSpatialSkeletonInsertNode,
  executeSpatialSkeletonMerge,
  executeSpatialSkeletonMoveNode,
  executeSpatialSkeletonSplit,
  ensureSpatialSkeletonEditIdentities,
  getInspectedSpatialSkeletonNode,
  requireInspectedSpatialSkeletonNode,
  showSpatialSkeletonActionError,
} from "#src/skeleton/edit/submit_edits.js";
import type { SpatialSkeletonAction } from "#src/skeleton/edit_queue/edit_commands.js";
import { SpatialSkeletonActions } from "#src/skeleton/edit_queue/edit_commands.js";
import type { SpatialSkeletonEditExecution } from "#src/skeleton/edit_queue/types.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { StatusMessage } from "#src/status.js";
import svg_addNodeCursor from "#src/ui/images/add_node_cursor.svg?raw";
import svg_deleteCursor from "#src/ui/images/delete_cursor.svg?raw";
import svg_dragCursor from "#src/ui/images/drag_cursor.svg?raw";
import svg_insertNodeCursor from "#src/ui/images/insert_node_cursor.svg?raw";
import svg_mergeCursor from "#src/ui/images/merge_cursor.svg?raw";
import svg_newSkeletonCursor from "#src/ui/images/new_skeleton_cursor.svg?raw";
import svg_splitCursor from "#src/ui/images/split_cursor.svg?raw";
import {
  getSpatialSkeletonModeKeyCode,
  renderSpatialSkeletonShortcut,
  SKELETON_ADD_NODE,
  SKELETON_CLEAR_SELECTION,
  SKELETON_EDIT_AT_MOUSE,
  SKELETON_EDIT_AUX_INPUT_EVENT_MAP,
  SKELETON_EDIT_TOOL_INPUT_EVENT_MAP,
  SKELETON_ENTER_DELETE_MODE,
  SKELETON_ENTER_INSERT_MODE,
  SKELETON_ENTER_MERGE_MODE,
  SKELETON_ENTER_NEW_SKELETON_MODE,
  SKELETON_ENTER_SPLIT_MODE,
  SPATIAL_SKELETON_EDIT_TOOL_NAME,
} from "#src/ui/skeleton_edit_tool_shortcuts.js";
import type { SpatialSkeletonToolStatusText } from "#src/ui/skeleton_edit_tool_status.js";
import {
  getSpatialSkeletonDefaultStatusText,
  getSpatialSkeletonDeleteStatusText,
  getSpatialSkeletonInsertStatusText,
  getSpatialSkeletonMergeStatusText,
  getSpatialSkeletonMovingStatusText,
  getSpatialSkeletonNewSkeletonStatusText,
  getSpatialSkeletonPendingStatusText,
  getSpatialSkeletonSplitStatusText,
} from "#src/ui/skeleton_edit_tool_status.js";
import {
  bindSpatialSkeletonViewDrag,
  getActionPanel,
  listSpatialSkeletonEditTool,
  SpatialSkeletonToolBase,
} from "#src/ui/skeleton_tool_base.js";
import type { ToolActivation } from "#src/ui/tool.js";
import {
  makeToolActivationStatusMessageWithHeader,
  registerTool,
} from "#src/ui/tool.js";
import { svgCursor } from "#src/ui/tool_cursor.js";
import type {
  ActionEvent,
  ActionIdentifier,
} from "#src/util/event_action_map.js";
import { vec3 } from "#src/util/geom.js";
import { startRelativeMouseDrag } from "#src/util/mouse_drag.js";

const DRAG_START_DISTANCE_PX = 2;

const NO_SKELETON_LAYER_MESSAGE =
  "No spatially indexed skeleton source is currently loaded.";

const ADD_NODE_CURSOR = svgCursor(svg_addNodeCursor, 20, "crosshair");
const MOVE_CURSOR = svgCursor(svg_dragCursor, 20, "grabbing");

type SustainedMode = Exclude<SpatialSkeletonEditToolMode, "inactive" | "edit">;

interface SustainedModeDefinition {
  readonly enterAction: ActionIdentifier;
  readonly keyCode: string;
  readonly requiredAction: SpatialSkeletonAction;
  readonly cursor: string;
}

function defineSustainedMode(
  enterAction: ActionIdentifier,
  requiredAction: SpatialSkeletonAction,
  cursorSvg: string,
): SustainedModeDefinition {
  return {
    enterAction,
    keyCode: getSpatialSkeletonModeKeyCode(enterAction),
    requiredAction,
    cursor: svgCursor(cursorSvg, 20, "crosshair"),
  };
}

const SUSTAINED_MODES: Readonly<
  Record<SustainedMode, SustainedModeDefinition>
> = {
  merge: defineSustainedMode(
    SKELETON_ENTER_MERGE_MODE,
    SpatialSkeletonActions.mergeSkeletons,
    svg_mergeCursor,
  ),
  split: defineSustainedMode(
    SKELETON_ENTER_SPLIT_MODE,
    SpatialSkeletonActions.splitSkeletons,
    svg_splitCursor,
  ),
  insert: defineSustainedMode(
    SKELETON_ENTER_INSERT_MODE,
    SpatialSkeletonActions.insertNodes,
    svg_insertNodeCursor,
  ),
  delete: defineSustainedMode(
    SKELETON_ENTER_DELETE_MODE,
    SpatialSkeletonActions.deleteNodes,
    svg_deleteCursor,
  ),
  "new-skeleton": defineSustainedMode(
    SKELETON_ENTER_NEW_SKELETON_MODE,
    SpatialSkeletonActions.addNodes,
    svg_newSkeletonCursor,
  ),
};

const SUSTAINED_MODE_ENTRIES = Object.entries(SUSTAINED_MODES) as [
  SustainedMode,
  SustainedModeDefinition,
][];

function isSustainedMode(
  mode: SpatialSkeletonEditToolMode,
): mode is SustainedMode {
  return mode !== "inactive" && mode !== "edit";
}

function makeSpatialSkeletonToolStatus(
  body: HTMLElement,
): (text: SpatialSkeletonToolStatusText) => void {
  body.classList.add("neuroglancer-skeleton-tool-status");
  const statusElement = document.createElement("span");
  statusElement.classList.add("neuroglancer-skeleton-tool-status-text");
  const actionsElement = document.createElement("span");
  actionsElement.classList.add("neuroglancer-skeleton-tool-status-actions");
  body.append(statusElement, actionsElement);
  return (text) => {
    statusElement.textContent = text.status;
    actionsElement.replaceChildren(
      ...text.actions.map(renderSpatialSkeletonShortcut),
    );
  };
}

class SpatialSkeletonEditTool extends SpatialSkeletonToolBase {
  toJSON() {
    return SKELETON_EDIT_TOOL_ID;
  }

  get description() {
    return SPATIAL_SKELETON_EDIT_TOOL_NAME;
  }

  private curChunkRank = -1;
  private tempChunkPosition = new Float32Array(0);
  private readonly dragModelSpacePosition = vec3.create();
  private readonly dragGlobalAnchorPosition = vec3.create();
  private readonly dragGlobalPosition = vec3.create();
  private readonly mergeTargetPrefetch = new SpatialSkeletonMergeTargetPrefetch(
    this.layer.spatialSkeletonEditSession.store,
  );
  private mergeTargetHoverRelease: (() => boolean) | undefined = undefined;
  private dragInProgress = false;
  private activeDragBrowseExclusionRelease: (() => void) | undefined;
  private pending = false;
  /** Advances so that callbacks of an earlier mode or activation do nothing. */
  private interactionGeneration = 0;
  private newSkeletonPlacedThisHold = false;
  // The next insert pick must be its parent or one of its children.
  private insertAnchorNodeId: bigint | undefined = undefined;
  private shiftHeld = false;
  // Control+shift pans, so it does not show the add-node cursor.
  private ctrlHeld = false;
  // A mode entered without a key press, such as by a dispatched action, shows no "release to exit" hint.
  private readonly heldPhysicalKeyCodes = new Set<string>();
  private statusOverride: SpatialSkeletonToolStatusText | undefined = undefined;
  private setStatusText:
    | ((text: SpatialSkeletonToolStatusText) => void)
    | undefined = undefined;

  private get editTool() {
    return this.layer.spatialSkeletonEditSession.editTool;
  }

  private get store() {
    return this.layer.spatialSkeletonEditSession.store;
  }

  private handleRankChanged(rank: number) {
    if (rank === this.curChunkRank) return;
    this.curChunkRank = rank;
    this.tempChunkPosition = new Float32Array(rank);
  }

  private globalToSkeletonCoordinates(
    globalPosition: Float32Array,
    skeletonLayer: SpatiallyIndexedSkeletonLayer,
  ): Float32Array | undefined {
    const chunkTransform = skeletonLayer.chunkTransform.value;
    if (chunkTransform.error !== undefined) return undefined;
    this.handleRankChanged(chunkTransform.modelTransform.unpaddedRank);
    if (
      !getChunkPositionFromCombinedGlobalLocalPositions(
        this.tempChunkPosition,
        globalPosition,
        skeletonLayer.localPosition.value,
        chunkTransform.layerRank,
        chunkTransform.combinedGlobalLocalToChunkTransform,
      )
    ) {
      return undefined;
    }
    return this.tempChunkPosition;
  }

  private getMousePositionInSkeletonCoordinates(
    skeletonLayer: SpatiallyIndexedSkeletonLayer,
  ): Float32Array | undefined {
    if (!this.mouseState.updateUnconditionally() || !this.mouseState.active) {
      return undefined;
    }
    return this.globalToSkeletonCoordinates(
      this.mouseState.unsnappedPosition,
      skeletonLayer,
    );
  }

  private requireEditableSkeletonLayer(
    action: SpatialSkeletonAction,
  ): SpatiallyIndexedSkeletonLayer | undefined {
    const disabledReason =
      this.layer.skeletonSourceConnection.getActionsDisabledReason([action]);
    if (disabledReason !== undefined) {
      StatusMessage.showTemporaryMessage(disabledReason);
      return undefined;
    }
    const skeletonLayer = this.getActiveSpatiallyIndexedSkeletonLayer();
    if (skeletonLayer === undefined) {
      StatusMessage.showTemporaryMessage(NO_SKELETON_LAYER_MESSAGE);
    }
    return skeletonLayer;
  }

  private bindClearSelectionAction(activation: ToolActivation<this>) {
    activation.bindAction(
      SKELETON_CLEAR_SELECTION,
      (event: ActionEvent<MouseEvent>) => {
        event.stopPropagation();
        event.detail.preventDefault();
        if (this.insertAnchorNodeId !== undefined) {
          this.resetInsertAnchor();
        }
        const pinnedSelection = this.layer.manager.root.selectionState.value;
        const hasSpatialSkeletonSelection =
          this.layer.skeletonNodeSelection.selected.value?.nodeId !==
            undefined ||
          (pinnedSelection?.layers.some(
            ({ layer, state }) =>
              layer === this.layer &&
              getNodeIdFromLayerSelectionState(state) !== undefined,
          ) ??
            false);
        const hasMergeAnchor =
          this.editTool.mergeAnchorNodeId.value !== undefined;
        if (hasSpatialSkeletonSelection || hasMergeAnchor) {
          this.layer.skeletonNodeSelection.clear("force-unpin");
          if (hasMergeAnchor) {
            this.editTool.setMergeAnchor(undefined);
          }
          return;
        }
        this.layer.manager.root.selectionState.unpin();
      },
    );
  }

  private advanceInteractionGeneration() {
    ++this.interactionGeneration;
  }

  /** Releases the mode when the edit's preview shows or the edit fails. */
  private async runPendingAction(
    action: SpatialSkeletonAction,
    execution: SpatialSkeletonEditExecution<void>,
    release?: () => void,
  ) {
    const generation = this.interactionGeneration;
    this.pending = true;
    this.showModeState();
    try {
      await execution;
    } catch (error) {
      showSpatialSkeletonActionError(action, error);
    }
    if (this.interactionGeneration !== generation) return;
    this.pending = false;
    release?.();
    this.statusOverride = undefined;
    this.showModeState();
  }

  private enterMode(mode: SustainedMode) {
    const { keyCode, requiredAction } = SUSTAINED_MODES[mode];
    if (
      this.heldPhysicalKeyCodes.has(keyCode) ||
      this.dragInProgress ||
      this.pending ||
      this.editTool.mode.value !== "edit"
    ) {
      return;
    }
    if (this.requireEditableSkeletonLayer(requiredAction) === undefined) return;
    // The panel consumes the mode key's keydown before the window listener sees it.
    this.heldPhysicalKeyCodes.add(keyCode);
    this.editTool.mode.value = mode;
  }

  private exitMode(mode: SustainedMode) {
    const { editTool } = this;
    if (editTool.mode.value === mode) editTool.mode.value = "edit";
  }

  private handleModeChanged() {
    this.advanceInteractionGeneration();
    this.pending = false;
    this.insertAnchorNodeId = undefined;
    this.newSkeletonPlacedThisHold = false;
    this.statusOverride = undefined;
    this.stopMergeTargetPrefetch();
    this.editTool.setMergeAnchor(undefined);
    this.showModeState();
  }

  private isSelectedNodeHighlightHidden() {
    const { editTool } = this;
    switch (editTool.mode.value) {
      case "merge":
        return editTool.mergeAnchorNodeId.value === undefined;
      case "split":
        return !this.pending;
      case "insert":
        return this.insertAnchorNodeId === undefined;
      default:
        return false;
    }
  }

  private showModeState() {
    this.updateModeCursor();
    this.editTool.selectedNodeHighlightHidden.value =
      this.isSelectedNodeHighlightHidden();
    this.renderStatus();
  }

  private endDrag() {
    if (!this.dragInProgress) return;
    this.dragInProgress = false;
    this.updateModeCursor();
  }

  private setPanelCursor(cursor: string | undefined) {
    for (const panel of this.layer.manager.root.display.panels) {
      const { style } = panel.element;
      if (cursor === undefined) {
        style.removeProperty("cursor");
      } else {
        style.setProperty("cursor", cursor, "important");
      }
    }
  }

  private updateModeCursor() {
    this.setPanelCursor(this.getModeCursor());
  }

  private getModeCursor(): string | undefined {
    if (this.dragInProgress) return MOVE_CURSOR;
    const mode = this.editTool.mode.value;
    if (isSustainedMode(mode)) return SUSTAINED_MODES[mode].cursor;
    return this.shiftHeld && !this.ctrlHeld ? ADD_NODE_CURSOR : undefined;
  }

  private canExitWithKey(mode: SustainedMode) {
    return this.heldPhysicalKeyCodes.has(SUSTAINED_MODES[mode].keyCode);
  }

  private getModeStatusText(): SpatialSkeletonToolStatusText {
    const mode = this.editTool.mode.value;
    switch (mode) {
      case "merge": {
        const anchorNodeId = this.editTool.mergeAnchorNodeId.value;
        const anchorNode =
          anchorNodeId === undefined
            ? undefined
            : (this.getActiveSpatiallyIndexedSkeletonLayer()?.getNode(
                anchorNodeId,
              ) ?? this.store.getNode(anchorNodeId));
        const anchorHidden =
          anchorNode !== undefined &&
          !this.isSpatialSkeletonSegmentVisible(anchorNode.segmentId);
        return getSpatialSkeletonMergeStatusText(
          anchorNodeId === undefined
            ? "no-anchor"
            : anchorHidden
              ? "anchor-hidden"
              : "anchor-visible",
          this.canExitWithKey(mode),
        );
      }
      case "split":
        return getSpatialSkeletonSplitStatusText(this.canExitWithKey(mode));
      case "insert":
        return getSpatialSkeletonInsertStatusText(
          this.insertAnchorNodeId === undefined
            ? "no-first-node"
            : "first-node-picked",
          this.canExitWithKey(mode),
        );
      case "delete":
        return getSpatialSkeletonDeleteStatusText(this.canExitWithKey(mode));
      case "new-skeleton":
        return getSpatialSkeletonNewSkeletonStatusText(
          this.canExitWithKey(mode),
        );
      case "edit":
      case "inactive": {
        const selectedNode = this.getSelectedSkeletonNodeSummary();
        const selectedHidden =
          selectedNode?.segmentId !== undefined &&
          !this.isSpatialSkeletonSegmentVisible(selectedNode.segmentId);
        return getSpatialSkeletonDefaultStatusText(
          selectedNode === undefined
            ? "none"
            : selectedHidden
              ? "selected-hidden"
              : "selected-visible",
          this.shiftHeld && !this.ctrlHeld,
        );
      }
    }
  }

  private renderStatus() {
    this.setStatusText?.(this.statusOverride ?? this.getModeStatusText());
  }

  private setStatus(text: SpatialSkeletonToolStatusText | undefined) {
    this.statusOverride = text;
    this.renderStatus();
  }

  // Reads the modifier flags, as `EventActionMap` does, so remapped modifier keys work.
  private syncModifiers(event: { shiftKey: boolean; ctrlKey: boolean }) {
    const isShift = event.shiftKey;
    const isCtrl = event.ctrlKey;
    if (this.shiftHeld === isShift && this.ctrlHeld === isCtrl) return;
    this.shiftHeld = isShift;
    this.ctrlHeld = isCtrl;
    this.updateModeCursor();
    this.renderStatus();
  }

  private resetInsertAnchor() {
    this.insertAnchorNodeId = undefined;
    this.statusOverride = undefined;
    this.showModeState();
  }

  private handleMergeAnchorChanged() {
    if (
      this.editTool.mode.value !== "merge" ||
      this.editTool.mergeAnchorNodeId.value === undefined
    ) {
      this.stopMergeTargetPrefetch();
      return;
    }
    this.mergeTargetHoverRelease ??= this.mouseState.changed.add(() =>
      this.prefetchHoveredMergeTarget(),
    );
    this.prefetchHoveredMergeTarget();
  }

  private stopMergeTargetPrefetch() {
    this.mergeTargetHoverRelease?.();
    this.mergeTargetHoverRelease = undefined;
    this.mergeTargetPrefetch.clear();
  }

  /** Hovering empty space or the anchor's own skeleton keeps the last target. */
  private prefetchHoveredMergeTarget() {
    if (this.pending) return;
    // A forced pick update here would dispatch the mouse-state signal again.
    const { mouseState } = this;
    if (!mouseState.active) return;
    const anchorNodeId = this.editTool.mergeAnchorNodeId.value;
    const hoveredSegmentId = mouseState.pickedSpatialSkeleton?.segmentId;
    if (
      anchorNodeId === undefined ||
      hoveredSegmentId === undefined ||
      hoveredSegmentId === 0n ||
      hoveredSegmentId === this.store.getNode(anchorNodeId)?.segmentId
    ) {
      return;
    }
    const skeletonLayer = this.layer.spatiallyIndexedSkeletonLayer.value;
    if (skeletonLayer === undefined) return;
    this.mergeTargetPrefetch.setTarget(skeletonLayer, hoveredSegmentId);
  }

  private handleDefaultMousedown(event: MouseEvent, panel: RenderedDataPanel) {
    const skeletonLayer = this.getActiveSpatiallyIndexedSkeletonLayer();
    const pickedNode = skeletonLayer
      ? this.getPickedSpatialSkeletonNode()
      : undefined;

    if (pickedNode === undefined || skeletonLayer === undefined) return;

    const canMove =
      this.layer.skeletonSourceConnection.getActionsDisabledReason([
        SpatialSkeletonActions.moveNodes,
      ]) === undefined;
    const nodeInfo = canMove
      ? getInspectedSpatialSkeletonNode(
          this.store,
          pickedNode.nodeId,
          pickedNode.segmentId,
        )
      : undefined;

    const pickedPosition = this.mouseState.position;
    const hasPickedPosition =
      pickedPosition.length >= 3 &&
      Number.isFinite(pickedPosition[0]) &&
      Number.isFinite(pickedPosition[1]) &&
      Number.isFinite(pickedPosition[2]);

    // Selects on mousedown, in case the drag never finishes (for example, pointer capture is lost).
    if (pickedNode.segmentId !== undefined) {
      this.layer.selectSegment(pickedNode.segmentId, true);
    }
    this.layer.skeletonNodeSelection.select(
      pickedNode.nodeId,
      true,
      pickedNode,
    );

    if (!canMove || !hasPickedPosition) {
      return;
    }
    if (nodeInfo === undefined) {
      this.reportUninspectedNodeOnDrag(
        event,
        pickedNode.nodeId,
        pickedNode.segmentId,
      );
      return;
    }

    const generation = this.interactionGeneration;
    let totalDeltaX = 0;
    let totalDeltaY = 0;
    let dragStarted = false;
    let finished = false;
    let moved = false;
    // A saved earlier edit can replace the node or its skeleton id before mouseup.
    const editSession = this.layer.spatialSkeletonEditSession;
    const identities = ensureSpatialSkeletonEditIdentities(
      this.layer.skeletonSourceConnection,
    );
    const nodeHandle = identities.getOrCreateNodeHandle(nodeInfo.nodeId);
    const resolveDragNode = () => {
      const nodeId = identities.resolveNode(nodeHandle);
      return nodeId === undefined
        ? undefined
        : editSession.store.getNode(nodeId);
    };

    this.dragModelSpacePosition.set(nodeInfo.position);
    vec3.set(
      this.dragGlobalAnchorPosition,
      Number(pickedPosition[0]),
      Number(pickedPosition[1]),
      Number(pickedPosition[2]),
    );

    startRelativeMouseDrag(
      event,
      (_dragEvent, deltaX, deltaY) => {
        if (finished || this.interactionGeneration !== generation) return;
        totalDeltaX += deltaX;
        totalDeltaY += deltaY;
        const currentNode = resolveDragNode();
        if (currentNode === undefined) return;
        if (!dragStarted) {
          const thresholdSq = DRAG_START_DISTANCE_PX * DRAG_START_DISTANCE_PX;
          if (
            totalDeltaX * totalDeltaX + totalDeltaY * totalDeltaY <
            thresholdSq
          ) {
            return;
          }
          dragStarted = true;
          this.dragInProgress = true;
          this.updateModeCursor();
          this.editTool.clearDraggedNode();
          this.activeDragBrowseExclusionRelease?.();
          this.activeDragBrowseExclusionRelease =
            this.layer.skeletonOverlaySegments.beginTemporaryBrowseExclusion(
              currentNode.segmentId,
            );
          this.setStatus(getSpatialSkeletonMovingStatusText());
        }
        panel.translateDataPointByViewportPixels(
          this.dragGlobalPosition,
          this.dragGlobalAnchorPosition,
          totalDeltaX,
          totalDeltaY,
        );
        if (
          !Number.isFinite(this.dragGlobalPosition[0]) ||
          !Number.isFinite(this.dragGlobalPosition[1]) ||
          !Number.isFinite(this.dragGlobalPosition[2])
        ) {
          return;
        }
        const modelPosition = this.globalToSkeletonCoordinates(
          this.dragGlobalPosition,
          skeletonLayer,
        );
        if (modelPosition === undefined) return;
        const previewChanged = this.editTool.setDraggedPosition(
          currentNode.nodeId,
          modelPosition,
        );
        if (!previewChanged) return;
        moved = true;
        this.dragModelSpacePosition.set(modelPosition);
      },
      (_finishEvent) => {
        if (finished || this.interactionGeneration !== generation) return;
        finished = true;
        if (this.dragInProgress) {
          this.endDrag();
          this.setStatus(undefined);
        }
        if (!dragStarted) return;
        const releaseBrowseExclusion = this.activeDragBrowseExclusionRelease;
        this.activeDragBrowseExclusionRelease = undefined;
        this.editTool.clearDraggedNode();
        if (moved) {
          void this.submitMove(resolveDragNode, releaseBrowseExclusion);
          return;
        }
        releaseBrowseExclusion?.();
      },
    );
  }

  private async submitMove(
    resolveDragNode: () => SkeletonNode | undefined,
    releaseBrowseExclusion: (() => void) | undefined,
  ) {
    try {
      const currentNode = resolveDragNode();
      if (currentNode === undefined) {
        throw new Error("The dragged node is no longer available.");
      }
      // Fulfills once the preview shows the move and keeps the skeleton.
      await executeSpatialSkeletonMoveNode(
        this.layer.skeletonSourceConnection,
        {
          node: currentNode,
          nextPositionInModelSpace: new Float32Array(
            this.dragModelSpacePosition,
          ),
        },
      );
    } catch (error) {
      this.editTool.clearDraggedNode();
      showSpatialSkeletonActionError(SpatialSkeletonActions.moveNodes, error);
    } finally {
      releaseBrowseExclusion?.();
    }
  }

  private reportUninspectedNodeOnDrag(
    event: MouseEvent,
    nodeId: bigint,
    segmentId: bigint | undefined,
  ) {
    const generation = this.interactionGeneration;
    let dragDistanceSquared = 0;
    let reported = false;
    startRelativeMouseDrag(event, (_dragEvent, deltaX, deltaY) => {
      if (reported || this.interactionGeneration !== generation) return;
      dragDistanceSquared += deltaX * deltaX + deltaY * deltaY;
      if (
        dragDistanceSquared <
        DRAG_START_DISTANCE_PX * DRAG_START_DISTANCE_PX
      ) {
        return;
      }
      reported = true;
      requireInspectedSpatialSkeletonNode(this.store, nodeId, segmentId);
    });
  }

  private handleSplitPick() {
    if (this.pending) return;
    if (
      this.requireEditableSkeletonLayer(
        SpatialSkeletonActions.splitSkeletons,
      ) === undefined
    ) {
      return;
    }
    const pickedNode = this.getPickedSpatialSkeletonNode();
    if (pickedNode === undefined) {
      StatusMessage.showTemporaryMessage("Click a skeleton node to split.");
      return;
    }
    const node = requireInspectedSpatialSkeletonNode(
      this.store,
      pickedNode.nodeId,
      pickedNode.segmentId,
    );
    if (node === undefined) return;
    this.layer.selectSegment(node.segmentId, true);
    this.layer.skeletonNodeSelection.select(node.nodeId, true, node);
    void this.runPendingAction(
      SpatialSkeletonActions.splitSkeletons,
      executeSpatialSkeletonSplit(this.layer.skeletonSourceConnection, {
        nodeId: node.nodeId,
        segmentId: node.segmentId,
        position: node.position,
        parentNodeId: node.parentNodeId,
      }),
    );
  }

  private pickMergeAnchor() {
    const pickedNode = this.getPickedSpatialSkeletonNode();
    if (pickedNode === undefined) {
      StatusMessage.showTemporaryMessage(
        "Click a skeleton node to set as merge anchor.",
      );
      return;
    }
    const anchorNode = requireInspectedSpatialSkeletonNode(
      this.store,
      pickedNode.nodeId,
      pickedNode.segmentId,
    );
    if (anchorNode === undefined) return;
    if (!this.isSpatialSkeletonSegmentVisible(anchorNode.segmentId)) {
      StatusMessage.showTemporaryMessage(
        `Make skeleton ${anchorNode.segmentId} visible before merging.`,
      );
      return;
    }
    this.layer.selectSegment(anchorNode.segmentId, true);
    this.layer.skeletonNodeSelection.select(
      anchorNode.nodeId,
      true,
      anchorNode,
    );
    this.editTool.setMergeAnchor(anchorNode.nodeId);
  }

  private handleMergePick() {
    if (this.pending) return;
    const skeletonLayer = this.requireEditableSkeletonLayer(
      SpatialSkeletonActions.mergeSkeletons,
    );
    if (skeletonLayer === undefined) return;

    const mergeAnchorNodeId = this.editTool.mergeAnchorNodeId.value;
    if (mergeAnchorNodeId === undefined) {
      this.pickMergeAnchor();
      return;
    }
    const selectedNode = this.layer.skeletonNodeSelection.selected.value;
    const anchorNode = requireInspectedSpatialSkeletonNode(
      this.store,
      mergeAnchorNodeId,
      selectedNode?.nodeId === mergeAnchorNodeId
        ? selectedNode.segmentId
        : undefined,
    );
    if (anchorNode === undefined) return;

    const pickedNode = this.resolvePickedNodeSelectionForMerge(skeletonLayer);
    if (pickedNode === undefined || pickedNode.segmentId === undefined) return;

    if (pickedNode.nodeId === mergeAnchorNodeId) {
      return;
    }
    if (pickedNode.segmentId === anchorNode.segmentId) {
      // A second pick on the anchor's skeleton moves the anchor there.
      if (!this.isSpatialSkeletonSegmentVisible(pickedNode.segmentId)) {
        StatusMessage.showTemporaryMessage(
          `Make skeleton ${pickedNode.segmentId} visible before merging.`,
        );
        return;
      }
      const reanchoredNode = requireInspectedSpatialSkeletonNode(
        this.store,
        pickedNode.nodeId,
        pickedNode.segmentId,
      );
      if (reanchoredNode === undefined) return;
      this.layer.selectSegment(reanchoredNode.segmentId, true);
      this.layer.skeletonNodeSelection.select(
        reanchoredNode.nodeId,
        true,
        reanchoredNode,
      );
      this.editTool.setMergeAnchor(reanchoredNode.nodeId);
      StatusMessage.showTemporaryMessage(
        "Moved the merge anchor here — now select a node on a different skeleton.",
      );
      return;
    }

    if (!this.isSpatialSkeletonSegmentVisible(anchorNode.segmentId)) {
      StatusMessage.showTemporaryMessage(
        `The merge anchor must be from a visible skeleton. Make skeleton ${anchorNode.segmentId} visible in the Seg tab or by double-clicking it in the viewer.`,
        3000,
      );
      return;
    }

    this.layer.selectSegment(pickedNode.segmentId, true);
    this.layer.skeletonNodeSelection.select(
      pickedNode.nodeId,
      true,
      pickedNode,
    );
    void this.runPendingAction(
      SpatialSkeletonActions.mergeSkeletons,
      executeSpatialSkeletonMerge(
        this.layer.skeletonSourceConnection,
        {
          nodeId: mergeAnchorNodeId,
          segmentId: anchorNode.segmentId,
          position: anchorNode.position,
        },
        {
          nodeId: pickedNode.nodeId,
          segmentId: pickedNode.segmentId,
          position: pickedNode.position,
        },
      ),
      () => this.editTool.setMergeAnchor(undefined),
    );
  }

  private handleInsertPick() {
    if (this.pending) return;
    const skeletonLayer = this.requireEditableSkeletonLayer(
      SpatialSkeletonActions.insertNodes,
    );
    if (skeletonLayer === undefined) return;
    const nodeHit = this.getPickedSpatialSkeletonNode();
    if (nodeHit === undefined) {
      StatusMessage.showTemporaryMessage(
        "Click a skeleton node to insert between.",
      );
      return;
    }
    // Only the pick knows a node of a hidden skeleton, so check visibility first.
    if (
      nodeHit.segmentId !== undefined &&
      !this.isSpatialSkeletonSegmentVisible(nodeHit.segmentId)
    ) {
      StatusMessage.showTemporaryMessage(
        `Nodes selected for an insert operation must be from a visible skeleton. Make skeleton ${nodeHit.segmentId} visible in the Seg tab or by double-clicking it in the viewer.`,
        3000,
      );
      return;
    }
    const pickedNode = skeletonLayer.getNode(nodeHit.nodeId);
    if (pickedNode === undefined) {
      StatusMessage.showTemporaryMessage(
        `Node ${nodeHit.nodeId} is not available in the skeleton cache.`,
      );
      return;
    }

    const firstNodeId = this.insertAnchorNodeId;
    if (firstNodeId === undefined) {
      this.insertAnchorNodeId = pickedNode.nodeId;
      this.layer.skeletonNodeSelection.select(
        pickedNode.nodeId,
        true,
        pickedNode,
      );
      this.showModeState();
      return;
    }
    if (pickedNode.nodeId === firstNodeId) return;
    const firstNode =
      skeletonLayer.getNode(firstNodeId) ?? this.store.getNode(firstNodeId);
    if (firstNode === undefined) {
      StatusMessage.showTemporaryMessage(
        `Node ${firstNodeId} is no longer available. Pick the first node again.`,
      );
      this.resetInsertAnchor();
      return;
    }

    // One pick must be the parent of the other: a node has one parent.
    const parentNode =
      pickedNode.parentNodeId === firstNode.nodeId
        ? firstNode
        : firstNode.parentNodeId === pickedNode.nodeId
          ? pickedNode
          : undefined;
    if (parentNode === undefined) {
      StatusMessage.showTemporaryMessage(
        `Node ${pickedNode.nodeId} is not connected to node ${firstNode.nodeId}. Click the parent or a child of node ${firstNode.nodeId}.`,
      );
      return;
    }
    const childNode = parentNode === firstNode ? pickedNode : firstNode;
    const midpoint = new Float32Array(3);
    for (let axis = 0; axis < 3; ++axis) {
      midpoint[axis] =
        (Number(parentNode.position[axis]) + Number(childNode.position[axis])) /
        2;
    }

    this.statusOverride = getSpatialSkeletonPendingStatusText("insert");
    void this.runPendingAction(
      SpatialSkeletonActions.insertNodes,
      executeSpatialSkeletonInsertNode(this.layer.skeletonSourceConnection, {
        skeletonId: parentNode.segmentId,
        parentNodeId: parentNode.nodeId,
        childNodeIds: [childNode.nodeId],
        positionInModelSpace: midpoint,
      }),
      () => {
        this.insertAnchorNodeId = undefined;
      },
    );
  }

  private handleNewSkeletonPlace() {
    if (this.pending || this.newSkeletonPlacedThisHold) return;
    const skeletonLayer = this.requireEditableSkeletonLayer(
      SpatialSkeletonActions.addNodes,
    );
    if (skeletonLayer === undefined) return;

    const clickPosition =
      this.getMousePositionInSkeletonCoordinates(skeletonLayer);
    if (clickPosition === undefined) {
      StatusMessage.showTemporaryMessage(
        "Unable to resolve click position for new skeleton.",
      );
      return;
    }

    this.newSkeletonPlacedThisHold = true;
    this.statusOverride = getSpatialSkeletonPendingStatusText("new-skeleton");
    void this.runPendingAction(
      SpatialSkeletonActions.addNodes,
      executeSpatialSkeletonAddNode(this.layer.skeletonSourceConnection, {
        skeletonId: 0n,
        parentNodeId: undefined,
        positionInModelSpace: new Float32Array(clickPosition),
      }),
    );
  }

  private handleDeletePick() {
    if (this.pending) return;
    if (
      this.requireEditableSkeletonLayer(SpatialSkeletonActions.deleteNodes) ===
      undefined
    ) {
      return;
    }
    const pickedNode = this.getPickedSpatialSkeletonNode();
    if (pickedNode === undefined) {
      StatusMessage.showTemporaryMessage("Click a skeleton node to delete.");
      return;
    }
    const node = requireInspectedSpatialSkeletonNode(
      this.store,
      pickedNode.nodeId,
      pickedNode.segmentId,
    );
    if (node === undefined) return;
    this.statusOverride = getSpatialSkeletonPendingStatusText("delete");
    void this.runPendingAction(
      SpatialSkeletonActions.deleteNodes,
      executeSpatialSkeletonDeleteNode(
        this.layer.skeletonSourceConnection,
        node,
      ),
    );
  }

  private onAddNodeAction(event: ActionEvent<MouseEvent>) {
    event.stopPropagation();
    event.detail.preventDefault();

    if (this.editTool.mode.value !== "edit") return;
    const skeletonLayer = this.requireEditableSkeletonLayer(
      SpatialSkeletonActions.addNodes,
    );
    if (skeletonLayer === undefined) return;

    if (this.layer.skeletonNodeSelection.selected.value === undefined) {
      StatusMessage.showTemporaryMessage(
        "Select a node first, then shift+click to append a child.",
      );
      return;
    }
    if (
      this.getMousePositionInSkeletonCoordinates(skeletonLayer) === undefined
    ) {
      StatusMessage.showTemporaryMessage(
        "Unable to resolve add-node position for this click.",
      );
      return;
    }

    const generation = this.interactionGeneration;
    let dragDistanceSquared = 0;
    startRelativeMouseDrag(
      event.detail,
      (_dragEvent, deltaX, deltaY) => {
        dragDistanceSquared += deltaX * deltaX + deltaY * deltaY;
      },
      (_finishEvent) => {
        if (this.interactionGeneration !== generation) return;
        if (
          dragDistanceSquared >
          DRAG_START_DISTANCE_PX * DRAG_START_DISTANCE_PX
        ) {
          return;
        }
        void this.submitAddNode(skeletonLayer);
      },
    );
  }

  private async submitAddNode(skeletonLayer: SpatiallyIndexedSkeletonLayer) {
    const selectedNode = this.layer.skeletonNodeSelection.selected.value;
    if (selectedNode === undefined) {
      StatusMessage.showTemporaryMessage(
        "Select a node first, then shift+click to append a child.",
      );
      return;
    }
    const parentNode = requireInspectedSpatialSkeletonNode(
      this.store,
      selectedNode.nodeId,
      selectedNode.segmentId,
    );
    if (parentNode === undefined) return;
    const clickPositionInModelSpace =
      this.getMousePositionInSkeletonCoordinates(skeletonLayer);
    if (clickPositionInModelSpace === undefined) return;
    try {
      await executeSpatialSkeletonAddNode(this.layer.skeletonSourceConnection, {
        skeletonId: parentNode.segmentId,
        parentNodeId: selectedNode.nodeId,
        positionInModelSpace: new Float32Array(clickPositionInModelSpace),
      });
    } catch (error) {
      showSpatialSkeletonActionError(SpatialSkeletonActions.addNodes, error);
    }
  }

  private onEditAtMouseAction(event: ActionEvent<MouseEvent>) {
    const panel = getActionPanel(this.layer.manager.root.display, event);
    if (panel === undefined) return;
    switch (this.editTool.mode.value) {
      case "merge":
        this.handleMergePick();
        return;
      case "split":
        this.handleSplitPick();
        return;
      case "new-skeleton":
        this.handleNewSkeletonPlace();
        return;
      case "delete":
        this.handleDeletePick();
        return;
      case "insert":
        this.handleInsertPick();
        return;
      case "edit":
        this.handleDefaultMousedown(event.detail, panel);
        return;
      case "inactive":
        return;
    }
  }

  private resetInteractionState() {
    this.advanceInteractionGeneration();
    this.pending = false;
    this.insertAnchorNodeId = undefined;
    this.newSkeletonPlacedThisHold = false;
    this.statusOverride = undefined;
    this.stopMergeTargetPrefetch();
    this.endDrag();
    this.activeDragBrowseExclusionRelease?.();
    this.activeDragBrowseExclusionRelease = undefined;
    this.editTool.setMergeAnchor(undefined);
    this.editTool.selectedNodeHighlightHidden.value = false;
  }

  activate(activation: ToolActivation<this>) {
    const { layer, editTool } = this;
    this.resetInteractionState();
    this.shiftHeld = false;
    this.ctrlHeld = false;
    this.heldPhysicalKeyCodes.clear();

    const getDisabledReason = () =>
      layer.skeletonSourceConnection.getActionsDisabledReason([
        SpatialSkeletonActions.addNodes,
        SpatialSkeletonActions.moveNodes,
      ]);
    const disabledReason =
      getDisabledReason() ??
      (this.getActiveSpatiallyIndexedSkeletonLayer() === undefined
        ? NO_SKELETON_LAYER_MESSAGE
        : undefined);
    if (disabledReason !== undefined) {
      StatusMessage.showTemporaryMessage(disabledReason);
      activation.cancel();
      return;
    }

    const { body, header } = makeToolActivationStatusMessageWithHeader(
      activation,
      { showBindings: false },
    );
    header.textContent = SPATIAL_SKELETON_EDIT_TOOL_NAME;
    this.setStatusText = makeSpatialSkeletonToolStatus(body);

    activation.registerDisposer(() => {
      this.resetInteractionState();
      this.setStatusText = undefined;
      this.setPanelCursor(undefined);
      editTool.clearDraggedNode();
    });

    this.activateEditToolMode(activation);

    activation.bindInputEventMap(SKELETON_EDIT_TOOL_INPUT_EVENT_MAP);
    activation.bindInputEventMap(SKELETON_EDIT_AUX_INPUT_EVENT_MAP);
    this.bindPinnedSelectionAction(activation);
    this.bindClearSelectionAction(activation);

    activation.registerDisposer(
      editTool.mode.changed.add(() => this.handleModeChanged()),
    );
    activation.registerDisposer(
      editTool.mergeAnchorNodeId.changed.add(() => {
        this.handleMergeAnchorChanged();
        this.showModeState();
      }),
    );
    for (const changed of [
      layer.skeletonNodeSelection.selected.changed,
      layer.manager.root.selectionState.changed,
      layer.displayState.segmentationGroupState.value.visibleSegments.changed,
    ]) {
      activation.registerDisposer(changed.add(() => this.renderStatus()));
    }
    activation.registerDisposer(
      layer.skeletonSourceConnection.actionsDisabledReasonChanged.add(() => {
        const reason = getDisabledReason();
        if (reason === undefined) return;
        StatusMessage.showTemporaryMessage(reason);
        activation.cancel();
      }),
    );

    const keyUpHandlers: Partial<
      Record<string, (event: KeyboardEvent) => void>
    > = Object.fromEntries(
      SUSTAINED_MODE_ENTRIES.map(([mode, { keyCode }]) => [
        keyCode,
        () => this.exitMode(mode),
      ]),
    );
    activation.registerEventListener(
      window,
      "keydown",
      (event: KeyboardEvent) => {
        this.syncModifiers(event);
        const keyCode = event.code.toLowerCase();
        if (!this.heldPhysicalKeyCodes.has(keyCode)) {
          this.heldPhysicalKeyCodes.add(keyCode);
          this.renderStatus();
        }
      },
    );
    activation.registerEventListener(
      window,
      "keyup",
      (event: KeyboardEvent) => {
        const keyCode = event.code.toLowerCase();
        this.heldPhysicalKeyCodes.delete(keyCode);
        keyUpHandlers[keyCode]?.(event);
        this.syncModifiers(event);
      },
    );
    // Catches modifier changes while a text input elsewhere has focus.
    activation.registerEventListener(window, "mousemove", (event: MouseEvent) =>
      this.syncModifiers(event),
    );
    activation.registerEventListener(window, "blur", () => {
      this.shiftHeld = false;
      this.ctrlHeld = false;
      this.heldPhysicalKeyCodes.clear();
      const mode = editTool.mode.value;
      if (isSustainedMode(mode)) this.exitMode(mode);
      this.updateModeCursor();
    });

    bindSpatialSkeletonViewDrag(activation);
    activation.bindAction(
      SKELETON_EDIT_AT_MOUSE,
      (event: ActionEvent<MouseEvent>) => this.onEditAtMouseAction(event),
    );
    for (const [mode, { enterAction }] of SUSTAINED_MODE_ENTRIES) {
      activation.bindAction(enterAction, () => this.enterMode(mode));
    }
    activation.bindAction(SKELETON_ADD_NODE, (event) =>
      this.onAddNodeAction(event as ActionEvent<MouseEvent>),
    );
    this.showModeState();
  }
}

export function registerSpatialSkeletonEditTool(
  contextType: typeof SegmentationUserLayer,
) {
  registerTool(
    contextType,
    SKELETON_EDIT_TOOL_ID,
    (layer) => new SpatialSkeletonEditTool(layer),
    listSpatialSkeletonEditTool,
  );
}
