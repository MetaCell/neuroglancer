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
 * @file Submits each spatial skeleton edit action, and Undo and Redo, to the
 * layer's edit queue, and reports their progress and failures to the user.
 */

import type { SkeletonNode } from "#src/skeleton/api.js";
import type { SpatialSkeletonQueueInputContext } from "#src/skeleton/edit/queue_input_preparation.js";
import { createSpatialSkeletonQueueInputPreparation } from "#src/skeleton/edit/queue_input_preparation.js";
import type { SpatialSkeletonLayerContext } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import {
  createRejectedSpatialSkeletonEditExecution,
  ensureSpatialSkeletonEditQueue,
  getSpatialSkeletonEditCommandFactory,
} from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type { SpatialSkeletonAction } from "#src/skeleton/edit_queue/edit_commands.js";
import {
  describeUnsupportedSpatialSkeletonActions,
  SPATIAL_SKELETON_ACTION_DESCRIPTIONS,
  SpatialSkeletonActions,
} from "#src/skeleton/edit_queue/edit_commands.js";
import {
  SpatialSkeletonEditConflictError,
  SpatialSkeletonEditQueueCapacityError,
  SpatialSkeletonInspectionRequiredError,
} from "#src/skeleton/edit_queue/edit_errors.js";
import type { SpatialSkeletonEditExecution } from "#src/skeleton/edit_queue/types.js";
import type { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import { StatusMessage } from "#src/status.js";
import { formatErrorMessage } from "#src/util/error.js";

type SpatialSkeletonEditLayer = SpatialSkeletonLayerContext &
  SpatialSkeletonQueueInputContext;

type SpatialSkeletonErrorAction = SpatialSkeletonAction | "undo" | "redo";

function getSpatialSkeletonActionErrorMessage(
  action: SpatialSkeletonErrorAction,
  error: unknown,
) {
  if (error instanceof SpatialSkeletonEditConflictError) {
    return {
      message: `Failed to ${getFailureLabel(action)} due to outdated state. Reload the page to sync.`,
      requiresDismissal: true,
    };
  }
  if (
    error instanceof SpatialSkeletonEditQueueCapacityError ||
    error instanceof SpatialSkeletonInspectionRequiredError
  ) {
    return { message: error.message, requiresDismissal: false };
  }
  return {
    message: `Failed to ${getFailureLabel(action)}: ${formatErrorMessage(error)}`,
    requiresDismissal: false,
  };
}

function getFailureLabel(action: SpatialSkeletonErrorAction) {
  return action === "undo" || action === "redo"
    ? action
    : SPATIAL_SKELETON_ACTION_DESCRIPTIONS[action].failureLabel;
}

export function showSpatialSkeletonActionError(
  action: SpatialSkeletonErrorAction,
  error: unknown,
) {
  const { message, requiresDismissal } = getSpatialSkeletonActionErrorMessage(
    action,
    error,
  );
  return requiresDismissal
    ? StatusMessage.showErrorMessage(message)
    : StatusMessage.showTemporaryMessage(message);
}

type SpatialSkeletonInspectedNodeStore = Pick<
  CompleteSkeletonStore,
  "getNode" | "getSnapshot"
>;

function resolveInspectedNode(
  store: SpatialSkeletonInspectedNodeStore,
  nodeId: bigint,
  segmentId: bigint | undefined,
) {
  // A spatial index chunk may still give a node's skeleton from before an edit.
  const resolvedSegmentId = store.getNode(nodeId)?.segmentId ?? segmentId;
  const snapshot =
    resolvedSegmentId === undefined
      ? undefined
      : store.getSnapshot(resolvedSegmentId);
  return {
    segmentId: resolvedSegmentId,
    snapshot,
    node: snapshot?.getNode(nodeId),
  };
}

export function getInspectedSpatialSkeletonNode(
  store: SpatialSkeletonInspectedNodeStore,
  nodeId: bigint,
  segmentId: bigint | undefined,
): SkeletonNode | undefined {
  return resolveInspectedNode(store, nodeId, segmentId).node;
}

/** Reports why an edit cannot use the node. */
export function requireInspectedSpatialSkeletonNode(
  store: SpatialSkeletonInspectedNodeStore,
  nodeId: bigint,
  segmentId: bigint | undefined,
): SkeletonNode | undefined {
  const resolved = resolveInspectedNode(store, nodeId, segmentId);
  if (resolved.segmentId === undefined) {
    StatusMessage.showTemporaryMessage(
      `Unable to resolve the skeleton for node ${nodeId}.`,
    );
  } else if (resolved.snapshot === undefined) {
    StatusMessage.showTemporaryMessage(
      `Inspect skeleton ${resolved.segmentId} before editing it.`,
    );
  } else if (resolved.node === undefined) {
    StatusMessage.showTemporaryMessage(
      `Node ${nodeId} is not available in inspected skeleton ${resolved.segmentId}.`,
    );
  }
  return resolved.node;
}

function withPendingMessage<T>(
  execution: SpatialSkeletonEditExecution<T>,
  message: string,
): SpatialSkeletonEditExecution<T> {
  const status = StatusMessage.showMessage(message);
  // `finally` returns a new promise without the execution's `outcome`.
  return Object.assign(
    execution.finally(() => status.dispose()),
    { outcome: execution.outcome },
  );
}

/** Logical ids exist only while the edit queue does, so this builds the queue. */
export function ensureSpatialSkeletonEditIdentities(
  layer: SpatialSkeletonEditLayer,
) {
  const source = layer.getSpatiallyIndexedSkeletonLayer()?.editableSource;
  if (source === undefined) {
    throw new Error("The active spatial skeleton source is read-only.");
  }
  ensureSpatialSkeletonEditQueue(layer, source);
  return layer.spatialSkeletonEditSession.getEditingIdentityService();
}

function executeSpatialSkeletonAction(
  layer: SpatialSkeletonEditLayer,
  action: SpatialSkeletonAction,
  payload: object,
): SpatialSkeletonEditExecution<void> {
  const source = layer.getSpatiallyIndexedSkeletonLayer()?.editableSource;
  const commandFactory =
    source === undefined
      ? undefined
      : getSpatialSkeletonEditCommandFactory(source, action);
  if (source === undefined || commandFactory === undefined) {
    return createRejectedSpatialSkeletonEditExecution(
      new Error(describeUnsupportedSpatialSkeletonActions([action])),
    );
  }
  let execution: SpatialSkeletonEditExecution<void>;
  try {
    // The command factory resolves ids through the queue's identity service.
    ensureSpatialSkeletonEditQueue(layer, source);
    const command = commandFactory.createCommand(payload);
    execution = layer.spatialSkeletonEditSession.executeEdit(
      command,
      createSpatialSkeletonQueueInputPreparation(layer, command),
    );
  } catch (error) {
    execution = createRejectedSpatialSkeletonEditExecution<void>(error);
  }
  const { pendingText } = SPATIAL_SKELETON_ACTION_DESCRIPTIONS[action];
  return pendingText === undefined
    ? execution
    : withPendingMessage(execution, pendingText);
}

export function executeSpatialSkeletonAddNode(
  layer: SpatialSkeletonEditLayer,
  options: object,
) {
  return executeSpatialSkeletonAction(
    layer,
    SpatialSkeletonActions.addNodes,
    options,
  );
}

export function executeSpatialSkeletonInsertNode(
  layer: SpatialSkeletonEditLayer,
  options: object,
) {
  return executeSpatialSkeletonAction(
    layer,
    SpatialSkeletonActions.insertNodes,
    options,
  );
}

export function executeSpatialSkeletonMoveNode(
  layer: SpatialSkeletonEditLayer,
  options: object,
) {
  return executeSpatialSkeletonAction(
    layer,
    SpatialSkeletonActions.moveNodes,
    options,
  );
}

export function executeSpatialSkeletonDeleteNode(
  layer: SpatialSkeletonEditLayer,
  node: SkeletonNode,
) {
  return executeSpatialSkeletonAction(
    layer,
    SpatialSkeletonActions.deleteNodes,
    node,
  );
}

export function executeSpatialSkeletonNodeDescriptionUpdate(
  layer: SpatialSkeletonEditLayer,
  options: object,
) {
  return executeSpatialSkeletonAction(
    layer,
    SpatialSkeletonActions.editNodeDescription,
    options,
  );
}

export function executeSpatialSkeletonNodeTrueEndUpdate(
  layer: SpatialSkeletonEditLayer,
  options: object,
) {
  return executeSpatialSkeletonAction(
    layer,
    SpatialSkeletonActions.editNodeTrueEnd,
    options,
  );
}

export function executeSpatialSkeletonNodeRadiusUpdate(
  layer: SpatialSkeletonEditLayer,
  options: object,
) {
  return executeSpatialSkeletonAction(
    layer,
    SpatialSkeletonActions.editNodeRadius,
    options,
  );
}

export function executeSpatialSkeletonNodeConfidenceUpdate(
  layer: SpatialSkeletonEditLayer,
  options: object,
) {
  return executeSpatialSkeletonAction(
    layer,
    SpatialSkeletonActions.editNodeConfidence,
    options,
  );
}

export function executeSpatialSkeletonReroot(
  layer: SpatialSkeletonEditLayer,
  node: Pick<
    SkeletonNode,
    "nodeId" | "segmentId" | "parentNodeId" | "position"
  >,
) {
  if (node.parentNodeId === undefined) {
    return createRejectedSpatialSkeletonEditExecution<void>(
      new Error(`Node ${node.nodeId} is already root.`),
    );
  }
  return executeSpatialSkeletonAction(
    layer,
    SpatialSkeletonActions.rerootSkeletons,
    node,
  );
}

export function executeSpatialSkeletonSplit(
  layer: SpatialSkeletonEditLayer,
  node: object,
) {
  return executeSpatialSkeletonAction(
    layer,
    SpatialSkeletonActions.splitSkeletons,
    node,
  );
}

export function executeSpatialSkeletonMerge(
  layer: SpatialSkeletonEditLayer,
  anchorNode: object,
  targetNode: object,
) {
  return executeSpatialSkeletonAction(
    layer,
    SpatialSkeletonActions.mergeSkeletons,
    { firstNode: anchorNode, secondNode: targetNode },
  );
}

export const SPATIAL_SKELETON_UNDO_HISTORY_FULL_MESSAGE =
  "Older edits cannot be undone: the Undo history is full.";

export async function runSpatialSkeletonHistoryCommand(
  layer: SpatialSkeletonLayerContext,
  kind: "undo" | "redo",
) {
  const session = layer.spatialSkeletonEditSession;
  const available =
    kind === "undo" ? session.canUndoEdit() : session.canRedoEdit();
  if (!available) {
    const { commandHistory } = session;
    StatusMessage.showTemporaryMessage(
      kind === "undo" &&
        !commandHistory.canUndo.value &&
        commandHistory.olderEditsDropped.value
        ? SPATIAL_SKELETON_UNDO_HISTORY_FULL_MESSAGE
        : `Nothing to ${kind}.`,
    );
    return;
  }
  try {
    await (kind === "undo"
      ? session.undoLatestEdit()
      : session.redoLatestEdit());
  } catch (error) {
    showSpatialSkeletonActionError(kind, error);
  }
}
