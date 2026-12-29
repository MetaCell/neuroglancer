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
 * @file Defines the spatial skeleton edit actions, and the edit command and
 * command factory a datasource implements for each.
 */

import type { SpatialSkeletonIdentityService } from "#src/skeleton/edit_queue/logical_id_map.js";
import type { SpatialSkeletonQueueInputRequirements } from "#src/skeleton/edit_queue/queue_input.js";

export const SpatialSkeletonActions = {
  addNodes: "addNodes",
  insertNodes: "insertNodes",
  moveNodes: "moveNodes",
  deleteNodes: "deleteNodes",
  rerootSkeletons: "rerootSkeletons",
  editNodeDescription: "editNodeDescription",
  editNodeTrueEnd: "editNodeTrueEnd",
  editNodeRadius: "editNodeRadius",
  editNodeConfidence: "editNodeConfidence",
  mergeSkeletons: "mergeSkeletons",
  splitSkeletons: "splitSkeletons",
} as const;

export type SpatialSkeletonAction =
  (typeof SpatialSkeletonActions)[keyof typeof SpatialSkeletonActions];

export const DEFAULT_SPATIAL_SKELETON_EDIT_ACTIONS = [
  SpatialSkeletonActions.addNodes,
  SpatialSkeletonActions.moveNodes,
  SpatialSkeletonActions.deleteNodes,
] as const satisfies readonly SpatialSkeletonAction[];

interface SpatialSkeletonActionDescription {
  /** A noun phrase, such as "node deletion". */
  readonly supportLabel: string;
  /** Completes "Failed to …". */
  readonly failureLabel: string;
  /** Shown until the edit's preview is shown. */
  readonly pendingText?: string;
}

export const SPATIAL_SKELETON_ACTION_DESCRIPTIONS: Readonly<
  Record<SpatialSkeletonAction, SpatialSkeletonActionDescription>
> = {
  [SpatialSkeletonActions.addNodes]: {
    supportLabel: "node creation",
    failureLabel: "create node",
    pendingText: "Creating node...",
  },
  [SpatialSkeletonActions.insertNodes]: {
    supportLabel: "node insertion",
    failureLabel: "insert node",
    pendingText: "Inserting node...",
  },
  [SpatialSkeletonActions.moveNodes]: {
    supportLabel: "node movement",
    failureLabel: "move node",
  },
  [SpatialSkeletonActions.deleteNodes]: {
    supportLabel: "node deletion",
    failureLabel: "delete node",
    pendingText: "Deleting node...",
  },
  [SpatialSkeletonActions.rerootSkeletons]: {
    supportLabel: "skeleton rerooting",
    failureLabel: "reroot skeleton",
  },
  [SpatialSkeletonActions.editNodeDescription]: {
    supportLabel: "node description editing",
    failureLabel: "update node description",
  },
  [SpatialSkeletonActions.editNodeTrueEnd]: {
    supportLabel: "node true-end editing",
    failureLabel: "toggle true end",
  },
  [SpatialSkeletonActions.editNodeRadius]: {
    supportLabel: "node radius editing",
    failureLabel: "update node radius",
  },
  [SpatialSkeletonActions.editNodeConfidence]: {
    supportLabel: "node confidence editing",
    failureLabel: "update node confidence",
  },
  [SpatialSkeletonActions.mergeSkeletons]: {
    supportLabel: "skeleton merging",
    failureLabel: "merge skeletons",
    pendingText: "Merging skeletons...",
  },
  [SpatialSkeletonActions.splitSkeletons]: {
    supportLabel: "skeleton splitting",
    failureLabel: "split skeleton",
    pendingText: "Splitting skeleton...",
  },
};

export function describeUnsupportedSpatialSkeletonActions(
  actions: readonly SpatialSkeletonAction[],
) {
  const labels = actions.map(
    (action) => SPATIAL_SKELETON_ACTION_DESCRIPTIONS[action].supportLabel,
  );
  return `The active skeleton source does not support ${labels.join(", ")}.`;
}

export interface SpatialSkeletonCommandContext {
  readonly identities: SpatialSkeletonIdentityService;
}

/** Describes an edit. It cannot run itself or change history. */
export interface SpatialSkeletonEditCommand<TPayload = unknown> {
  readonly action: SpatialSkeletonAction;
  readonly label: string;
  readonly payload: TPayload;
  /** Complete skeletons that must be loaded before an execute intent is queued. */
  getQueueInputRequirements(
    context: SpatialSkeletonCommandContext,
  ): SpatialSkeletonQueueInputRequirements;
}

export interface SpatialSkeletonEditCommandFactory<
  TAction extends SpatialSkeletonAction = SpatialSkeletonAction,
> {
  readonly action: TAction;
  createCommand(payload: object): SpatialSkeletonEditCommand;
}

export type SpatialSkeletonAddNodesCommandFactory =
  SpatialSkeletonEditCommandFactory<typeof SpatialSkeletonActions.addNodes>;
export type SpatialSkeletonInsertNodesCommandFactory =
  SpatialSkeletonEditCommandFactory<typeof SpatialSkeletonActions.insertNodes>;
export type SpatialSkeletonMoveNodesCommandFactory =
  SpatialSkeletonEditCommandFactory<typeof SpatialSkeletonActions.moveNodes>;
export type SpatialSkeletonDeleteNodesCommandFactory =
  SpatialSkeletonEditCommandFactory<typeof SpatialSkeletonActions.deleteNodes>;
export type SpatialSkeletonRerootCommandFactory =
  SpatialSkeletonEditCommandFactory<
    typeof SpatialSkeletonActions.rerootSkeletons
  >;
export type SpatialSkeletonEditNodeDescriptionCommandFactory =
  SpatialSkeletonEditCommandFactory<
    typeof SpatialSkeletonActions.editNodeDescription
  >;
export type SpatialSkeletonEditNodeTrueEndCommandFactory =
  SpatialSkeletonEditCommandFactory<
    typeof SpatialSkeletonActions.editNodeTrueEnd
  >;
export type SpatialSkeletonEditNodeRadiusCommandFactory =
  SpatialSkeletonEditCommandFactory<
    typeof SpatialSkeletonActions.editNodeRadius
  >;
export type SpatialSkeletonEditNodeConfidenceCommandFactory =
  SpatialSkeletonEditCommandFactory<
    typeof SpatialSkeletonActions.editNodeConfidence
  >;
export type SpatialSkeletonMergeSkeletonsCommandFactory =
  SpatialSkeletonEditCommandFactory<
    typeof SpatialSkeletonActions.mergeSkeletons
  >;
export type SpatialSkeletonSplitSkeletonsCommandFactory =
  SpatialSkeletonEditCommandFactory<
    typeof SpatialSkeletonActions.splitSkeletons
  >;
