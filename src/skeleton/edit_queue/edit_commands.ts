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
  reroot: "rerootSkeletons",
  editNodeDescription: "editNodeDescription",
  editNodeTrueEnd: "editNodeTrueEnd",
  editNodeRadius: "editNodeRadius",
  editNodeConfidence: "editNodeConfidence",
  mergeSkeletons: "mergeSkeletons",
  splitSkeletons: "splitSkeletons",
} as const;

export type SpatialSkeletonAction =
  (typeof SpatialSkeletonActions)[keyof typeof SpatialSkeletonActions];

const spatialSkeletonActionSupportLabels: Record<
  SpatialSkeletonAction,
  string
> = {
  [SpatialSkeletonActions.addNodes]: "node creation",
  [SpatialSkeletonActions.insertNodes]: "node insertion",
  [SpatialSkeletonActions.moveNodes]: "node movement",
  [SpatialSkeletonActions.deleteNodes]: "node deletion",
  [SpatialSkeletonActions.reroot]: "skeleton rerooting",
  [SpatialSkeletonActions.editNodeDescription]: "node description editing",
  [SpatialSkeletonActions.editNodeTrueEnd]: "node true-end editing",
  [SpatialSkeletonActions.editNodeRadius]: "node radius editing",
  [SpatialSkeletonActions.editNodeConfidence]: "node confidence editing",
  [SpatialSkeletonActions.mergeSkeletons]: "skeleton merging",
  [SpatialSkeletonActions.splitSkeletons]: "skeleton splitting",
};

export function getSpatialSkeletonActionSupportLabel(
  action: SpatialSkeletonAction,
) {
  return spatialSkeletonActionSupportLabels[action];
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
  SpatialSkeletonEditCommandFactory<typeof SpatialSkeletonActions.reroot>;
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
