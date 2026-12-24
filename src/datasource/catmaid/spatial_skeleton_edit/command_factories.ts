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
 * @file Turns spatial skeleton edit actions into CATMAID commands. Sends their
 * requests to a CATMAID client.
 */

import type { CatmaidClient } from "#src/datasource/catmaid/api.js";
import {
  requireCatmaidAddNodeCommandOptions,
  requireCatmaidDeleteNodeCommandPayload,
  requireCatmaidInsertNodeCommandOptions,
  requireCatmaidMergeCommandPayload,
  requireCatmaidMoveNodeCommandOptions,
  requireCatmaidNodeConfidenceCommandOptions,
  requireCatmaidNodeDescriptionCommandOptions,
  requireCatmaidNodeRadiusCommandOptions,
  requireCatmaidNodeReferenceCommandPayload,
  requireCatmaidNodeTrueEndCommandOptions,
  type CatmaidSpatialSkeletonCommandPayload,
} from "#src/datasource/catmaid/spatial_skeleton_edit/command_payloads.js";
import {
  resolveCurrentNodeId,
  resolveCurrentSegmentId,
} from "#src/datasource/catmaid/spatial_skeleton_edit/edit_plan.js";
import type { CatmaidSpatialSkeletonEditCommand } from "#src/datasource/catmaid/spatial_skeleton_edit/edit_planner.js";
import {
  CATMAID_PROVISIONAL_PHYSICAL_ID_POLICY,
  CatmaidEditPlanner,
} from "#src/datasource/catmaid/spatial_skeleton_edit/edit_planner.js";
import {
  CatmaidEditRequests,
  getCatmaidEditPosition,
} from "#src/datasource/catmaid/spatial_skeleton_edit/edit_requests.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import type {
  SpatialSkeletonAction,
  SpatialSkeletonCommandContext,
  SpatialSkeletonEditCommand,
  SpatialSkeletonEditCommandFactory,
  SpatialSkeletonEditPlannerRegistration,
  SpatialSkeletonEditPlannerProvider,
  SpatialSkeletonQueueInputRequirement,
  SpatialSkeletonQueueInputRequirements,
} from "#src/skeleton/edit_queue/api.js";
import { SpatialSkeletonActions } from "#src/skeleton/edit_queue/api.js";

function getCatmaidQueueInputRequirement(
  context: SpatialSkeletonCommandContext,
  segmentId: bigint,
  nodeId: bigint,
): SpatialSkeletonQueueInputRequirement | undefined {
  const currentSegmentId = resolveCurrentSegmentId(
    context.identities,
    segmentId,
  );
  if (currentSegmentId === 0n) return undefined;
  const currentNodeId = resolveCurrentNodeId(context.identities, nodeId);
  return {
    segmentId: currentSegmentId,
    nodeId: currentNodeId === 0n ? undefined : currentNodeId,
  };
}

function getCatmaidQueueInputRequirements(
  ...requirements: readonly (SpatialSkeletonQueueInputRequirement | undefined)[]
): SpatialSkeletonQueueInputRequirements {
  const unique = new Map<string, SpatialSkeletonQueueInputRequirement>();
  for (const requirement of requirements) {
    if (requirement === undefined) continue;
    const key = `${requirement.segmentId}:${requirement.nodeId ?? ""}`;
    if (!unique.has(key)) unique.set(key, Object.freeze({ ...requirement }));
  }
  return Object.freeze({ required: Object.freeze([...unique.values()]) });
}

function getCatmaidMergeQueueInputRequirements(
  required: SpatialSkeletonQueueInputRequirement | undefined,
  mergeTarget: SpatialSkeletonQueueInputRequirement | undefined,
): SpatialSkeletonQueueInputRequirements {
  if (
    required !== undefined &&
    mergeTarget !== undefined &&
    required.segmentId === mergeTarget.segmentId &&
    required.nodeId === mergeTarget.nodeId
  ) {
    return getCatmaidQueueInputRequirements(required);
  }
  return Object.freeze({
    required: getCatmaidQueueInputRequirements(required).required,
    ...(mergeTarget === undefined
      ? {}
      : { loadable: Object.freeze([Object.freeze({ ...mergeTarget })]) }),
  });
}

export interface CatmaidSpatialSkeletonEditCommandContext {
  getClient(): CatmaidClient;
}

const catmaidEditRequestScopes = new Map<string, object>();

function getCatmaidEditRequestScope(client: CatmaidClient) {
  if (!Number.isSafeInteger(client.projectId)) return client;
  let normalizedBaseUrl: string;
  try {
    const url = new URL(client.baseUrl);
    url.hash = "";
    url.search = "";
    url.pathname = url.pathname.replace(/\/+$/, "");
    normalizedBaseUrl = url.toString().replace(/\/+$/, "");
  } catch {
    normalizedBaseUrl = client.baseUrl.trim().replace(/\/+$/, "");
  }
  const key = `${normalizedBaseUrl}/${client.projectId}`;
  let scope = catmaidEditRequestScopes.get(key);
  if (scope === undefined) {
    scope = Object.freeze({ key });
    catmaidEditRequestScopes.set(key, scope);
  }
  return scope;
}

function cloneNode(node: SkeletonNode) {
  return Object.freeze({
    ...node,
    position: getCatmaidEditPosition(node.position),
  });
}

function freezePayload(
  payload: CatmaidSpatialSkeletonCommandPayload,
): CatmaidSpatialSkeletonCommandPayload {
  switch (payload.operation) {
    case "add-node":
      return Object.freeze({
        operation: payload.operation,
        options: Object.freeze({
          ...payload.options,
          positionInModelSpace: getCatmaidEditPosition(
            payload.options.positionInModelSpace,
          ),
        }),
      });
    case "insert-node":
      return Object.freeze({
        operation: payload.operation,
        options: Object.freeze({
          ...payload.options,
          childNodeIds: Object.freeze([...payload.options.childNodeIds]),
          positionInModelSpace: getCatmaidEditPosition(
            payload.options.positionInModelSpace,
          ),
        }),
      });
    case "move-node":
      return Object.freeze({
        operation: payload.operation,
        options: Object.freeze({
          node: cloneNode(payload.options.node),
          nextPositionInModelSpace: getCatmaidEditPosition(
            payload.options.nextPositionInModelSpace,
          ),
        }),
      });
    case "delete-node":
      return Object.freeze({
        operation: payload.operation,
        node: cloneNode(payload.node),
      });
    case "reroot":
    case "split":
      return Object.freeze({
        operation: payload.operation,
        node: Object.freeze({
          ...payload.node,
          ...(payload.node.position === undefined
            ? {}
            : {
                position: getCatmaidEditPosition(payload.node.position),
              }),
        }),
      });
    case "description":
    case "true-end":
    case "radius":
    case "confidence":
      return Object.freeze({
        operation: payload.operation,
        options: Object.freeze({
          ...payload.options,
          node: cloneNode(payload.options.node),
        }),
      }) as CatmaidSpatialSkeletonCommandPayload;
    case "merge":
      return Object.freeze({
        operation: payload.operation,
        options: Object.freeze({
          firstNode: Object.freeze({
            ...payload.options.firstNode,
            ...(payload.options.firstNode.position === undefined
              ? {}
              : {
                  position: getCatmaidEditPosition(
                    payload.options.firstNode.position,
                  ),
                }),
          }),
          secondNode: Object.freeze({
            ...payload.options.secondNode,
            ...(payload.options.secondNode.position === undefined
              ? {}
              : {
                  position: getCatmaidEditPosition(
                    payload.options.secondNode.position,
                  ),
                }),
          }),
        }),
      });
  }
}

function getQueueInputRequirements(
  payload: CatmaidSpatialSkeletonCommandPayload,
  context: SpatialSkeletonCommandContext,
): SpatialSkeletonQueueInputRequirements {
  switch (payload.operation) {
    case "add-node":
      if (payload.options.parentNodeId === undefined) {
        return getCatmaidQueueInputRequirements();
      }
      return getCatmaidQueueInputRequirements(
        getCatmaidQueueInputRequirement(
          context,
          payload.options.skeletonId,
          payload.options.parentNodeId,
        ),
      );
    case "insert-node":
      return getCatmaidQueueInputRequirements(
        getCatmaidQueueInputRequirement(
          context,
          payload.options.skeletonId,
          payload.options.parentNodeId,
        ),
        ...payload.options.childNodeIds.map((nodeId) =>
          getCatmaidQueueInputRequirement(
            context,
            payload.options.skeletonId,
            nodeId,
          ),
        ),
      );
    case "move-node":
    case "description":
    case "true-end":
    case "radius":
    case "confidence":
      return getCatmaidQueueInputRequirements(
        getCatmaidQueueInputRequirement(
          context,
          payload.options.node.segmentId,
          payload.options.node.nodeId,
        ),
      );
    case "delete-node":
    case "reroot":
    case "split":
      return getCatmaidQueueInputRequirements(
        getCatmaidQueueInputRequirement(
          context,
          payload.node.segmentId,
          payload.node.nodeId,
        ),
      );
    case "merge":
      return getCatmaidMergeQueueInputRequirements(
        getCatmaidQueueInputRequirement(
          context,
          payload.options.firstNode.segmentId,
          payload.options.firstNode.nodeId,
        ),
        getCatmaidQueueInputRequirement(
          context,
          payload.options.secondNode.segmentId,
          payload.options.secondNode.nodeId,
        ),
      );
  }
}

function makeCommand(
  action: SpatialSkeletonAction,
  label: string,
  payload: CatmaidSpatialSkeletonCommandPayload,
): CatmaidSpatialSkeletonEditCommand {
  const frozenPayload = freezePayload(payload);
  return Object.freeze({
    action,
    label,
    payload: frozenPayload,
    getQueueInputRequirements(context: SpatialSkeletonCommandContext) {
      return getQueueInputRequirements(frozenPayload, context);
    },
  });
}

function makeCatmaidCommandFactory<TAction extends SpatialSkeletonAction>(
  action: TAction,
  createCommand: (payload: object) => SpatialSkeletonEditCommand,
): SpatialSkeletonEditCommandFactory<TAction> {
  return {
    action,
    createCommand,
  };
}

export class CatmaidSpatialSkeletonEditCommands {
  private editRequestScope: object | undefined;

  constructor(
    private readonly context: CatmaidSpatialSkeletonEditCommandContext,
  ) {}

  readonly editPlannerProvider: SpatialSkeletonEditPlannerProvider = {
    createPlanner: ({ identities, provisionalIds }) => {
      const getClient = () => this.context.getClient();
      const registration: SpatialSkeletonEditPlannerRegistration = {
        planner: new CatmaidEditPlanner(identities, provisionalIds),
        editRequestAdapter: new CatmaidEditRequests(
          getClient,
          (this.editRequestScope ??= getCatmaidEditRequestScope(getClient())),
        ),
        provisionalPhysicalIdPolicy: CATMAID_PROVISIONAL_PHYSICAL_ID_POLICY,
      };
      return registration;
    },
  };

  readonly addNodesCommand = makeCatmaidCommandFactory(
    SpatialSkeletonActions.addNodes,
    (payload) =>
      makeCommand(SpatialSkeletonActions.addNodes, "Add node", {
        operation: "add-node",
        options: requireCatmaidAddNodeCommandOptions(payload),
      }),
  );

  readonly insertNodesCommand = makeCatmaidCommandFactory(
    SpatialSkeletonActions.insertNodes,
    (payload) =>
      makeCommand(SpatialSkeletonActions.insertNodes, "Insert node", {
        operation: "insert-node",
        options: requireCatmaidInsertNodeCommandOptions(payload),
      }),
  );

  readonly moveNodesCommand = makeCatmaidCommandFactory(
    SpatialSkeletonActions.moveNodes,
    (payload) =>
      makeCommand(SpatialSkeletonActions.moveNodes, "Move node", {
        operation: "move-node",
        options: requireCatmaidMoveNodeCommandOptions(payload),
      }),
  );

  readonly deleteNodesCommand = makeCatmaidCommandFactory(
    SpatialSkeletonActions.deleteNodes,
    (payload) =>
      makeCommand(SpatialSkeletonActions.deleteNodes, "Delete node", {
        operation: "delete-node",
        node: requireCatmaidDeleteNodeCommandPayload(payload),
      }),
  );

  readonly rerootCommand = makeCatmaidCommandFactory(
    SpatialSkeletonActions.reroot,
    (payload) =>
      makeCommand(SpatialSkeletonActions.reroot, "Reroot skeleton", {
        operation: "reroot",
        node: requireCatmaidNodeReferenceCommandPayload(payload, "reroot"),
      }),
  );

  readonly editNodeDescriptionCommand = makeCatmaidCommandFactory(
    SpatialSkeletonActions.editNodeDescription,
    (payload) =>
      makeCommand(
        SpatialSkeletonActions.editNodeDescription,
        "Edit node description",
        {
          operation: "description",
          options: requireCatmaidNodeDescriptionCommandOptions(payload),
        },
      ),
  );

  readonly editNodeTrueEndCommand = makeCatmaidCommandFactory(
    SpatialSkeletonActions.editNodeTrueEnd,
    (payload) =>
      makeCommand(
        SpatialSkeletonActions.editNodeTrueEnd,
        "Edit node true end state",
        {
          operation: "true-end",
          options: requireCatmaidNodeTrueEndCommandOptions(payload),
        },
      ),
  );

  readonly editNodeRadiusCommand = makeCatmaidCommandFactory(
    SpatialSkeletonActions.editNodeRadius,
    (payload) =>
      makeCommand(SpatialSkeletonActions.editNodeRadius, "Edit node radius", {
        operation: "radius",
        options: requireCatmaidNodeRadiusCommandOptions(payload),
      }),
  );

  readonly editNodeConfidenceCommand = makeCatmaidCommandFactory(
    SpatialSkeletonActions.editNodeConfidence,
    (payload) =>
      makeCommand(
        SpatialSkeletonActions.editNodeConfidence,
        "Edit node confidence",
        {
          operation: "confidence",
          options: requireCatmaidNodeConfidenceCommandOptions(payload),
        },
      ),
  );

  readonly mergeSkeletonsCommand = makeCatmaidCommandFactory(
    SpatialSkeletonActions.mergeSkeletons,
    (payload) =>
      makeCommand(SpatialSkeletonActions.mergeSkeletons, "Merge skeletons", {
        operation: "merge",
        options: requireCatmaidMergeCommandPayload(payload),
      }),
  );

  readonly splitSkeletonsCommand = makeCatmaidCommandFactory(
    SpatialSkeletonActions.splitSkeletons,
    (payload) =>
      makeCommand(SpatialSkeletonActions.splitSkeletons, "Split skeleton", {
        operation: "split",
        node: requireCatmaidNodeReferenceCommandPayload(payload, "split"),
      }),
  );
}
