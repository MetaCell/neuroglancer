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
 * @file Turns each CATMAID Execute, Undo or Redo intent into a preview and a
 * plan, builds the edit request for each step, and reads CATMAID's results into
 * confirmed IDs.
 */

import type { CatmaidSpatialSkeletonCommandPayload } from "#src/datasource/catmaid/spatial_skeleton_edit/command_payloads.js";
import type {
  CatmaidCapturedFacts,
  CatmaidCapturedNode,
  CatmaidEditPlan,
  CatmaidEditPlanStep,
  CatmaidOperation,
  DeltaOf,
} from "#src/datasource/catmaid/spatial_skeleton_edit/edit_plan.js";
import {
  getAttributeChanges,
  getFormerRoot,
  makeSteps,
  requirePositiveId,
  resolveCurrentNodeId,
  resolveCurrentSegmentId,
} from "#src/datasource/catmaid/spatial_skeleton_edit/edit_plan.js";
import type {
  CatmaidEditRequest,
  CatmaidEditRequestResult,
} from "#src/datasource/catmaid/spatial_skeleton_edit/edit_requests.js";
import type { SkeletonNode, SkeletonVector } from "#src/skeleton/api.js";
import type {
  SpatialSkeletonEditCommand,
  SpatialSkeletonIntentCreationContext,
  SpatialSkeletonEditPlanner,
  SpatialSkeletonIntentPlan,
  SpatialSkeletonEditPlanContext,
  SpatialSkeletonIdentityService,
  SpatialSkeletonPendingEditDescriptor,
  SpatialSkeletonProvisionalPhysicalIdPolicy,
  CompleteSkeleton,
  SpatialSkeletonEditDelta,
  SpatialSkeletonEditNodeAttributes,
  SpatialSkeletonIntentResource,
  SpatialSkeletonAuthoritativeReconciliation,
  SpatialSkeletonPreviewInspectionSeed,
  SpatialSkeletonPreviewHistoryRecipe,
  SpatialSkeletonPreviewIntentDelta,
  SpatialSkeletonPreviewUiHints,
  SpatialSkeletonQueueInput,
  SpatialSkeletonLogicalNodeHandle,
  SpatialSkeletonLogicalResourceHandle,
  SpatialSkeletonLogicalSegmentHandle,
  SpatialSkeletonAuthorityLabels,
} from "#src/skeleton/edit_queue/api.js";
import {
  getSpatialSkeletonLogicalResourceKey,
  spatialSkeletonLogicalNode,
  spatialSkeletonLogicalSegment,
} from "#src/skeleton/edit_queue/api.js";

export type { CatmaidEditPlan } from "#src/datasource/catmaid/spatial_skeleton_edit/edit_plan.js";

export type CatmaidSpatialSkeletonEditCommand =
  SpatialSkeletonEditCommand<CatmaidSpatialSkeletonCommandPayload>;

interface CatmaidMaterializationContext {
  readonly localNodeBindings: ReadonlyMap<string, bigint>;
  readonly localSegmentBindings: ReadonlyMap<string, bigint>;
}

type CatmaidEditPlanContext = SpatialSkeletonEditPlanContext<
  CatmaidEditRequest,
  CatmaidEditRequestResult
>;

function getCreatedNode(delta: DeltaOf<"add" | "restore-delete">) {
  return delta.kind === "add" ? delta.node : delta.deletedNode.node;
}

function getCreatedNodePlacement(delta: DeltaOf<"add" | "restore-delete">) {
  return delta.kind === "add"
    ? { position: delta.position, parent: delta.parent }
    : {
        position: delta.deletedNode.position,
        parent: delta.deletedNode.parent ?? undefined,
      };
}

function getAttributeNode(
  delta: DeltaOf<"node-attributes" | "restore-delete">,
) {
  return delta.kind === "node-attributes" ? delta.node : delta.deletedNode.node;
}

function getSplitSegments(delta: DeltaOf<"split" | "unmerge">) {
  return delta.kind === "split"
    ? { kept: delta.sourceSegment, splitOff: delta.downstreamSegment }
    : { kept: delta.firstSegment, splitOff: delta.secondSegment };
}

function getMergeSegments(delta: DeltaOf<"merge" | "join-split">) {
  return delta.kind === "merge"
    ? [delta.firstSegment, delta.secondSegment, delta.resultSegment]
    : [delta.sourceSegment, delta.downstreamSegment];
}

function requireSplitResult(result: CatmaidEditRequestResult) {
  const { existingSegmentId, newSegmentId } = result as {
    readonly existingSegmentId?: bigint;
    readonly newSegmentId?: bigint;
  };
  return {
    keptId: requirePositiveId(existingSegmentId, "split existing skeleton"),
    splitOffId: requirePositiveId(newSegmentId, "split result skeleton"),
  };
}

function resolveCurrentIds(
  command: CatmaidSpatialSkeletonEditCommand,
  queueInput: SpatialSkeletonQueueInput,
  identities: SpatialSkeletonIdentityService,
): CatmaidSpatialSkeletonEditCommand {
  const resolveNode = <T extends { nodeId: bigint; segmentId: bigint }>(
    node: T,
  ): T => {
    const nodeId = resolveCurrentNodeId(identities, node.nodeId);
    let currentSegmentId: bigint | undefined;
    for (const { skeleton } of queueInput.segments) {
      currentSegmentId = skeleton.getNode(nodeId)?.segmentId;
      if (currentSegmentId !== undefined) break;
    }
    const segmentId =
      currentSegmentId ?? resolveCurrentSegmentId(identities, node.segmentId);
    return Object.freeze({ ...node, nodeId, segmentId });
  };
  const { payload } = command;
  let resolved: CatmaidSpatialSkeletonCommandPayload;
  switch (payload.operation) {
    case "merge":
      resolved = {
        ...payload,
        options: {
          ...payload.options,
          firstNode: resolveNode(payload.options.firstNode),
          secondNode: resolveNode(payload.options.secondNode),
        },
      };
      break;
    case "add-node":
    case "insert-node": {
      const { options } = payload;
      if (options.parentNodeId === undefined) return command;
      const parent = resolveNode({
        nodeId: options.parentNodeId,
        segmentId: options.skeletonId,
      });
      resolved = {
        ...payload,
        options: {
          ...options,
          parentNodeId: parent.nodeId,
          skeletonId: parent.segmentId,
        },
      } as CatmaidSpatialSkeletonCommandPayload;
      break;
    }
    case "delete-node":
    case "reroot":
    case "split":
      resolved = {
        ...payload,
        node: resolveNode(payload.node),
      } as CatmaidSpatialSkeletonCommandPayload;
      break;
    case "move-node":
    case "description":
    case "true-end":
    case "radius":
    case "confidence":
      resolved = {
        ...payload,
        options: {
          ...payload.options,
          node: resolveNode(payload.options.node),
        },
      } as CatmaidSpatialSkeletonCommandPayload;
      break;
  }
  return Object.freeze({ ...command, payload: Object.freeze(resolved) });
}

// Match CATMAID creation defaults so later history captures complete values.
const CATMAID_CREATED_NODE_ATTRIBUTES = Object.freeze({
  radius: 0,
  confidence: 0,
  isTrueEnd: false,
});

const CATMAID_OPTIMISTIC_STALLED_WARNING = Object.freeze({
  delayMs: 30_000,
  message:
    "CATMAID has not confirmed the optimistic skeleton edit yet. The server edit request lane is stalled, but you may continue previewing independent edits while the request remains in order.",
});

function makeCatmaidAuthorityLabels(
  operationNoun: string,
): SpatialSkeletonAuthorityLabels {
  return Object.freeze({
    authorityLabel: "CATMAID",
    operationNoun,
    stalledWarning: CATMAID_OPTIMISTIC_STALLED_WARNING,
  });
}

const CATMAID_AUTHORITY_LABELS = Object.freeze({
  "add-node": makeCatmaidAuthorityLabels("node creation"),
  "insert-node": makeCatmaidAuthorityLabels("node creation"),
  "move-node": makeCatmaidAuthorityLabels("node movement"),
  "delete-node": makeCatmaidAuthorityLabels("node deletion"),
  reroot: makeCatmaidAuthorityLabels("skeleton rerooting"),
  split: makeCatmaidAuthorityLabels("skeleton splitting"),
  merge: makeCatmaidAuthorityLabels("skeleton merging"),
  description: makeCatmaidAuthorityLabels("node description editing"),
  "true-end": makeCatmaidAuthorityLabels("node true-end editing"),
  radius: makeCatmaidAuthorityLabels("node radius editing"),
  confidence: makeCatmaidAuthorityLabels("node confidence editing"),
}) satisfies Readonly<Record<CatmaidOperation, SpatialSkeletonAuthorityLabels>>;

function copyVector(value: ArrayLike<number>): SkeletonVector {
  return Object.freeze(Array.from(value));
}

function uniqueResources(
  handles: readonly SpatialSkeletonLogicalResourceHandle[],
) {
  const resources = new Map<string, SpatialSkeletonIntentResource>();
  for (const handle of handles) {
    resources.set(getSpatialSkeletonLogicalResourceKey(handle), {
      handle,
      access: "write",
    });
  }
  return Object.freeze([...resources.values()]);
}

// CATMAID IDs are Postgres int8, so an ID from 2^63 is never a real one.
const CATMAID_FIRST_PROVISIONAL_ID = 1n << 63n;

export const CATMAID_PROVISIONAL_PHYSICAL_ID_POLICY: SpatialSkeletonProvisionalPhysicalIdPolicy =
  Object.freeze({
    allocateNodeId(intentId: number) {
      return CATMAID_FIRST_PROVISIONAL_ID + BigInt(intentId);
    },
    allocateSegmentId(intentId: number) {
      return CATMAID_FIRST_PROVISIONAL_ID + BigInt(intentId);
    },
  });

export interface CatmaidEditTypes {
  readonly input: CatmaidSpatialSkeletonEditCommand;
  readonly plan: CatmaidEditPlan;
  readonly preview: SpatialSkeletonPreviewIntentDelta;
  readonly inversePreview: SpatialSkeletonEditDelta;
  readonly editRequest: CatmaidEditRequest;
  readonly result: CatmaidEditRequestResult;
  readonly reconciliation: SpatialSkeletonAuthoritativeReconciliation;
}

export class CatmaidEditPlanner implements SpatialSkeletonEditPlanner<CatmaidEditTypes> {
  constructor(
    private readonly identities: SpatialSkeletonIdentityService,
    private readonly provisionalIds: SpatialSkeletonProvisionalPhysicalIdPolicy,
  ) {}

  private segmentHandle(segmentId: bigint) {
    return this.identities.getOrCreateSegmentHandle(segmentId);
  }

  nextAttempt(plan: CatmaidEditPlan, context: CatmaidEditPlanContext) {
    const steps = makeSteps(plan);
    const step = steps[context.committedAttempts.length];
    if (step === undefined) return undefined;
    const { committedAttempts } = context;
    return Object.freeze({
      materializeEditRequest: () =>
        this.makeEditRequest(
          this.createMaterializationContext(steps, committedAttempts),
          step,
          plan.captured,
        ),
    });
  }

  private createMaterializationContext(
    steps: readonly CatmaidEditPlanStep[],
    attempts: CatmaidEditPlanContext["committedAttempts"],
  ): CatmaidMaterializationContext {
    const localNodeBindings = new Map<string, bigint>();
    const localSegmentBindings = new Map<string, bigint>();
    for (let index = 0; index < attempts.length; ++index) {
      const { result } = attempts[index];
      const step = steps[index]!;
      switch (step.kind) {
        case "add-node":
        case "insert-node": {
          const created = result as {
            readonly nodeId?: bigint;
            readonly segmentId?: bigint;
          };
          localNodeBindings.set(
            getCreatedNode(step.delta).logicalId,
            requirePositiveId(created.nodeId, "created node result"),
          );
          localSegmentBindings.set(
            step.delta.segment.logicalId,
            requirePositiveId(created.segmentId, "created skeleton result"),
          );
          break;
        }
        case "split": {
          const { keptId, splitOffId } = requireSplitResult(result);
          const { kept, splitOff } = getSplitSegments(step.delta);
          localSegmentBindings.set(kept.logicalId, keptId);
          localSegmentBindings.set(splitOff.logicalId, splitOffId);
          break;
        }
        case "merge": {
          const resultId = requirePositiveId(
            (result as { readonly resultSegmentId?: bigint }).resultSegmentId,
            "merge result skeleton",
          );
          for (const segment of getMergeSegments(step.delta)) {
            localSegmentBindings.set(segment.logicalId, resultId);
          }
          break;
        }
      }
    }
    return Object.freeze({ localNodeBindings, localSegmentBindings });
  }

  private resolveNode(
    context: CatmaidMaterializationContext,
    handle: SpatialSkeletonLogicalNodeHandle,
  ) {
    const local = context.localNodeBindings.get(handle.logicalId);
    if (local !== undefined) return local;
    const physicalId = this.identities.resolveAuthoritativeNode(handle);
    if (physicalId === undefined) {
      const target = this.identities.resolveNodeTarget(handle);
      throw new Error(
        `CATMAID plan requires authoritative node ${handle.logicalId}; it is ${target.state}.`,
      );
    }
    return physicalId;
  }

  private resolveSegment(
    context: CatmaidMaterializationContext,
    handle: SpatialSkeletonLogicalSegmentHandle,
  ) {
    const local = context.localSegmentBindings.get(handle.logicalId);
    if (local !== undefined) return local;
    const physicalId = this.identities.resolveAuthoritativeSegment(handle);
    if (physicalId === undefined) {
      const target = this.identities.resolveSegmentTarget(handle);
      throw new Error(
        `CATMAID plan requires authoritative skeleton ${handle.logicalId}; it is ${target.state}.`,
      );
    }
    return physicalId;
  }

  private makeEditRequest(
    context: CatmaidMaterializationContext,
    step: CatmaidEditPlanStep,
    captured: CatmaidCapturedFacts,
  ): CatmaidEditRequest {
    switch (step.kind) {
      case "add-node": {
        const { position, parent } = getCreatedNodePlacement(step.delta);
        return {
          kind: "add-node",
          request: {
            position,
            parentNodeId:
              parent === undefined
                ? undefined
                : this.resolveNode(context, parent),
          },
        };
      }
      case "insert-node": {
        const { position, parent } = getCreatedNodePlacement(step.delta);
        if (parent === undefined) {
          throw new Error("CATMAID insert plan is missing its parent.");
        }
        return {
          kind: "insert-node",
          request: {
            position,
            parentNodeId: this.resolveNode(context, parent),
            childNodeIds: step.delta.children.map((handle) =>
              this.resolveNode(context, handle),
            ),
          },
        };
      }
      case "delete-node":
        return {
          kind: "delete-node",
          request: { nodeId: this.resolveNode(context, step.delta.node) },
        };
      case "move-node":
        return {
          kind: "move-node",
          request: {
            nodeId: this.resolveNode(context, step.delta.node),
            position: step.delta.position,
          },
        };
      case "description": {
        const changes = getAttributeChanges(step.delta);
        return {
          kind: "description",
          request: {
            nodeId: this.resolveNode(context, getAttributeNode(step.delta)),
            description: changes.description ?? "",
            previousDescription: captured.previousDescription,
            isTrueEnd:
              step.delta.kind === "restore-delete" &&
              changes.isTrueEnd === true,
          },
        };
      }
      case "true-end":
        return {
          kind: "true-end",
          request: {
            nodeId: this.resolveNode(context, getAttributeNode(step.delta)),
            isTrueEnd: getAttributeChanges(step.delta).isTrueEnd === true,
          },
        };
      case "radius":
        return {
          kind: "radius",
          request: {
            nodeId: this.resolveNode(context, getAttributeNode(step.delta)),
            radius: getAttributeChanges(step.delta).radius ?? 0,
          },
        };
      case "confidence":
        return {
          kind: "confidence",
          request: {
            nodeId: this.resolveNode(context, getAttributeNode(step.delta)),
            confidence: getAttributeChanges(step.delta).confidence ?? 0,
          },
        };
      case "restore-confidence":
        return {
          kind: "confidence",
          request: {
            nodeId: this.resolveNode(context, step.node),
            confidence: step.confidence,
          },
        };
      case "reroot":
        return {
          kind: "reroot",
          request: { nodeId: this.resolveNode(context, step.node) },
        };
      case "split":
        return {
          kind: "split",
          request: {
            nodeId: this.resolveNode(
              context,
              step.delta.kind === "split"
                ? step.delta.node
                : step.delta.secondNode,
            ),
          },
        };
      case "merge": {
        const { delta } = step;
        const [fromNode, toNode, fromSegment, toSegment] =
          delta.kind === "merge"
            ? [
                delta.firstNode,
                delta.secondNode,
                delta.firstSegment,
                delta.secondSegment,
              ]
            : [
                delta.formerParent,
                delta.node,
                delta.sourceSegment,
                delta.downstreamSegment,
              ];
        const editRequest: CatmaidEditRequest<"merge"> = Object.freeze({
          kind: "merge",
          request: Object.freeze({
            fromNodeId: this.resolveNode(context, fromNode),
            toNodeId: this.resolveNode(context, toNode),
          }),
          inputSegmentIds: Object.freeze([
            this.resolveSegment(context, fromSegment),
            this.resolveSegment(context, toSegment),
          ] as const),
        });
        return editRequest;
      }
    }
  }

  createReconciliation(
    plan: CatmaidEditPlan,
    context: CatmaidEditPlanContext,
  ): SpatialSkeletonAuthoritativeReconciliation {
    const nodeBindings: Array<
      readonly [SpatialSkeletonLogicalNodeHandle, bigint]
    > = [];
    const segmentBindings: Array<
      readonly [SpatialSkeletonLogicalSegmentHandle, bigint]
    > = [];
    const retired = new Map<string, SpatialSkeletonLogicalResourceHandle>();
    const retiredSegmentIds = new Set<bigint>();
    let finalizedPreviewDelta: SpatialSkeletonEditDelta | undefined;

    const steps = makeSteps(plan);
    const attempts = context.committedAttempts;
    for (let index = 0; index < attempts.length; ++index) {
      const committed = attempts[index];
      const step = steps[index]!;
      switch (step.kind) {
        case "add-node":
        case "insert-node": {
          const result = committed.result as {
            readonly nodeId?: bigint;
            readonly segmentId?: bigint;
          };
          nodeBindings.push([
            getCreatedNode(step.delta),
            requirePositiveId(result.nodeId, "created node result"),
          ]);
          segmentBindings.push([
            step.delta.segment,
            requirePositiveId(result.segmentId, "created skeleton result"),
          ]);
          break;
        }
        case "description": {
          const { delta } = step;
          const { description } = committed.result as {
            description?: string;
          };
          if (
            delta.kind === "node-attributes" &&
            description !== delta.changes.description
          ) {
            finalizedPreviewDelta = {
              kind: "node-attributes",
              segment: delta.segment,
              node: delta.node,
              changes: { description },
            };
          }
          break;
        }
        case "delete-node": {
          const { node, segment } = step.delta;
          retired.set(getSpatialSkeletonLogicalResourceKey(node), node);
          if (plan.captured.parent === undefined) {
            retired.set(getSpatialSkeletonLogicalResourceKey(segment), segment);
          }
          break;
        }
        case "split": {
          const { keptId, splitOffId } = requireSplitResult(committed.result);
          const { kept, splitOff } = getSplitSegments(step.delta);
          segmentBindings.push([kept, keptId], [splitOff, splitOffId]);
          break;
        }
        case "merge": {
          const result = committed.result as {
            resultSegmentId?: bigint;
            deletedSegmentId?: bigint;
            reversed?: boolean;
          };
          const resultId = requirePositiveId(
            result.resultSegmentId,
            "merge result skeleton",
          );
          const deletedId = requirePositiveId(
            result.deletedSegmentId,
            "merge deleted skeleton",
          );
          const [fromId, toId] = this.requireMergeInputSegmentIds(
            committed.editRequest,
          );
          const { delta } = step;
          if (delta.kind === "join-split") {
            if (result.reversed === true) {
              throw new Error(
                "CATMAID reversed the merge used to undo a split; reload is required to reconcile the committed topology.",
              );
            }
            if (resultId !== fromId || deletedId !== toId) {
              throw new Error(
                "CATMAID split Undo merge result does not match its input skeletons.",
              );
            }
          } else {
            const reversed = result.reversed === true;
            if (
              resultId !== (reversed ? toId : fromId) ||
              deletedId !== (reversed ? fromId : toId)
            ) {
              throw new Error(
                "CATMAID merge result does not match its input skeletons and reported orientation.",
              );
            }
            if (reversed) {
              finalizedPreviewDelta = {
                kind: "merge",
                firstSegment: delta.secondSegment,
                secondSegment: delta.firstSegment,
                resultSegment: delta.resultSegment,
                firstNode: delta.secondNode,
                secondNode: delta.firstNode,
              };
            }
          }
          // Later edits and history may name either merged segment.
          for (const segment of getMergeSegments(delta)) {
            segmentBindings.push([segment, resultId]);
          }
          retiredSegmentIds.add(deletedId);
          break;
        }
      }
    }

    return Object.freeze({
      bindings: Object.freeze({
        nodes: Object.freeze(nodeBindings),
        segments: Object.freeze(segmentBindings),
      }),
      retiredResources: Object.freeze([...retired.values()]),
      ...(retiredSegmentIds.size === 0
        ? {}
        : { retiredSegmentIds: Object.freeze([...retiredSegmentIds]) }),
      ...(finalizedPreviewDelta === undefined ? {} : { finalizedPreviewDelta }),
    });
  }

  private requireMergeInputSegmentIds(
    editRequest: CatmaidEditRequest,
  ): readonly [bigint, bigint] {
    if (editRequest.kind !== "merge") {
      throw new Error("CATMAID merge reconciliation lost its edit request.");
    }
    return editRequest.inputSegmentIds;
  }

  describeIntent(input: CatmaidSpatialSkeletonEditCommand) {
    const { payload } = input;
    return Object.freeze({
      operation: getQueueOperation(payload.operation),
      authorityLabels: CATMAID_AUTHORITY_LABELS[payload.operation],
      ...(payload.operation === "merge"
        ? {
            pendingEdit: Object.freeze({
              operation: "merge" as const,
              segmentIds: Object.freeze([
                payload.options.firstNode.segmentId,
                payload.options.secondNode.segmentId,
              ]),
              endpointNodeIds: Object.freeze([
                payload.options.firstNode.nodeId,
                payload.options.secondNode.nodeId,
              ]),
              lastKnownPositions: Object.freeze(
                [payload.options.firstNode, payload.options.secondNode].flatMap(
                  (node) =>
                    node.position === undefined
                      ? []
                      : [
                          Object.freeze({
                            nodeId: node.nodeId,
                            position: node.position,
                          }),
                        ],
                ),
              ),
            }),
          }
        : {}),
    });
  }

  planIntent(
    input: CatmaidSpatialSkeletonEditCommand,
    context: SpatialSkeletonIntentCreationContext<CatmaidEditTypes>,
  ): SpatialSkeletonIntentPlan<
    CatmaidEditPlan,
    SpatialSkeletonPreviewIntentDelta
  > {
    const plan =
      context.kind === "execute"
        ? this.createExecutePlan(input, context.intentId, context.queueInput)
        : this.createHistoryPlan(context.recipe, context.kind);
    return {
      operation: getQueueOperation(plan.operation),
      authorityLabels: CATMAID_AUTHORITY_LABELS[plan.operation],
      logicalResources: getLogicalResources(plan.delta),
      pendingEdit: this.makePendingEditDescriptor(plan),
      preview: this.makePreview(
        plan,
        context.kind,
        context.intentId,
        context.kind === "execute"
          ? this.captureInspectionSeed(context.queueInput, plan.captured)
          : undefined,
      ),
      plan,
    };
  }

  private createExecutePlan(
    command: CatmaidSpatialSkeletonEditCommand,
    intentId: number,
    queueInput: SpatialSkeletonQueueInput,
  ): CatmaidEditPlan {
    const { payload } = resolveCurrentIds(command, queueInput, this.identities);
    switch (payload.operation) {
      case "add-node":
      case "insert-node":
        return this.planAdd(payload, intentId, queueInput);
      case "move-node":
        return this.planMove(payload, queueInput);
      case "delete-node":
        return this.planDelete(payload, queueInput);
      case "reroot":
        return this.planReroot(payload, queueInput);
      case "description":
      case "true-end":
      case "radius":
      case "confidence":
        return this.planAttribute(payload, queueInput);
      case "split":
        return this.planSplit(payload, intentId, queueInput);
      case "merge":
        return this.planMerge(payload, intentId, queueInput);
    }
  }

  /** The forward delta already holds any change CATMAID made to the edit. */
  private createHistoryPlan(
    recipe: SpatialSkeletonPreviewHistoryRecipe<CatmaidEditTypes>,
    kind: "undo" | "redo",
  ): CatmaidEditPlan {
    const { plan, preview, inversePreview } = recipe;
    let delta = preview.delta;
    if (kind === "undo") {
      if (inversePreview === undefined) {
        throw new Error("CATMAID Undo is missing its inverse delta.");
      }
      delta = inversePreview;
    }
    let captured =
      inversePreview === undefined
        ? plan.captured
        : refreshCapturedFacts(plan.captured, inversePreview);
    const replacedDelta = kind === "undo" ? preview.delta : inversePreview;
    if (
      plan.operation === "description" &&
      replacedDelta?.kind === "node-attributes"
    ) {
      captured = Object.freeze({
        ...captured,
        previousDescription: replacedDelta.changes.description,
      });
    }
    return Object.freeze({ operation: plan.operation, delta, captured });
  }

  private makePendingEditDescriptor(
    plan: CatmaidEditPlan,
  ): SpatialSkeletonPendingEditDescriptor | undefined {
    const { delta, captured } = plan;
    const segmentIds = captured.segmentIds;
    switch (plan.operation) {
      case "delete-node": {
        if (delta.kind !== "delete" && delta.kind !== "restore-delete") break;
        const node = requireCapturedNode(captured);
        // A confirmed delete retires its binding before the Undo is planned.
        const nodeId =
          this.identities.resolveNode(node) ??
          captured.nodes.get(node.logicalId)?.nodeId;
        if (nodeId === undefined) {
          throw new Error(
            `CATMAID did not capture deleted node ${node.logicalId}.`,
          );
        }
        return Object.freeze({
          operation: "delete",
          logicalNodeHandles: Object.freeze([node]),
          logicalSegmentHandles: Object.freeze([delta.segment]),
          segmentIds,
          nodeId,
          lastKnownPositions: Object.freeze([
            {
              nodeId,
              position: requireCapturedPosition(captured, node),
            },
          ]),
        });
      }
      case "reroot": {
        if (delta.kind !== "reroot" && delta.kind !== "restore-topology") break;
        const node = requireCapturedNode(captured);
        const formerRoot =
          delta.kind === "restore-topology"
            ? getFormerRoot(delta.patches).node
            : requireFormerRoot(captured);
        return Object.freeze({
          operation: "reroot",
          logicalNodeHandles: Object.freeze([node, formerRoot]),
          logicalSegmentHandles: Object.freeze([delta.segment]),
          segmentIds,
          nodeId: this.requireNodeId(node),
          rootNodeId: this.requireNodeId(formerRoot),
        });
      }
      case "split": {
        if (delta.kind !== "split" && delta.kind !== "join-split") break;
        const formerParent =
          delta.kind === "join-split"
            ? delta.formerParent
            : requireCapturedParent(captured);
        return Object.freeze({
          operation: "split",
          logicalNodeHandles: Object.freeze([delta.node, formerParent]),
          logicalSegmentHandles: Object.freeze([
            delta.sourceSegment,
            delta.downstreamSegment,
          ]),
          segmentIds,
          cutNodeId: this.requireNodeId(delta.node),
          cutParentNodeId: this.requireNodeId(formerParent),
        });
      }
      case "merge": {
        if (delta.kind !== "merge" && delta.kind !== "unmerge") break;
        return Object.freeze({
          operation: "merge",
          logicalNodeHandles: Object.freeze([
            delta.firstNode,
            delta.secondNode,
          ]),
          logicalSegmentHandles: Object.freeze([
            delta.firstSegment,
            delta.secondSegment,
            delta.kind === "merge" ? delta.resultSegment : delta.mergedSegment,
          ]),
          segmentIds,
          endpointNodeIds: Object.freeze([
            this.requireNodeId(delta.firstNode),
            this.requireNodeId(delta.secondNode),
          ]),
        });
      }
      default:
        return undefined;
    }
    throw new Error(
      `CATMAID ${plan.operation} plan has an invalid ${delta.kind} delta.`,
    );
  }

  private requireNodeId(handle: SpatialSkeletonLogicalNodeHandle) {
    const nodeId = this.identities.resolveNode(handle);
    if (nodeId === undefined) {
      throw new Error(`CATMAID node ${handle.logicalId} has no physical id.`);
    }
    return nodeId;
  }

  private captureNodes(
    queueInput: SpatialSkeletonQueueInput,
    segmentIds: readonly bigint[],
    nodeIds: readonly bigint[],
  ): ReadonlyMap<string, CatmaidCapturedNode> {
    const snapshots = [...new Set(segmentIds)].map(
      (segmentId) =>
        this.requireQueueInputSegment(queueInput, segmentId).skeleton,
    );
    const uniqueNodeIds = [...new Set(nodeIds)];
    const handles = this.identities.getOrCreateNodeHandles(uniqueNodeIds);
    const nodes = new Map<string, CatmaidCapturedNode>();
    for (const nodeId of uniqueNodeIds) {
      let node: SkeletonNode | undefined;
      for (const snapshot of snapshots) {
        node = snapshot.getNode(nodeId);
        if (node !== undefined) break;
      }
      if (node === undefined) {
        throw new Error(`CATMAID queue input is missing node ${nodeId}.`);
      }
      const handle = handles.get(nodeId)!;
      nodes.set(
        handle.logicalId,
        Object.freeze({ handle, nodeId, position: copyVector(node.position) }),
      );
    }
    return nodes;
  }

  private requireQueueInputSegment(
    queueInput: SpatialSkeletonQueueInput,
    segmentId: bigint,
  ) {
    const entry = queueInput.segments.find(
      (candidate) => candidate.segmentId === segmentId,
    );
    if (entry === undefined) {
      throw new Error(
        `CATMAID edit requires admitted complete skeleton ${segmentId}.`,
      );
    }
    return entry;
  }

  private requireQueueInputNode(
    queueInput: SpatialSkeletonQueueInput,
    { segmentId, nodeId }: { segmentId: bigint; nodeId: bigint },
  ) {
    const entry = this.requireQueueInputSegment(queueInput, segmentId);
    const node = entry.skeleton.getNode(nodeId);
    if (node === undefined) {
      throw new Error(`CATMAID queue input is missing node ${nodeId}.`);
    }
    return { snapshot: entry.skeleton, node };
  }

  private getPathToRoot(snapshot: CompleteSkeleton, targetNodeId: bigint) {
    const path: SkeletonNode[] = [];
    const seen = new Set<bigint>();
    let current = snapshot.getNode(targetNodeId);
    if (current === undefined) {
      throw new Error(`CATMAID queue input is missing node ${targetNodeId}.`);
    }
    while (current !== undefined) {
      if (seen.has(current.nodeId)) {
        throw new Error("CATMAID path to root is cyclic.");
      }
      seen.add(current.nodeId);
      path.push(current);
      if (current.parentNodeId === undefined) break;
      const parent = snapshot.getNode(current.parentNodeId);
      if (parent === undefined) {
        throw new Error(
          `CATMAID path to root is missing parent ${current.parentNodeId}.`,
        );
      }
      current = parent;
    }
    return Object.freeze(path);
  }

  private planAdd(
    payload: PayloadOf<"add-node" | "insert-node">,
    intentId: number,
    queueInput: SpatialSkeletonQueueInput,
  ): CatmaidEditPlan {
    const { options } = payload;
    const childNodeIds =
      payload.operation === "insert-node" ? payload.options.childNodeIds : [];
    const parentNodeId = options.parentNodeId;
    if (parentNodeId !== undefined) {
      for (const nodeId of childNodeIds) {
        const { node: child } = this.requireQueueInputNode(queueInput, {
          segmentId: options.skeletonId,
          nodeId,
        });
        if (child.parentNodeId !== parentNodeId) {
          throw new Error(
            `Node ${nodeId} is not a child of node ${parentNodeId}.`,
          );
        }
      }
    }
    const node = spatialSkeletonLogicalNode(`intent:${intentId}:created-node`);
    const position = copyVector(options.positionInModelSpace);
    const segmentIds = parentNodeId === undefined ? [] : [options.skeletonId];
    const nodes = this.captureNodes(
      queueInput,
      segmentIds,
      parentNodeId === undefined ? [] : [parentNodeId, ...childNodeIds],
    );
    const parent =
      parentNodeId === undefined
        ? undefined
        : getCapturedHandle(nodes, parentNodeId);
    const segment =
      parent === undefined
        ? spatialSkeletonLogicalSegment(`intent:${intentId}:created-segment`)
        : this.segmentHandle(options.skeletonId);
    const delta: SpatialSkeletonEditDelta =
      childNodeIds.length === 0
        ? {
            kind: "add",
            segment,
            node,
            parent,
            position,
            attributes: CATMAID_CREATED_NODE_ATTRIBUTES,
          }
        : {
            kind: "restore-delete",
            segment,
            deletedNode: {
              node,
              parent: parent ?? null,
              position,
              attributes: CATMAID_CREATED_NODE_ATTRIBUTES,
            },
            children: childNodeIds.map((nodeId) =>
              getCapturedHandle(nodes, nodeId),
            ),
          };
    return freezePlan(payload.operation, delta, {
      segmentIds: Object.freeze(segmentIds),
      nodes,
      node,
      parent,
      position,
    });
  }

  private planMove(
    payload: PayloadOf<"move-node">,
    queueInput: SpatialSkeletonQueueInput,
  ): CatmaidEditPlan {
    const { node: target, nextPositionInModelSpace } = payload.options;
    const position = copyVector(nextPositionInModelSpace);
    const nodes = this.captureNodes(
      queueInput,
      [target.segmentId],
      [target.nodeId],
    );
    const node = getCapturedHandle(nodes, target.nodeId);
    return freezePlan(
      "move-node",
      {
        kind: "move",
        segment: this.segmentHandle(target.segmentId),
        node,
        position,
      },
      {
        segmentIds: Object.freeze([target.segmentId]),
        nodes,
        node,
        position,
      },
    );
  }

  private planDelete(
    payload: PayloadOf<"delete-node">,
    queueInput: SpatialSkeletonQueueInput,
  ): CatmaidEditPlan {
    const { segmentId } = payload.node;
    const { snapshot, node: deleted } = this.requireQueueInputNode(
      queueInput,
      payload.node,
    );
    const childIds: bigint[] = [];
    snapshot.forEachNode((candidate) => {
      if (candidate.parentNodeId === deleted.nodeId) {
        childIds.push(candidate.nodeId);
      }
    });
    if (deleted.parentNodeId === undefined && childIds.length !== 0) {
      throw new Error(
        "Deleting a root node with children is blocked. Reroot the skeleton manually before deleting it.",
      );
    }
    const nodes = this.captureNodes(
      queueInput,
      [segmentId],
      [
        deleted.nodeId,
        ...(deleted.parentNodeId === undefined ? [] : [deleted.parentNodeId]),
        ...childIds,
      ],
    );
    const node = getCapturedHandle(nodes, deleted.nodeId);
    return freezePlan(
      "delete-node",
      { kind: "delete", segment: this.segmentHandle(segmentId), node },
      {
        segmentIds: Object.freeze([segmentId]),
        nodes,
        node,
        parent:
          deleted.parentNodeId === undefined
            ? undefined
            : getCapturedHandle(nodes, deleted.parentNodeId),
      },
    );
  }

  private planAttribute(
    payload: PayloadOf<"description" | "true-end" | "radius" | "confidence">,
    queueInput: SpatialSkeletonQueueInput,
  ): CatmaidEditPlan {
    const target = payload.options.node;
    const { snapshot, node: current } = this.requireQueueInputNode(
      queueInput,
      target,
    );
    let changes: SpatialSkeletonEditNodeAttributes;
    switch (payload.operation) {
      case "description":
        changes = { description: payload.options.nextDescription };
        break;
      case "true-end": {
        const { nextIsTrueEnd } = payload.options;
        if (nextIsTrueEnd) {
          if (current.parentNodeId === undefined) {
            throw new Error("Cannot set the root node as a true end.");
          }
          let hasChild = false;
          snapshot.forEachNode((candidate) => {
            if (candidate.parentNodeId === current.nodeId) hasChild = true;
          });
          if (hasChild) {
            throw new Error("Only leaf nodes can be marked as true ends.");
          }
        }
        changes = { isTrueEnd: nextIsTrueEnd };
        break;
      }
      case "radius":
        changes = { radius: payload.options.nextRadius };
        break;
      case "confidence":
        changes = { confidence: payload.options.nextConfidence };
        break;
    }
    const nodes = this.captureNodes(
      queueInput,
      [target.segmentId],
      [target.nodeId],
    );
    const node = getCapturedHandle(nodes, target.nodeId);
    return freezePlan(
      payload.operation,
      {
        kind: "node-attributes",
        segment: this.segmentHandle(target.segmentId),
        node,
        changes,
      },
      {
        segmentIds: Object.freeze([target.segmentId]),
        nodes,
        node,
        ...(payload.operation === "description"
          ? { previousDescription: current.description }
          : {}),
      },
    );
  }

  private planReroot(
    payload: PayloadOf<"reroot">,
    queueInput: SpatialSkeletonQueueInput,
  ): CatmaidEditPlan {
    const { segmentId, nodeId } = payload.node;
    const { snapshot } = this.requireQueueInputNode(queueInput, payload.node);
    const path = this.getPathToRoot(snapshot, nodeId);
    const nodes = this.captureNodes(
      queueInput,
      [segmentId],
      path.map((pathNode) => pathNode.nodeId),
    );
    const node = getCapturedHandle(nodes, nodeId);
    return freezePlan(
      "reroot",
      { kind: "reroot", segment: this.segmentHandle(segmentId), node },
      {
        segmentIds: Object.freeze([segmentId]),
        nodes,
        node,
        formerRoot: getCapturedHandle(nodes, path.at(-1)!.nodeId),
      },
    );
  }

  private planSplit(
    payload: PayloadOf<"split">,
    intentId: number,
    queueInput: SpatialSkeletonQueueInput,
  ): CatmaidEditPlan {
    const { segmentId } = payload.node;
    const { node: target } = this.requireQueueInputNode(
      queueInput,
      payload.node,
    );
    if (target.parentNodeId === undefined) {
      throw new Error("Cannot split at the root node.");
    }
    const nodes = this.captureNodes(
      queueInput,
      [segmentId],
      [target.nodeId, target.parentNodeId],
    );
    const node = getCapturedHandle(nodes, target.nodeId);
    return freezePlan(
      "split",
      {
        kind: "split",
        sourceSegment: this.segmentHandle(segmentId),
        downstreamSegment: spatialSkeletonLogicalSegment(
          `intent:${intentId}:split-output`,
        ),
        node,
      },
      {
        segmentIds: Object.freeze([segmentId]),
        nodes,
        node,
        parent: getCapturedHandle(nodes, target.parentNodeId),
      },
    );
  }

  private planMerge(
    payload: PayloadOf<"merge">,
    intentId: number,
    queueInput: SpatialSkeletonQueueInput,
  ): CatmaidEditPlan {
    const { firstNode, secondNode } = payload.options;
    if (firstNode.segmentId === secondNode.segmentId) {
      throw new Error("Cannot merge nodes from the same skeleton.");
    }
    const first = this.requireQueueInputNode(queueInput, firstNode);
    const second = this.requireQueueInputNode(queueInput, secondNode);
    const segmentIds = [first.node.segmentId, second.node.segmentId];
    const nodes = this.captureNodes(
      queueInput,
      segmentIds,
      [
        ...this.getPathToRoot(first.snapshot, first.node.nodeId),
        ...this.getPathToRoot(second.snapshot, second.node.nodeId),
      ].map((pathNode) => pathNode.nodeId),
    );
    return freezePlan(
      "merge",
      {
        kind: "merge",
        firstSegment: this.segmentHandle(first.node.segmentId),
        secondSegment: this.segmentHandle(second.node.segmentId),
        resultSegment: spatialSkeletonLogicalSegment(
          `intent:${intentId}:merge-output`,
        ),
        firstNode: getCapturedHandle(nodes, first.node.nodeId),
        secondNode: getCapturedHandle(nodes, second.node.nodeId),
      },
      { segmentIds: Object.freeze(segmentIds), nodes },
    );
  }

  private makeUiHints(
    plan: CatmaidEditPlan,
    kind: "execute" | "undo" | "redo",
    options: {
      readonly rollback: boolean;
      readonly provisionalSegmentId?: bigint;
    },
  ): SpatialSkeletonPreviewUiHints {
    const { delta, captured } = plan;
    const { rollback } = options;
    const forward = (kind !== "undo") !== rollback;
    const segmentVisibility: Array<
      NonNullable<SpatialSkeletonPreviewUiHints["segmentVisibility"]>[number]
    > = [];
    const segmentVisibilityStateRemaps: Array<
      NonNullable<
        SpatialSkeletonPreviewUiHints["segmentVisibilityStateRemaps"]
      >[number]
    > = [];
    const retainSegments: SpatialSkeletonLogicalSegmentHandle[] = [];
    let selectedNode: SpatialSkeletonPreviewUiHints["selectedNode"];
    const positionOf = (node: SpatialSkeletonLogicalNodeHandle) =>
      captured.nodes.get(node.logicalId)?.position;
    const select = (
      node: SpatialSkeletonLogicalNodeHandle,
      segment: SpatialSkeletonLogicalSegmentHandle,
      position: ArrayLike<number> | undefined,
      selectOptions?: { readonly moveView: boolean },
    ) => {
      selectedNode = Object.freeze({
        kind: "select" as const,
        node,
        segment,
        ...(position === undefined
          ? {}
          : { position: Object.freeze(Array.from(position, Number)) }),
        pin: "preserve" as const,
        moveView: selectOptions?.moveView === true && !rollback,
      });
    };
    const show = (
      segment: SpatialSkeletonLogicalSegmentHandle,
      showOptions?: {
        readonly selection?: "preserve" | "pin" | "unpin";
        readonly restoreVisibilityState?: boolean;
      },
    ) => {
      const selection = showOptions?.selection;
      segmentVisibility.push(
        Object.freeze({
          segment,
          visible: true,
          ...(selection === undefined ? {} : { select: selection }),
          ...(showOptions?.restoreVisibilityState === true
            ? { restoreVisibilityState: true as const }
            : {}),
        }),
      );
    };
    const reveal = (segment: SpatialSkeletonLogicalSegmentHandle) => {
      segmentVisibility.push(
        Object.freeze({
          segment,
          visible: true,
          unlessHiddenSegmentsDrawn: true as const,
        }),
      );
    };
    const hide = (segment: SpatialSkeletonLogicalSegmentHandle) => {
      segmentVisibility.push(
        Object.freeze({ segment, visible: false, deselect: true }),
      );
    };
    const selectParentOrClear = (
      segment: SpatialSkeletonLogicalSegmentHandle,
      selectOptions: { readonly moveView: boolean },
    ) => {
      if (captured.parent === undefined) {
        hide(segment);
        selectedNode = Object.freeze({ kind: "clear" });
      } else {
        select(
          captured.parent,
          segment,
          positionOf(captured.parent),
          selectOptions,
        );
        retainSegments.push(segment);
      }
    };

    if (rollback && options.provisionalSegmentId !== undefined) {
      segmentVisibility.push(
        Object.freeze({
          provisionalSegmentId: options.provisionalSegmentId,
          visible: false,
          deselect: true,
        }),
      );
    }

    switch (delta.kind) {
      case "add":
      case "delete":
      case "restore-delete": {
        const node = requireCapturedNode(captured);
        const createsNode =
          plan.operation === "add-node" || plan.operation === "insert-node";
        if (forward === createsNode) {
          const execute = createsNode && kind === "execute";
          show(delta.segment, { selection: execute ? "pin" : "preserve" });
          select(
            node,
            delta.segment,
            createsNode ? captured.position : positionOf(node),
            { moveView: execute },
          );
          retainSegments.push(delta.segment);
        } else {
          selectParentOrClear(delta.segment, { moveView: kind === "execute" });
        }
        break;
      }
      case "move":
        selectedNode = Object.freeze({
          kind: "refresh-if-selected",
          node: delta.node,
          segment: delta.segment,
          position: forward
            ? requireCapturedPosition(captured, undefined)
            : requireCapturedPosition(captured, delta.node),
        });
        retainSegments.push(delta.segment);
        break;
      case "node-attributes":
        retainSegments.push(delta.segment);
        break;
      case "reroot":
      case "restore-topology": {
        const target = forward
          ? requireCapturedNode(captured)
          : requireFormerRoot(captured);
        show(delta.segment);
        select(target, delta.segment, positionOf(target));
        retainSegments.push(delta.segment);
        break;
      }
      case "split":
      case "join-split": {
        const { sourceSegment, downstreamSegment } = delta;
        if (forward) {
          if (rollback) {
            show(sourceSegment, { restoreVisibilityState: true });
            show(downstreamSegment, { restoreVisibilityState: true });
          } else {
            show(sourceSegment, { selection: "pin" });
            reveal(downstreamSegment);
          }
          const formerParent =
            delta.kind === "join-split"
              ? delta.formerParent
              : requireCapturedParent(captured);
          select(formerParent, sourceSegment, positionOf(formerParent));
          retainSegments.push(sourceSegment, downstreamSegment);
        } else {
          segmentVisibilityStateRemaps.push(
            Object.freeze({ from: downstreamSegment, to: sourceSegment }),
          );
          show(sourceSegment);
          hide(downstreamSegment);
          select(delta.node, sourceSegment, undefined);
          retainSegments.push(sourceSegment);
        }
        break;
      }
      case "merge":
      case "unmerge": {
        const { firstSegment, secondSegment, firstNode, secondNode } = delta;
        const mergedSegment =
          delta.kind === "merge" ? delta.resultSegment : delta.mergedSegment;
        if (forward) {
          show(mergedSegment, {
            selection: "preserve",
            restoreVisibilityState: rollback,
          });
          if (!rollback) {
            segmentVisibilityStateRemaps.push(
              Object.freeze({ from: firstSegment, to: mergedSegment }),
              Object.freeze({ from: secondSegment, to: mergedSegment }),
            );
            hide(secondSegment);
          }
          select(secondNode, mergedSegment, undefined);
          retainSegments.push(mergedSegment);
        } else {
          if (rollback) {
            show(firstSegment, { restoreVisibilityState: true });
            show(secondSegment, { restoreVisibilityState: true });
          } else {
            show(firstSegment);
            reveal(secondSegment);
          }
          select(firstNode, firstSegment, positionOf(firstNode));
          retainSegments.push(firstSegment, secondSegment);
        }
        break;
      }
    }

    return Object.freeze({
      segmentVisibilityStateRemaps: Object.freeze(segmentVisibilityStateRemaps),
      segmentVisibility: Object.freeze(segmentVisibility),
      ...(selectedNode === undefined ? {} : { selectedNode }),
      retainSegments: Object.freeze(retainSegments),
    });
  }

  private makePreview(
    plan: CatmaidEditPlan,
    kind: "execute" | "undo" | "redo",
    intentId: number,
    inspectionSeed: SpatialSkeletonPreviewInspectionSeed | undefined,
  ): SpatialSkeletonPreviewIntentDelta {
    const { delta } = plan;
    const nodeBindings: Array<
      readonly [SpatialSkeletonLogicalNodeHandle, bigint]
    > = [];
    const segmentBindings: Array<
      readonly [SpatialSkeletonLogicalSegmentHandle, bigint]
    > = [];
    let provisionalMergeSegmentId: bigint | undefined;
    const allocateSegment = (segment: SpatialSkeletonLogicalSegmentHandle) => {
      const segmentId = this.provisionalIds.allocateSegmentId(intentId);
      segmentBindings.push([segment, segmentId]);
      return segmentId;
    };
    switch (delta.kind) {
      case "add":
      case "restore-delete": {
        nodeBindings.push([
          getCreatedNode(delta),
          this.provisionalIds.allocateNodeId(intentId),
        ]);
        const { parent } = getCreatedNodePlacement(delta);
        if (parent === undefined) allocateSegment(delta.segment);
        break;
      }
      case "split":
        allocateSegment(delta.downstreamSegment);
        break;
      // The handle may resolve to a saved skeleton once this attempt rolls back.
      case "merge":
        provisionalMergeSegmentId = allocateSegment(delta.resultSegment);
        break;
      case "unmerge":
        provisionalMergeSegmentId = allocateSegment(delta.secondSegment);
        break;
    }
    return Object.freeze({
      delta,
      ...(inspectionSeed === undefined ? {} : { inspectionSeed }),
      ...(nodeBindings.length === 0 && segmentBindings.length === 0
        ? {}
        : {
            provisionalBindings: Object.freeze({
              nodes: Object.freeze(nodeBindings),
              segments: Object.freeze(segmentBindings),
            }),
          }),
      uiHints: this.makeUiHints(plan, kind, { rollback: false }),
      rollbackUiHints: this.makeUiHints(plan, kind, {
        rollback: true,
        provisionalSegmentId: provisionalMergeSegmentId,
      }),
      pendingEditIntentId: intentId,
    });
  }

  private captureInspectionSeed(
    queueInput: SpatialSkeletonQueueInput,
    captured: CatmaidCapturedFacts,
  ): SpatialSkeletonPreviewInspectionSeed {
    const segments: Array<{
      readonly segment: SpatialSkeletonLogicalSegmentHandle;
      readonly skeleton: CompleteSkeleton;
    }> = [];
    const nodeBindings: Array<
      readonly [SpatialSkeletonLogicalNodeHandle, bigint]
    > = [];
    const segmentBindings: Array<
      readonly [SpatialSkeletonLogicalSegmentHandle, bigint]
    > = [];
    const expectedCacheGenerations = new Map<bigint, number>();
    for (const segmentId of captured.segmentIds) {
      const entry = this.requireQueueInputSegment(queueInput, segmentId);
      const segment = this.segmentHandle(segmentId);
      segments.push({ segment, skeleton: entry.skeleton });
      expectedCacheGenerations.set(segmentId, entry.generation);
      if (
        this.identities.resolveSegmentTarget(segment).state !== "provisional"
      ) {
        segmentBindings.push([segment, segmentId]);
      }
    }
    for (const { handle, nodeId } of captured.nodes.values()) {
      if (this.identities.resolveNodeTarget(handle).state !== "provisional") {
        nodeBindings.push([handle, nodeId]);
      }
    }
    return Object.freeze({
      segments: Object.freeze(segments),
      authoritativeBindings: Object.freeze({
        nodes: Object.freeze(nodeBindings),
        segments: Object.freeze(segmentBindings),
      }),
      expectedCacheGenerations,
    });
  }
}

function getQueueOperation(operation: CatmaidOperation) {
  switch (operation) {
    case "add-node":
    case "insert-node":
      return "addNode";
    case "move-node":
      return "moveNode";
    case "delete-node":
      return "deleteNode";
    case "reroot":
      return "rerootSkeleton";
    case "description":
      return "editDescription";
    case "true-end":
      return "editTrueEnd";
    case "radius":
      return "editRadius";
    case "confidence":
      return "editConfidence";
    case "split":
      return "splitSkeleton";
    case "merge":
      return "mergeSkeletons";
  }
}

type PayloadOf<Operation extends CatmaidOperation> = Extract<
  CatmaidSpatialSkeletonCommandPayload,
  { readonly operation: Operation }
>;

function getCapturedHandle(
  nodes: ReadonlyMap<string, CatmaidCapturedNode>,
  nodeId: bigint,
) {
  for (const node of nodes.values()) {
    if (node.nodeId === nodeId) return node.handle;
  }
  throw new Error(`CATMAID plan did not capture node ${nodeId}.`);
}

function freezePlan(
  operation: CatmaidOperation,
  delta: SpatialSkeletonEditDelta,
  captured: CatmaidCapturedFacts,
): CatmaidEditPlan {
  return Object.freeze({
    operation,
    delta,
    captured: Object.freeze(captured),
  });
}

function getLogicalResources(
  delta: SpatialSkeletonEditDelta,
): readonly SpatialSkeletonIntentResource[] {
  switch (delta.kind) {
    case "add":
    case "move":
    case "delete":
    case "reroot":
    case "node-attributes":
    case "restore-delete":
    case "restore-topology":
      return uniqueResources([delta.segment]);
    case "split":
    case "join-split":
      return uniqueResources([delta.sourceSegment, delta.downstreamSegment]);
    case "merge":
      return uniqueResources([
        delta.firstSegment,
        delta.secondSegment,
        delta.resultSegment,
      ]);
    case "unmerge":
      return uniqueResources([
        delta.firstSegment,
        delta.secondSegment,
        delta.mergedSegment,
      ]);
  }
}

/** Prefers the facts in the last applied inverse over those from planning. */
function refreshCapturedFacts(
  captured: CatmaidCapturedFacts,
  inverse: SpatialSkeletonEditDelta,
): CatmaidCapturedFacts {
  switch (inverse.kind) {
    case "restore-delete":
      return Object.freeze({
        ...captured,
        parent: inverse.deletedNode.parent ?? undefined,
      });
    case "join-split":
      return Object.freeze({ ...captured, parent: inverse.formerParent });
    case "restore-topology":
      return Object.freeze({
        ...captured,
        formerRoot: getFormerRoot(inverse.patches).node,
      });
    default:
      return captured;
  }
}

function requireCapturedNode(captured: CatmaidCapturedFacts) {
  if (captured.node === undefined) {
    throw new Error("CATMAID plan did not capture its edited node.");
  }
  return captured.node;
}

function requireCapturedParent(captured: CatmaidCapturedFacts) {
  if (captured.parent === undefined) {
    throw new Error("CATMAID plan did not capture the edited node's parent.");
  }
  return captured.parent;
}

function requireFormerRoot(captured: CatmaidCapturedFacts) {
  if (captured.formerRoot === undefined) {
    throw new Error("CATMAID plan did not capture the former root.");
  }
  return captured.formerRoot;
}

/** Without a node, the position that the edit asks for. */
function requireCapturedPosition(
  captured: CatmaidCapturedFacts,
  node: SpatialSkeletonLogicalNodeHandle | undefined,
) {
  const position =
    node === undefined
      ? captured.position
      : captured.nodes.get(node.logicalId)?.position;
  if (position === undefined) {
    throw new Error("CATMAID plan did not capture the node position.");
  }
  return position;
}
