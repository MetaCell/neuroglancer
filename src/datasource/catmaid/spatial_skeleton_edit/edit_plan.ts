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
 * @file Defines the CATMAID plan of one edit and derives its server steps.
 */

import type { CatmaidSpatialSkeletonCommandPayload } from "#src/datasource/catmaid/spatial_skeleton_edit/command_payloads.js";
import type { SkeletonVector } from "#src/skeleton/api.js";
import type {
  SpatialSkeletonEditNodeAttributes,
  SpatialSkeletonEditDelta,
  SpatialSkeletonIdentityService,
  SpatialSkeletonLogicalNodeHandle,
} from "#src/skeleton/edit_queue/api.js";

export type DeltaOf<Kind extends SpatialSkeletonEditDelta["kind"]> = Extract<
  SpatialSkeletonEditDelta,
  { readonly kind: Kind }
>;

export type CatmaidOperation =
  CatmaidSpatialSkeletonCommandPayload["operation"];

export interface CatmaidCapturedNode {
  readonly handle: SpatialSkeletonLogicalNodeHandle;
  readonly nodeId: bigint;
  readonly position: SkeletonVector;
}

export interface CatmaidCapturedFacts {
  readonly segmentIds: readonly bigint[];
  /** Existing nodes the edit names, keyed by logical id, as they were before it. */
  readonly nodes: ReadonlyMap<string, CatmaidCapturedNode>;
  /** The node the user picked, or for an add the new node. */
  readonly node?: SpatialSkeletonLogicalNodeHandle;
  /** Parent of the added, deleted or split node, absent for a one-node skeleton. */
  readonly parent?: SpatialSkeletonLogicalNodeHandle;
  readonly formerRoot?: SpatialSkeletonLogicalNodeHandle;
  /** The position that an add or a move asks for. */
  readonly position?: SkeletonVector;
  /** CATMAID's description request also sets the true-end flag. */
  readonly isTrueEnd?: boolean;
}

export interface CatmaidEditPlan {
  readonly operation: CatmaidOperation;
  readonly delta: SpatialSkeletonEditDelta;
  readonly captured: CatmaidCapturedFacts;
}

export type CatmaidAttributeStepKind =
  | "description"
  | "true-end"
  | "radius"
  | "confidence";

export type CatmaidEditPlanStep =
  | {
      readonly kind: "add-node";
      readonly delta: DeltaOf<"add" | "restore-delete">;
    }
  | { readonly kind: "insert-node"; readonly delta: DeltaOf<"restore-delete"> }
  | { readonly kind: "delete-node"; readonly delta: DeltaOf<"delete"> }
  | { readonly kind: "move-node"; readonly delta: DeltaOf<"move"> }
  | {
      readonly kind: CatmaidAttributeStepKind;
      readonly delta: DeltaOf<"node-attributes" | "restore-delete">;
    }
  | { readonly kind: "reroot"; readonly node: SpatialSkeletonLogicalNodeHandle }
  | {
      readonly kind: "restore-confidence";
      readonly node: SpatialSkeletonLogicalNodeHandle;
      readonly confidence: number;
    }
  | { readonly kind: "split"; readonly delta: DeltaOf<"split" | "unmerge"> }
  | { readonly kind: "merge"; readonly delta: DeltaOf<"merge" | "join-split"> };

export function requirePositiveId(value: bigint | undefined, label: string) {
  if (value === undefined || value <= 0n) {
    throw new Error(`CATMAID ${label} has no authoritative physical id.`);
  }
  return value;
}

export function resolveCurrentNodeId(
  identities: SpatialSkeletonIdentityService,
  nodeId: bigint,
) {
  return (
    identities.resolveNode(identities.getOrCreateNodeHandle(nodeId)) ?? nodeId
  );
}

export function resolveCurrentSegmentId(
  identities: SpatialSkeletonIdentityService,
  segmentId: bigint,
) {
  return (
    identities.resolveSegment(identities.getOrCreateSegmentHandle(segmentId)) ??
    segmentId
  );
}

export function getAttributeChanges(
  delta: DeltaOf<"node-attributes" | "restore-delete">,
): SpatialSkeletonEditNodeAttributes {
  return delta.kind === "node-attributes"
    ? delta.changes
    : delta.deletedNode.attributes;
}

export function getFormerRoot(patches: DeltaOf<"restore-topology">["patches"]) {
  const root = patches.find(({ parent }) => parent === null);
  if (root === undefined) {
    throw new Error("CATMAID topology inverse lost its root.");
  }
  return root;
}

function getAttributeStepKind(
  changes: SpatialSkeletonEditNodeAttributes,
): CatmaidAttributeStepKind {
  if ("description" in changes) return "description";
  if ("isTrueEnd" in changes) return "true-end";
  if ("radius" in changes) return "radius";
  if ("confidence" in changes) return "confidence";
  throw new Error("CATMAID attribute edit changes no attribute.");
}

function getRestoreSteps(delta: DeltaOf<"restore-delete">) {
  const { attributes } = delta.deletedNode;
  const steps: CatmaidEditPlanStep[] = [
    { kind: delta.children.length === 0 ? "add-node" : "insert-node", delta },
  ];
  if (attributes.description !== undefined) {
    steps.push({ kind: "description", delta });
  } else if (attributes.isTrueEnd === true) {
    steps.push({ kind: "true-end", delta });
  }
  if (attributes.radius !== undefined) steps.push({ kind: "radius", delta });
  if (attributes.confidence !== undefined) {
    steps.push({ kind: "confidence", delta });
  }
  return steps;
}

/** CATMAID resets a newly rerooted root to full confidence. */
function getRestoreRootSteps(
  root: DeltaOf<"restore-topology">["patches"][number],
): CatmaidEditPlanStep[] {
  const steps: CatmaidEditPlanStep[] = [{ kind: "reroot", node: root.node }];
  if (root.confidence !== undefined && root.confidence !== 100) {
    steps.push({
      kind: "restore-confidence",
      node: root.node,
      confidence: root.confidence,
    });
  }
  return steps;
}

export function makeSteps(
  plan: CatmaidEditPlan,
): readonly CatmaidEditPlanStep[] {
  const { delta } = plan;
  switch (delta.kind) {
    case "add":
      return [{ kind: "add-node", delta }];
    case "restore-delete":
      return plan.operation === "insert-node"
        ? [{ kind: "insert-node", delta }]
        : getRestoreSteps(delta);
    case "delete":
      return [{ kind: "delete-node", delta }];
    case "move":
      return [{ kind: "move-node", delta }];
    case "node-attributes":
      return [{ kind: getAttributeStepKind(delta.changes), delta }];
    case "reroot":
      return [{ kind: "reroot", node: delta.node }];
    case "restore-topology":
      return getRestoreRootSteps(getFormerRoot(delta.patches));
    case "split":
      return [{ kind: "split", delta }];
    case "join-split":
    case "merge":
      return [{ kind: "merge", delta }];
    case "unmerge": {
      const root = getFormerRoot(delta.formerSecondTopology);
      return [
        { kind: "split", delta },
        ...(root.node.logicalId === delta.secondNode.logicalId
          ? []
          : getRestoreRootSteps(root)),
      ];
    }
  }
}
