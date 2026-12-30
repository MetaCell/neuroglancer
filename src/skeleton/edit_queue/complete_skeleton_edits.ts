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
 * @file Applies one delta to a set of complete skeletons and returns the new
 * set with the inverse delta that undoes it.
 */

import type { SkeletonVector, SkeletonNode } from "#src/skeleton/api.js";
import type {
  CompleteSkeletonNodeChanges,
  CompleteSkeletonNodePatch,
  CompleteSkeleton,
} from "#src/skeleton/edit_queue/complete_skeleton.js";
import {
  createCompleteSkeleton,
  mergeCompleteSkeletons,
  patchCompleteSkeleton,
  splitCompleteSkeleton,
  remapCompleteSkeleton,
} from "#src/skeleton/edit_queue/complete_skeleton.js";
import type {
  SpatialSkeletonLogicalIdMap,
  SpatialSkeletonLogicalNodeHandle,
  SpatialSkeletonLogicalSegmentHandle,
} from "#src/skeleton/edit_queue/logical_id_map.js";
import { getSpatialSkeletonLogicalResourceKey } from "#src/skeleton/edit_queue/logical_id_map.js";
import {
  getSkeletonNodeConfidence,
  getSkeletonNodeRadius,
  isSkeletonNodeTrueEnd,
  setSkeletonNodeAttributes,
} from "#src/skeleton/node_attributes.js";

export function materializeCompleteSkeletonSet(
  workspace: CompleteSkeletonSet,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const result = new Map<
    bigint,
    {
      readonly segment: SpatialSkeletonLogicalSegmentHandle;
      readonly skeleton: CompleteSkeleton;
    }
  >();
  for (const entry of workspace.segments) {
    const segmentId = idMap.resolveSegment(entry.segment);
    if (segmentId === undefined || segmentId === 0n) {
      throw new SpatialSkeletonEditValidationError(
        `Logical segment ${entry.segment.logicalId} requires a nonzero id for publication.`,
      );
    }
    if (result.has(segmentId)) {
      throw new SpatialSkeletonEditValidationError(
        `Physical segment ${segmentId} has multiple active logical owners.`,
      );
    }
    result.set(segmentId, entry);
  }
  return result;
}

export function ownsPhysicalSpatialSkeletonSegment(
  workspace: CompleteSkeletonSet,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
  segmentId: bigint,
) {
  return workspace.segments.some(
    ({ segment }) => idMap.resolveSegment(segment) === segmentId,
  );
}

export function remapCompleteSkeletonSet(
  workspace: CompleteSkeletonSet,
  nodeIds: ReadonlyMap<bigint, bigint>,
  segmentIds: ReadonlyMap<bigint, bigint>,
) {
  if (nodeIds.size === 0 && segmentIds.size === 0) return workspace;
  let changed = false;
  const segments = workspace.segments.map((entry) => {
    const skeleton = remapCompleteSkeleton(entry.skeleton, {
      nodeIds,
      segmentIds,
    });
    if (skeleton === entry.skeleton) return entry;
    changed = true;
    return { segment: entry.segment, skeleton };
  });
  return changed ? new CompleteSkeletonSet(segments) : workspace;
}

export interface SpatialSkeletonEditNodeAttributes {
  readonly radius?: number;
  readonly confidence?: number;
  readonly description?: string;
  readonly isTrueEnd?: boolean;
}

export interface SpatialSkeletonEditAddDelta {
  readonly kind: "add";
  readonly segment: SpatialSkeletonLogicalSegmentHandle;
  readonly node: SpatialSkeletonLogicalNodeHandle;
  readonly parent?: SpatialSkeletonLogicalNodeHandle;
  readonly position: SkeletonVector;
  readonly attributes?: SpatialSkeletonEditNodeAttributes;
}

export interface SpatialSkeletonEditMoveDelta {
  readonly kind: "move";
  readonly segment: SpatialSkeletonLogicalSegmentHandle;
  readonly node: SpatialSkeletonLogicalNodeHandle;
  readonly position: SkeletonVector;
}

export interface SpatialSkeletonEditDeleteDelta {
  readonly kind: "delete";
  readonly segment: SpatialSkeletonLogicalSegmentHandle;
  readonly node: SpatialSkeletonLogicalNodeHandle;
}

export interface SpatialSkeletonEditRerootDelta {
  readonly kind: "reroot";
  readonly segment: SpatialSkeletonLogicalSegmentHandle;
  readonly node: SpatialSkeletonLogicalNodeHandle;
}

export type SpatialSkeletonEditAttributeChanges = Readonly<
  Partial<SpatialSkeletonEditNodeAttributes>
>;

export interface SpatialSkeletonEditNodeAttributesDelta {
  readonly kind: "node-attributes";
  readonly segment: SpatialSkeletonLogicalSegmentHandle;
  readonly node: SpatialSkeletonLogicalNodeHandle;
  readonly changes: SpatialSkeletonEditAttributeChanges;
}

export interface SpatialSkeletonEditSplitDelta {
  readonly kind: "split";
  /** The side that keeps all ancestors of `node`. */
  readonly sourceSegment: SpatialSkeletonLogicalSegmentHandle;
  /** The new side containing `node` and all of its descendants. */
  readonly downstreamSegment: SpatialSkeletonLogicalSegmentHandle;
  readonly node: SpatialSkeletonLogicalNodeHandle;
}

export interface SpatialSkeletonEditMergeDelta {
  readonly kind: "merge";
  readonly firstSegment: SpatialSkeletonLogicalSegmentHandle;
  readonly secondSegment: SpatialSkeletonLogicalSegmentHandle;
  readonly resultSegment: SpatialSkeletonLogicalSegmentHandle;
  /** The attachment point in the first skeleton. */
  readonly firstNode: SpatialSkeletonLogicalNodeHandle;
  /** The second skeleton is rerooted here and attached to `firstNode`. */
  readonly secondNode: SpatialSkeletonLogicalNodeHandle;
}

interface SpatialSkeletonEditRestoredNode {
  readonly node: SpatialSkeletonLogicalNodeHandle;
  readonly parent: SpatialSkeletonLogicalNodeHandle | null;
  readonly position: SkeletonVector;
  readonly attributes: SpatialSkeletonEditNodeAttributes;
}

interface SpatialSkeletonEditRestoreDeleteDelta {
  readonly kind: "restore-delete";
  readonly segment: SpatialSkeletonLogicalSegmentHandle;
  readonly deletedNode: SpatialSkeletonEditRestoredNode;
  readonly children: readonly SpatialSkeletonLogicalNodeHandle[];
}

interface SpatialSkeletonEditTopologyPatch {
  readonly node: SpatialSkeletonLogicalNodeHandle;
  readonly parent: SpatialSkeletonLogicalNodeHandle | null;
  readonly confidence: number | undefined;
}

interface SpatialSkeletonEditRestoreTopologyDelta {
  readonly kind: "restore-topology";
  readonly segment: SpatialSkeletonLogicalSegmentHandle;
  readonly patches: readonly SpatialSkeletonEditTopologyPatch[];
}

interface SpatialSkeletonEditJoinSplitDelta {
  readonly kind: "join-split";
  readonly sourceSegment: SpatialSkeletonLogicalSegmentHandle;
  readonly downstreamSegment: SpatialSkeletonLogicalSegmentHandle;
  readonly resultSegment: SpatialSkeletonLogicalSegmentHandle;
  readonly node: SpatialSkeletonLogicalNodeHandle;
  readonly formerParent: SpatialSkeletonLogicalNodeHandle;
}

interface SpatialSkeletonEditUnmergeDelta {
  readonly kind: "unmerge";
  readonly mergedSegment: SpatialSkeletonLogicalSegmentHandle;
  readonly firstSegment: SpatialSkeletonLogicalSegmentHandle;
  readonly secondSegment: SpatialSkeletonLogicalSegmentHandle;
  readonly firstNode: SpatialSkeletonLogicalNodeHandle;
  readonly secondNode: SpatialSkeletonLogicalNodeHandle;
  /** Pre-merge parents and confidences along the reroot path only. */
  readonly formerSecondTopology: readonly SpatialSkeletonEditTopologyPatch[];
}

export type SpatialSkeletonEditForwardDelta =
  | SpatialSkeletonEditAddDelta
  | SpatialSkeletonEditMoveDelta
  | SpatialSkeletonEditDeleteDelta
  | SpatialSkeletonEditRerootDelta
  | SpatialSkeletonEditNodeAttributesDelta
  | SpatialSkeletonEditSplitDelta
  | SpatialSkeletonEditMergeDelta;

/** Inverse variants hold only what restores topology, never a skeleton copy. */
export type SpatialSkeletonEditDelta =
  | SpatialSkeletonEditForwardDelta
  | SpatialSkeletonEditRestoreDeleteDelta
  | SpatialSkeletonEditRestoreTopologyDelta
  | SpatialSkeletonEditJoinSplitDelta
  | SpatialSkeletonEditUnmergeDelta;

export interface CompleteSkeletonSetEntry {
  readonly segment: SpatialSkeletonLogicalSegmentHandle;
  readonly skeleton: CompleteSkeleton;
}

export interface SpatialSkeletonEditSegmentChange {
  readonly segment: SpatialSkeletonLogicalSegmentHandle;
  readonly skeleton: CompleteSkeleton | undefined;
}

export interface SpatialSkeletonEditApplyResult {
  readonly edit: CompleteSkeletonSet;
  readonly inverseDelta: SpatialSkeletonEditDelta;
}

function segmentKey(segment: SpatialSkeletonLogicalSegmentHandle) {
  return getSpatialSkeletonLogicalResourceKey(segment);
}

function handlesEqual(
  a: SpatialSkeletonLogicalNodeHandle | SpatialSkeletonLogicalSegmentHandle,
  b: SpatialSkeletonLogicalNodeHandle | SpatialSkeletonLogicalSegmentHandle,
) {
  return a.kind === b.kind && a.logicalId === b.logicalId;
}

function requireNodeId(
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
  handle: SpatialSkeletonLogicalNodeHandle,
) {
  const nodeId = idMap.resolveNode(handle);
  if (nodeId === undefined) {
    throw new SpatialSkeletonEditValidationError(
      `Logical node ${handle.logicalId} has no physical id.`,
    );
  }
  return nodeId;
}

function requireSegmentId(
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
  handle: SpatialSkeletonLogicalSegmentHandle,
) {
  const segmentId = idMap.resolveSegment(handle);
  if (segmentId === undefined) {
    throw new SpatialSkeletonEditValidationError(
      `Logical segment ${handle.logicalId} has no physical id.`,
    );
  }
  return segmentId;
}

function requireNodeHandle(
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
  nodeId: bigint,
  context: string,
) {
  const handles = idMap.findNodes(nodeId);
  if (handles.length !== 1) {
    throw new SpatialSkeletonEditValidationError(
      `${context} node ${nodeId} must have exactly one logical handle; found ${handles.length}.`,
    );
  }
  return handles[0];
}

function cloneVector(value: SkeletonVector) {
  const result = Array.from(value);
  if (
    result.length === 0 ||
    result.some((component) => !Number.isFinite(component))
  ) {
    throw new SpatialSkeletonEditValidationError(
      "A skeleton node position must contain finite coordinates.",
    );
  }
  return Object.freeze(result);
}

function cloneAttributes(
  attributes: SpatialSkeletonEditNodeAttributes | undefined,
): SpatialSkeletonEditNodeAttributes {
  if (attributes === undefined) return Object.freeze({});
  const result: {
    radius?: number;
    confidence?: number;
    description?: string;
    isTrueEnd?: boolean;
  } = {};
  if (Object.hasOwn(attributes, "radius")) result.radius = attributes.radius;
  if (Object.hasOwn(attributes, "confidence")) {
    result.confidence = attributes.confidence;
  }
  if (Object.hasOwn(attributes, "description")) {
    result.description = attributes.description;
  }
  if (Object.hasOwn(attributes, "isTrueEnd")) {
    result.isTrueEnd = attributes.isTrueEnd;
  }
  return Object.freeze(result);
}

function nodeAttributes(node: SkeletonNode): SpatialSkeletonEditNodeAttributes {
  return cloneAttributes({
    radius: getSkeletonNodeRadius(node),
    confidence: getSkeletonNodeConfidence(node),
    description: node.description,
    isTrueEnd: isSkeletonNodeTrueEnd(node),
  });
}

function withConfidence(
  node: SkeletonNode,
  confidence: number | undefined,
): CompleteSkeletonNodeChanges {
  return {
    attributes: setSkeletonNodeAttributes(node.attributes, { confidence }),
  };
}

export function getSkeletonNodeChanges(
  node: SkeletonNode | undefined,
  changes: SpatialSkeletonEditAttributeChanges,
): CompleteSkeletonNodeChanges {
  const { description, ...attributeChanges } = changes;
  return {
    ...(Object.hasOwn(changes, "description") ? { description } : {}),
    ...(Object.keys(attributeChanges).length === 0
      ? {}
      : {
          attributes: setSkeletonNodeAttributes(
            node?.attributes,
            attributeChanges,
          ),
        }),
  };
}

function validateAttributeValues(changes: SpatialSkeletonEditAttributeChanges) {
  if (
    Object.hasOwn(changes, "radius") &&
    changes.radius !== undefined &&
    !Number.isFinite(changes.radius)
  ) {
    throw new SpatialSkeletonEditValidationError(
      "Skeleton node radius must be finite.",
    );
  }
  if (
    Object.hasOwn(changes, "confidence") &&
    changes.confidence !== undefined &&
    (!Number.isFinite(changes.confidence) ||
      changes.confidence < 0 ||
      changes.confidence > 100)
  ) {
    throw new SpatialSkeletonEditValidationError(
      "Skeleton node confidence must be between 0 and 100.",
    );
  }
  if (
    Object.hasOwn(changes, "description") &&
    changes.description !== undefined &&
    typeof changes.description !== "string"
  ) {
    throw new SpatialSkeletonEditValidationError(
      "Skeleton node description must be a string or undefined.",
    );
  }
  if (
    Object.hasOwn(changes, "isTrueEnd") &&
    changes.isTrueEnd !== undefined &&
    typeof changes.isTrueEnd !== "boolean"
  ) {
    throw new SpatialSkeletonEditValidationError(
      "Skeleton node true-end state must be boolean or undefined.",
    );
  }
}

export class SpatialSkeletonEditValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SpatialSkeletonEditValidationError";
  }
}

/** Immutable map from logical segment to complete skeleton. */
export class CompleteSkeletonSet {
  private readonly entryBySegmentKey: ReadonlyMap<
    string,
    CompleteSkeletonSetEntry
  >;
  readonly segments: readonly CompleteSkeletonSetEntry[];

  constructor(segments: readonly CompleteSkeletonSetEntry[]) {
    const entryBySegmentKey = new Map<string, CompleteSkeletonSetEntry>();
    for (const { segment, skeleton } of segments) {
      const key = segmentKey(segment);
      if (entryBySegmentKey.has(key)) {
        throw new SpatialSkeletonEditValidationError(
          `Preview contains duplicate logical segment ${segment.logicalId}.`,
        );
      }
      entryBySegmentKey.set(key, Object.freeze({ segment, skeleton }));
    }
    this.entryBySegmentKey = entryBySegmentKey;
    this.segments = Object.freeze([...entryBySegmentKey.values()]);
  }

  getSegment(segment: SpatialSkeletonLogicalSegmentHandle) {
    return this.entryBySegmentKey.get(segmentKey(segment));
  }

  /** Falls back to the one entry whose segment has the same physical id. */
  resolveSegment(
    segment: SpatialSkeletonLogicalSegmentHandle,
    idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
  ) {
    const direct = this.getSegment(segment);
    if (direct !== undefined) return direct;
    const segmentId = requireSegmentId(idMap, segment);
    let result: CompleteSkeletonSetEntry | undefined;
    for (const entry of this.entryBySegmentKey.values()) {
      if (idMap.resolveSegment(entry.segment) !== segmentId) continue;
      if (result !== undefined) {
        throw new SpatialSkeletonEditValidationError(
          `Physical segment ${segmentId} has multiple preview owners.`,
        );
      }
      result = entry;
    }
    return result;
  }

  withChanges(
    changes: readonly SpatialSkeletonEditSegmentChange[],
  ): CompleteSkeletonSet {
    const next = new Map(this.entryBySegmentKey);
    for (const change of changes) {
      const key = segmentKey(change.segment);
      if (change.skeleton === undefined) {
        next.delete(key);
      } else {
        next.set(
          key,
          Object.freeze({ segment: change.segment, skeleton: change.skeleton }),
        );
      }
    }
    return new CompleteSkeletonSet([...next.values()]);
  }
}

function requireSegmentEntry(
  edit: CompleteSkeletonSet,
  segment: SpatialSkeletonLogicalSegmentHandle,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const entry = edit.resolveSegment(segment, idMap);
  if (entry === undefined) {
    throw new SpatialSkeletonEditValidationError(
      `Logical segment ${segment.logicalId} is not present in the preview.`,
    );
  }
  return entry;
}

function requireNode(
  skeleton: CompleteSkeleton,
  handle: SpatialSkeletonLogicalNodeHandle,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const nodeId = requireNodeId(idMap, handle);
  const node = skeleton.getNode(nodeId);
  if (node === undefined) {
    throw new SpatialSkeletonEditValidationError(
      `Logical node ${handle.logicalId} (${nodeId}) is not present in the expected segment.`,
    );
  }
  return node;
}

function getChildren(skeleton: CompleteSkeleton, parentNodeId: bigint) {
  const result: SkeletonNode[] = [];
  skeleton.forEachNode((node) => {
    if (node.parentNodeId === parentNodeId) result.push(node);
  });
  return result;
}

function getPathToRoot(skeleton: CompleteSkeleton, startNodeId: bigint) {
  const result: SkeletonNode[] = [];
  const seen = new Set<bigint>();
  let node = skeleton.getNode(startNodeId);
  while (node !== undefined) {
    if (seen.has(node.nodeId)) {
      throw new SpatialSkeletonEditValidationError(
        "A skeleton preview contains a cycle.",
      );
    }
    seen.add(node.nodeId);
    result.push(node);
    if (node.parentNodeId === undefined) break;
    node = skeleton.getNode(node.parentNodeId);
    if (node === undefined) {
      throw new SpatialSkeletonEditValidationError(
        "A skeleton preview contains a node whose parent is missing.",
      );
    }
  }
  return result;
}

function getSubtreeNodeIds(skeleton: CompleteSkeleton, rootNodeId: bigint) {
  if (skeleton.getNode(rootNodeId) === undefined) {
    throw new SpatialSkeletonEditValidationError(
      `Cannot collect a subtree rooted at missing node ${rootNodeId}.`,
    );
  }
  const childrenByParent = new Map<bigint, bigint[]>();
  skeleton.forEachNode((node) => {
    if (node.parentNodeId === undefined) return;
    let children = childrenByParent.get(node.parentNodeId);
    if (children === undefined) {
      children = [];
      childrenByParent.set(node.parentNodeId, children);
    }
    children.push(node.nodeId);
  });
  const result = new Set<bigint>();
  const pending = [rootNodeId];
  while (pending.length !== 0) {
    const nodeId = pending.pop()!;
    if (result.has(nodeId)) {
      throw new SpatialSkeletonEditValidationError(
        "A skeleton preview contains a topology cycle.",
      );
    }
    result.add(nodeId);
    pending.push(...(childrenByParent.get(nodeId) ?? []));
  }
  return result;
}

function rerootSkeleton(skeleton: CompleteSkeleton, targetNodeId: bigint) {
  const target = skeleton.getNode(targetNodeId);
  if (target === undefined) {
    throw new SpatialSkeletonEditValidationError(
      `Cannot reroot at missing node ${targetNodeId}.`,
    );
  }
  if (isSkeletonNodeTrueEnd(target)) {
    throw new SpatialSkeletonEditValidationError(
      "Cannot set a true end node as root. Clear the true end state first.",
    );
  }
  const path = getPathToRoot(skeleton, targetNodeId);
  // Matches the source, which keeps the confidence of an already-root node.
  if (path.length === 1) return { skeleton, path };
  const patches: CompleteSkeletonNodePatch[] = [];
  let downstreamConfidence = getSkeletonNodeConfidence(path[0]);
  patches.push({
    kind: "update",
    nodeId: path[0].nodeId,
    changes: { parentNodeId: undefined, ...withConfidence(path[0], 100) },
  });
  for (let index = 1; index < path.length; ++index) {
    const node = path[index];
    const previousConfidence = getSkeletonNodeConfidence(node);
    patches.push({
      kind: "update",
      nodeId: node.nodeId,
      changes: {
        parentNodeId: path[index - 1].nodeId,
        ...withConfidence(node, downstreamConfidence ?? previousConfidence),
      },
    });
    downstreamConfidence = previousConfidence;
  }
  return { skeleton: patchCompleteSkeleton(skeleton, patches), path };
}

function uniqueHandles<
  T extends
    | SpatialSkeletonLogicalNodeHandle
    | SpatialSkeletonLogicalSegmentHandle,
>(handles: Iterable<T>) {
  const byKey = new Map<string, T>();
  for (const handle of handles) {
    byKey.set(getSpatialSkeletonLogicalResourceKey(handle), handle);
  }
  return Object.freeze([...byKey.values()]);
}

function applyChanges(
  edit: CompleteSkeletonSet,
  inverseDelta: SpatialSkeletonEditDelta,
  segmentChanges: readonly SpatialSkeletonEditSegmentChange[],
): SpatialSkeletonEditApplyResult {
  return Object.freeze({
    edit: edit.withChanges(segmentChanges),
    inverseDelta,
  });
}

function applyAdd(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditAddDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const nodeId = requireNodeId(idMap, delta.node);
  const segmentId = requireSegmentId(idMap, delta.segment);
  const existingEntry = edit.resolveSegment(delta.segment, idMap);
  let parentNodeId: bigint | undefined;
  if (delta.parent === undefined) {
    if (existingEntry !== undefined) {
      throw new SpatialSkeletonEditValidationError(
        "Cannot add a second root to an existing skeleton.",
      );
    }
  } else {
    if (existingEntry === undefined) {
      throw new SpatialSkeletonEditValidationError(
        "Cannot add a child to a missing skeleton.",
      );
    }
    const parent = requireNode(existingEntry.skeleton, delta.parent, idMap);
    if (isSkeletonNodeTrueEnd(parent)) {
      throw new SpatialSkeletonEditValidationError(
        "Cannot add a child under a true end node. Clear the true end state first.",
      );
    }
    parentNodeId = parent.nodeId;
  }
  if (
    edit.segments.some(({ skeleton }) => skeleton.getNode(nodeId) !== undefined)
  ) {
    throw new SpatialSkeletonEditValidationError(
      `Cannot add duplicate node ${nodeId}.`,
    );
  }
  const attributes = cloneAttributes(delta.attributes);
  validateAttributeValues(attributes);
  if (attributes.isTrueEnd === true && parentNodeId === undefined) {
    throw new SpatialSkeletonEditValidationError(
      "Cannot create a true end root node.",
    );
  }
  const node: SkeletonNode = {
    nodeId,
    segmentId,
    parentNodeId,
    position: cloneVector(delta.position),
    ...getSkeletonNodeChanges(undefined, attributes),
  };
  const skeleton =
    existingEntry === undefined
      ? createCompleteSkeleton([node])
      : patchCompleteSkeleton(existingEntry.skeleton, [
          { kind: "insert", node },
        ]);
  const segmentChanges: SpatialSkeletonEditSegmentChange[] = [
    ...(existingEntry !== undefined &&
    !handlesEqual(existingEntry.segment, delta.segment)
      ? [{ segment: existingEntry.segment, skeleton: undefined }]
      : []),
    { segment: delta.segment, skeleton },
  ];
  return applyChanges(
    edit,
    { kind: "delete", segment: delta.segment, node: delta.node },
    segmentChanges,
  );
}

function applyMove(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditMoveDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const position = cloneVector(delta.position);
  const entry = requireSegmentEntry(edit, delta.segment, idMap);
  const node = requireNode(entry.skeleton, delta.node, idMap);
  const skeleton = patchCompleteSkeleton(entry.skeleton, [
    {
      kind: "update",
      nodeId: node.nodeId,
      changes: { position },
    },
  ]);
  const segmentChanges = [
    { segment: entry.segment, skeleton },
  ] satisfies readonly SpatialSkeletonEditSegmentChange[];
  return applyChanges(
    edit,
    {
      kind: "move",
      segment: entry.segment,
      node: delta.node,
      position: cloneVector(node.position),
    },
    segmentChanges,
  );
}

function applyDelete(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditDeleteDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const entry = requireSegmentEntry(edit, delta.segment, idMap);
  const node = requireNode(entry.skeleton, delta.node, idMap);
  const children = getChildren(entry.skeleton, node.nodeId);
  if (node.parentNodeId === undefined && children.length !== 0) {
    throw new SpatialSkeletonEditValidationError(
      "Deleting a root node with children is blocked. Reroot the skeleton before deleting it.",
    );
  }
  const parentHandle =
    node.parentNodeId === undefined
      ? null
      : requireNodeHandle(idMap, node.parentNodeId, "Deleted parent");
  const childHandles = children.map((child) =>
    requireNodeHandle(idMap, child.nodeId, "Deleted child"),
  );
  const patches: CompleteSkeletonNodePatch[] = [
    ...children.map((child): CompleteSkeletonNodePatch => ({
      kind: "update",
      nodeId: child.nodeId,
      changes: { parentNodeId: node.parentNodeId },
    })),
    { kind: "delete", nodeId: node.nodeId },
  ];
  const removesSegment = entry.skeleton.nodeCount === 1;
  const skeleton = removesSegment
    ? undefined
    : patchCompleteSkeleton(entry.skeleton, patches);
  const segmentChanges = [
    { segment: entry.segment, skeleton },
  ] satisfies readonly SpatialSkeletonEditSegmentChange[];
  return applyChanges(
    edit,
    {
      kind: "restore-delete",
      segment: entry.segment,
      deletedNode: {
        node: delta.node,
        parent: parentHandle,
        position: cloneVector(node.position),
        attributes: nodeAttributes(node),
      },
      children: childHandles,
    },
    segmentChanges,
  );
}

function applyNodeAttributes(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditNodeAttributesDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const entry = requireSegmentEntry(edit, delta.segment, idMap);
  const node = requireNode(entry.skeleton, delta.node, idMap);
  validateAttributeValues(delta.changes);
  if (Object.keys(delta.changes).length === 0) {
    throw new SpatialSkeletonEditValidationError(
      "A node-attributes delta must change at least one attribute.",
    );
  }
  if (delta.changes.isTrueEnd === true) {
    if (node.parentNodeId === undefined) {
      throw new SpatialSkeletonEditValidationError(
        "Cannot set the root node as a true end.",
      );
    }
    if (getChildren(entry.skeleton, node.nodeId).length !== 0) {
      throw new SpatialSkeletonEditValidationError(
        "Only leaf nodes can be marked as true ends.",
      );
    }
  }
  const current = nodeAttributes(node);
  const before: {
    radius?: number;
    confidence?: number;
    description?: string;
    isTrueEnd?: boolean;
  } = {};
  for (const key of Object.keys(
    delta.changes,
  ) as (keyof SpatialSkeletonEditNodeAttributes)[]) {
    Object.assign(before, { [key]: current[key] });
  }
  const changes = getSkeletonNodeChanges(node, delta.changes);
  const skeleton = patchCompleteSkeleton(entry.skeleton, [
    { kind: "update", nodeId: node.nodeId, changes },
  ]);
  const segmentChanges = [
    { segment: entry.segment, skeleton },
  ] satisfies readonly SpatialSkeletonEditSegmentChange[];
  return applyChanges(
    edit,
    {
      kind: "node-attributes",
      segment: entry.segment,
      node: delta.node,
      changes: Object.freeze(before),
    },
    segmentChanges,
  );
}

function topologyPatchesFromNodes(
  nodes: readonly SkeletonNode[],
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
): readonly SpatialSkeletonEditTopologyPatch[] {
  return Object.freeze(
    nodes.map((node) => ({
      node: requireNodeHandle(idMap, node.nodeId, "Topology path"),
      parent:
        node.parentNodeId === undefined
          ? null
          : requireNodeHandle(idMap, node.parentNodeId, "Topology parent"),
      confidence: getSkeletonNodeConfidence(node),
    })),
  );
}

function applyReroot(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditRerootDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const entry = requireSegmentEntry(edit, delta.segment, idMap);
  const node = requireNode(entry.skeleton, delta.node, idMap);
  const { skeleton, path } = rerootSkeleton(entry.skeleton, node.nodeId);
  const segmentChanges = [
    { segment: entry.segment, skeleton },
  ] satisfies readonly SpatialSkeletonEditSegmentChange[];
  return applyChanges(
    edit,
    {
      kind: "restore-topology",
      segment: entry.segment,
      patches: topologyPatchesFromNodes(path, idMap),
    },
    segmentChanges,
  );
}

function withSegmentId(
  skeleton: CompleteSkeleton,
  segmentId: bigint,
  overrides: readonly {
    nodeId: bigint;
    changes: CompleteSkeletonNodeChanges;
  }[] = [],
) {
  return mergeCompleteSkeletons([{ skeleton, segmentId }], {
    overrides,
  });
}

function applySplit(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditSplitDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  if (handlesEqual(delta.sourceSegment, delta.downstreamSegment)) {
    throw new SpatialSkeletonEditValidationError(
      "A split requires distinct source and downstream logical segments.",
    );
  }
  const entry = requireSegmentEntry(edit, delta.sourceSegment, idMap);
  if (edit.resolveSegment(delta.downstreamSegment, idMap) !== undefined) {
    throw new SpatialSkeletonEditValidationError(
      `Split result segment ${delta.downstreamSegment.logicalId} already exists.`,
    );
  }
  const node = requireNode(entry.skeleton, delta.node, idMap);
  if (node.parentNodeId === undefined) {
    throw new SpatialSkeletonEditValidationError(
      "Cannot split at the root node.",
    );
  }
  if (isSkeletonNodeTrueEnd(node)) {
    throw new SpatialSkeletonEditValidationError(
      "Cannot split at a true end node because it would become a true end root.",
    );
  }
  const formerParent = requireNodeHandle(
    idMap,
    node.parentNodeId,
    "Split parent",
  );
  const downstreamNodeIds = getSubtreeNodeIds(entry.skeleton, node.nodeId);
  const views = splitCompleteSkeleton(entry.skeleton, downstreamNodeIds);
  const sourceSegmentId = requireSegmentId(idMap, delta.sourceSegment);
  const downstreamSegmentId = requireSegmentId(idMap, delta.downstreamSegment);
  const sourceSkeleton = withSegmentId(views.remainder, sourceSegmentId);
  const downstreamSkeleton = withSegmentId(
    views.selected,
    downstreamSegmentId,
    [{ nodeId: node.nodeId, changes: { parentNodeId: undefined } }],
  );
  const segmentChanges: SpatialSkeletonEditSegmentChange[] = [
    ...(handlesEqual(entry.segment, delta.sourceSegment)
      ? []
      : [{ segment: entry.segment, skeleton: undefined }]),
    { segment: delta.sourceSegment, skeleton: sourceSkeleton },
    { segment: delta.downstreamSegment, skeleton: downstreamSkeleton },
  ];
  return applyChanges(
    edit,
    {
      kind: "join-split",
      sourceSegment: delta.sourceSegment,
      downstreamSegment: delta.downstreamSegment,
      resultSegment: delta.sourceSegment,
      node: delta.node,
      formerParent,
    },
    segmentChanges,
  );
}

function applyMerge(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditMergeDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const firstEntry = requireSegmentEntry(edit, delta.firstSegment, idMap);
  const secondEntry = requireSegmentEntry(edit, delta.secondSegment, idMap);
  if (firstEntry === secondEntry) {
    throw new SpatialSkeletonEditValidationError(
      "Cannot merge a skeleton with itself.",
    );
  }
  const existingResultEntry = edit.resolveSegment(delta.resultSegment, idMap);
  if (
    existingResultEntry !== undefined &&
    existingResultEntry !== firstEntry &&
    existingResultEntry !== secondEntry
  ) {
    throw new SpatialSkeletonEditValidationError(
      `Merge result segment ${delta.resultSegment.logicalId} is already owned by another skeleton.`,
    );
  }
  const firstNode = requireNode(firstEntry.skeleton, delta.firstNode, idMap);
  const secondNode = requireNode(secondEntry.skeleton, delta.secondNode, idMap);
  if (isSkeletonNodeTrueEnd(firstNode)) {
    throw new SpatialSkeletonEditValidationError(
      "Cannot merge under a true end node. Clear the true end state first.",
    );
  }
  const rerooted = rerootSkeleton(secondEntry.skeleton, secondNode.nodeId);
  const resultSegmentId = requireSegmentId(idMap, delta.resultSegment);
  const skeleton = mergeCompleteSkeletons(
    [
      { skeleton: firstEntry.skeleton, segmentId: resultSegmentId },
      { skeleton: rerooted.skeleton, segmentId: resultSegmentId },
    ],
    {
      overrides: [
        {
          nodeId: secondNode.nodeId,
          changes: { parentNodeId: firstNode.nodeId },
        },
      ],
    },
  );
  const removedEntries = uniqueHandles([
    firstEntry.segment,
    secondEntry.segment,
  ]);
  const segmentChanges: SpatialSkeletonEditSegmentChange[] = [
    ...removedEntries
      .filter((segment) => !handlesEqual(segment, delta.resultSegment))
      .map((segment) => ({ segment, skeleton: undefined })),
    { segment: delta.resultSegment, skeleton },
  ];
  return applyChanges(
    edit,
    {
      kind: "unmerge",
      mergedSegment: delta.resultSegment,
      firstSegment: delta.firstSegment,
      secondSegment: delta.secondSegment,
      firstNode: delta.firstNode,
      secondNode: delta.secondNode,
      formerSecondTopology: topologyPatchesFromNodes(rerooted.path, idMap),
    },
    segmentChanges,
  );
}

function applyRestoreDelete(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditRestoreDeleteDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const existingEntry = edit.resolveSegment(delta.segment, idMap);
  const nodeId = requireNodeId(idMap, delta.deletedNode.node);
  if (
    edit.segments.some(({ skeleton }) => skeleton.getNode(nodeId) !== undefined)
  ) {
    throw new SpatialSkeletonEditValidationError(
      `Cannot restore duplicate node ${nodeId}.`,
    );
  }
  const segmentId = requireSegmentId(idMap, delta.segment);
  const parentNodeId =
    delta.deletedNode.parent === null
      ? undefined
      : requireNodeId(idMap, delta.deletedNode.parent);
  if (existingEntry === undefined) {
    if (parentNodeId !== undefined || delta.children.length !== 0) {
      throw new SpatialSkeletonEditValidationError(
        "Only a deleted root leaf can restore a missing skeleton.",
      );
    }
  } else {
    if (
      parentNodeId !== undefined &&
      existingEntry.skeleton.getNode(parentNodeId) === undefined
    ) {
      throw new SpatialSkeletonEditValidationError(
        `Cannot restore node ${nodeId} under missing parent ${parentNodeId}.`,
      );
    }
    for (const child of delta.children) {
      requireNode(existingEntry.skeleton, child, idMap);
    }
  }
  const restoredNode: SkeletonNode = {
    nodeId,
    segmentId,
    parentNodeId,
    position: cloneVector(delta.deletedNode.position),
    ...getSkeletonNodeChanges(undefined, delta.deletedNode.attributes),
  };
  const skeleton =
    existingEntry === undefined
      ? createCompleteSkeleton([restoredNode])
      : patchCompleteSkeleton(existingEntry.skeleton, [
          { kind: "insert", node: restoredNode },
          ...delta.children.map((child): CompleteSkeletonNodePatch => ({
            kind: "update",
            nodeId: requireNodeId(idMap, child),
            changes: { parentNodeId: nodeId },
          })),
        ]);
  const segment = existingEntry?.segment ?? delta.segment;
  const segmentChanges = [
    { segment, skeleton },
  ] satisfies readonly SpatialSkeletonEditSegmentChange[];
  return applyChanges(
    edit,
    { kind: "delete", segment, node: delta.deletedNode.node },
    segmentChanges,
  );
}

function applyRestoreTopology(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditRestoreTopologyDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const entry = requireSegmentEntry(edit, delta.segment, idMap);
  if (delta.patches.length === 0) {
    throw new SpatialSkeletonEditValidationError(
      "A topology restore requires at least one path patch.",
    );
  }
  const inversePatches: SpatialSkeletonEditTopologyPatch[] = [];
  const nodePatches: CompleteSkeletonNodePatch[] = [];
  for (const patch of delta.patches) {
    const node = requireNode(entry.skeleton, patch.node, idMap);
    inversePatches.push({
      node: patch.node,
      parent:
        node.parentNodeId === undefined
          ? null
          : requireNodeHandle(idMap, node.parentNodeId, "Restored parent"),
      confidence: getSkeletonNodeConfidence(node),
    });
    const parentNodeId =
      patch.parent === null ? undefined : requireNodeId(idMap, patch.parent);
    if (
      parentNodeId !== undefined &&
      entry.skeleton.getNode(parentNodeId) === undefined
    ) {
      throw new SpatialSkeletonEditValidationError(
        `Cannot restore topology through missing parent ${parentNodeId}.`,
      );
    }
    nodePatches.push({
      kind: "update",
      nodeId: node.nodeId,
      changes: { parentNodeId, ...withConfidence(node, patch.confidence) },
    });
  }
  const skeleton = patchCompleteSkeleton(entry.skeleton, nodePatches);
  const segmentChanges = [
    { segment: entry.segment, skeleton },
  ] satisfies readonly SpatialSkeletonEditSegmentChange[];
  return applyChanges(
    edit,
    {
      kind: "restore-topology",
      segment: entry.segment,
      patches: Object.freeze(inversePatches),
    },
    segmentChanges,
  );
}

function applyJoinSplit(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditJoinSplitDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  const sourceEntry = requireSegmentEntry(edit, delta.sourceSegment, idMap);
  const downstreamEntry = requireSegmentEntry(
    edit,
    delta.downstreamSegment,
    idMap,
  );
  if (sourceEntry === downstreamEntry) {
    throw new SpatialSkeletonEditValidationError(
      "Cannot join a split whose sides resolve to the same preview.",
    );
  }
  const existingResultEntry = edit.resolveSegment(delta.resultSegment, idMap);
  if (
    existingResultEntry !== undefined &&
    existingResultEntry !== sourceEntry &&
    existingResultEntry !== downstreamEntry
  ) {
    throw new SpatialSkeletonEditValidationError(
      `Joined result segment ${delta.resultSegment.logicalId} is already owned by another skeleton.`,
    );
  }
  const cutNode = requireNode(downstreamEntry.skeleton, delta.node, idMap);
  if (cutNode.parentNodeId !== undefined) {
    throw new SpatialSkeletonEditValidationError(
      "The downstream split node must still be a root before joining.",
    );
  }
  const formerParent = requireNode(
    sourceEntry.skeleton,
    delta.formerParent,
    idMap,
  );
  if (isSkeletonNodeTrueEnd(formerParent)) {
    throw new SpatialSkeletonEditValidationError(
      "Cannot restore a split below a true end parent.",
    );
  }
  const resultSegmentId = requireSegmentId(idMap, delta.resultSegment);
  const skeleton = mergeCompleteSkeletons(
    [
      { skeleton: sourceEntry.skeleton, segmentId: resultSegmentId },
      { skeleton: downstreamEntry.skeleton, segmentId: resultSegmentId },
    ],
    {
      overrides: [
        {
          nodeId: cutNode.nodeId,
          changes: { parentNodeId: formerParent.nodeId },
        },
      ],
    },
  );
  const removedEntries = uniqueHandles([
    sourceEntry.segment,
    downstreamEntry.segment,
  ]);
  const segmentChanges: SpatialSkeletonEditSegmentChange[] = [
    ...removedEntries
      .filter((segment) => !handlesEqual(segment, delta.resultSegment))
      .map((segment) => ({ segment, skeleton: undefined })),
    { segment: delta.resultSegment, skeleton },
  ];
  return applyChanges(
    edit,
    {
      kind: "split",
      sourceSegment: delta.resultSegment,
      downstreamSegment: delta.downstreamSegment,
      node: delta.node,
    },
    segmentChanges,
  );
}

function applyUnmerge(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditUnmergeDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
) {
  if (handlesEqual(delta.firstSegment, delta.secondSegment)) {
    throw new SpatialSkeletonEditValidationError(
      "An unmerge requires distinct result segments.",
    );
  }
  const entry = requireSegmentEntry(edit, delta.mergedSegment, idMap);
  for (const outputSegment of [delta.firstSegment, delta.secondSegment]) {
    const existingOutput = edit.resolveSegment(outputSegment, idMap);
    if (existingOutput !== undefined && existingOutput !== entry) {
      throw new SpatialSkeletonEditValidationError(
        `Unmerge output segment ${outputSegment.logicalId} is already owned by another skeleton.`,
      );
    }
  }
  const firstNode = requireNode(entry.skeleton, delta.firstNode, idMap);
  const secondNode = requireNode(entry.skeleton, delta.secondNode, idMap);
  if (secondNode.parentNodeId !== firstNode.nodeId) {
    throw new SpatialSkeletonEditValidationError(
      "The merge attachment edge no longer exists in the previewed topology.",
    );
  }
  const secondNodeIds = getSubtreeNodeIds(entry.skeleton, secondNode.nodeId);
  const views = splitCompleteSkeleton(entry.skeleton, secondNodeIds);
  const firstSegmentId = requireSegmentId(idMap, delta.firstSegment);
  const secondSegmentId = requireSegmentId(idMap, delta.secondSegment);
  const firstSkeleton = withSegmentId(views.remainder, firstSegmentId);
  const detachedSecond = withSegmentId(views.selected, secondSegmentId, [
    { nodeId: secondNode.nodeId, changes: { parentNodeId: undefined } },
  ]);
  const secondSkeleton = patchCompleteSkeleton(
    detachedSecond,
    delta.formerSecondTopology.map((patch): CompleteSkeletonNodePatch => {
      const node = requireNode(detachedSecond, patch.node, idMap);
      return {
        kind: "update",
        nodeId: node.nodeId,
        changes: {
          parentNodeId:
            patch.parent === null
              ? undefined
              : requireNodeId(idMap, patch.parent),
          ...withConfidence(node, patch.confidence),
        },
      };
    }),
  );
  const segmentChanges: SpatialSkeletonEditSegmentChange[] = [
    ...(handlesEqual(entry.segment, delta.firstSegment) ||
    handlesEqual(entry.segment, delta.secondSegment)
      ? []
      : [{ segment: entry.segment, skeleton: undefined }]),
    { segment: delta.firstSegment, skeleton: firstSkeleton },
    { segment: delta.secondSegment, skeleton: secondSkeleton },
  ];
  return applyChanges(
    edit,
    {
      kind: "merge",
      firstSegment: delta.firstSegment,
      secondSegment: delta.secondSegment,
      resultSegment: delta.mergedSegment,
      firstNode: delta.firstNode,
      secondNode: delta.secondNode,
    },
    segmentChanges,
  );
}

export function applySpatialSkeletonEditDelta(
  edit: CompleteSkeletonSet,
  delta: SpatialSkeletonEditDelta,
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
): SpatialSkeletonEditApplyResult {
  switch (delta.kind) {
    case "add":
      return applyAdd(edit, delta, idMap);
    case "move":
      return applyMove(edit, delta, idMap);
    case "delete":
      return applyDelete(edit, delta, idMap);
    case "reroot":
      return applyReroot(edit, delta, idMap);
    case "node-attributes":
      return applyNodeAttributes(edit, delta, idMap);
    case "split":
      return applySplit(edit, delta, idMap);
    case "merge":
      return applyMerge(edit, delta, idMap);
    case "restore-delete":
      return applyRestoreDelete(edit, delta, idMap);
    case "restore-topology":
      return applyRestoreTopology(edit, delta, idMap);
    case "join-split":
      return applyJoinSplit(edit, delta, idMap);
    case "unmerge":
      return applyUnmerge(edit, delta, idMap);
  }
}
