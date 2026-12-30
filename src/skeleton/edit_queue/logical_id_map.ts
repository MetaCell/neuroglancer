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
 * @file Maps each logical id to its saved physical id, with each intent's
 * provisional ids layered on top until that intent commits or rolls back.
 */

export interface SpatialSkeletonLogicalNodeHandle {
  readonly kind: "node";
  readonly logicalId: string;
}

export interface SpatialSkeletonLogicalSegmentHandle {
  readonly kind: "segment";
  readonly logicalId: string;
}

export type SpatialSkeletonLogicalResourceHandle =
  | SpatialSkeletonLogicalNodeHandle
  | SpatialSkeletonLogicalSegmentHandle;

function normalizeLogicalId(logicalId: string | number) {
  const result = String(logicalId);
  if (result.length === 0) {
    throw new Error("A logical id must not be empty.");
  }
  return result;
}

export function spatialSkeletonLogicalNode(
  logicalId: string | number,
): SpatialSkeletonLogicalNodeHandle {
  return Object.freeze({
    kind: "node",
    logicalId: normalizeLogicalId(logicalId),
  });
}

export function spatialSkeletonLogicalSegment(
  logicalId: string | number,
): SpatialSkeletonLogicalSegmentHandle {
  return Object.freeze({
    kind: "segment",
    logicalId: normalizeLogicalId(logicalId),
  });
}

export function getSpatialSkeletonLogicalResourceKey(
  handle: SpatialSkeletonLogicalResourceHandle,
) {
  return `${handle.kind === "node" ? "n" : "s"}:${handle.logicalId}`;
}

export interface SpatialSkeletonLogicalIdMapBackup<NodeId, SegmentId> {
  readonly baselineNodes: readonly (readonly [string, NodeId])[];
  readonly baselineSegments: readonly (readonly [string, SegmentId])[];
  readonly overlays: readonly SpatialSkeletonLogicalIdOverlayBackup<
    NodeId,
    SegmentId
  >[];
}

export interface SpatialSkeletonLogicalIdOverlayBackup<NodeId, SegmentId> {
  readonly intentId: number;
  readonly generation: number;
  readonly nodes: readonly (readonly [string, NodeId])[];
  readonly segments: readonly (readonly [string, SegmentId])[];
}

export interface SpatialSkeletonLogicalIdMapUpdate<NodeId, SegmentId> {
  readonly nodes?: readonly (readonly [
    SpatialSkeletonLogicalNodeHandle,
    NodeId,
  ])[];
  readonly segments?: readonly (readonly [
    SpatialSkeletonLogicalSegmentHandle,
    SegmentId,
  ])[];
}

export interface SpatialSkeletonLogicalIdOverlayToken {
  readonly intentId: number;
  readonly generation: number;
}

export type SpatialSkeletonLogicalIdResolution<PhysicalId> =
  | { readonly state: "unbound" }
  | { readonly state: "authoritative"; readonly physicalId: PhysicalId }
  | {
      readonly state: "provisional";
      readonly physicalId: PhysicalId;
      readonly ownerIntentId: number;
    };

interface LogicalIdOverlay<NodeId, SegmentId> {
  readonly token: SpatialSkeletonLogicalIdOverlayToken;
  readonly nodeIds: Map<string, NodeId>;
  readonly segmentIds: Map<string, SegmentId>;
}

export class SpatialSkeletonLogicalIdMap<NodeId, SegmentId> {
  private baselineNodeIds = new Map<string, NodeId>();
  private baselineSegmentIds = new Map<string, SegmentId>();
  private nodeIds = new Map<string, NodeId>();
  private segmentIds = new Map<string, SegmentId>();
  // One logical id is a string, so the common case allocates no array.
  private logicalNodeIdsByPhysicalId:
    | Map<NodeId, string | string[]>
    | undefined;
  private overlays = new Map<number, LogicalIdOverlay<NodeId, SegmentId>>();
  private currentGeneration = 0;
  private nextOverlayGeneration = 1;

  get generation() {
    return this.currentGeneration;
  }

  getOverlayToken(intentId: number) {
    return this.overlays.get(intentId)?.token;
  }

  resolveNode(handle: SpatialSkeletonLogicalNodeHandle) {
    return this.nodeIds.get(handle.logicalId);
  }

  resolveSegment(handle: SpatialSkeletonLogicalSegmentHandle) {
    return this.segmentIds.get(handle.logicalId);
  }

  /** The saved id, ignoring provisional overlays. */
  resolveAuthoritativeNode(handle: SpatialSkeletonLogicalNodeHandle) {
    return this.baselineNodeIds.get(handle.logicalId);
  }

  resolveAuthoritativeSegment(handle: SpatialSkeletonLogicalSegmentHandle) {
    return this.baselineSegmentIds.get(handle.logicalId);
  }

  resolveNodeTarget(
    handle: SpatialSkeletonLogicalNodeHandle,
  ): SpatialSkeletonLogicalIdResolution<NodeId> {
    return this.resolveTarget(
      handle.logicalId,
      this.nodeIds,
      (overlay) => overlay.nodeIds,
    );
  }

  resolveSegmentTarget(
    handle: SpatialSkeletonLogicalSegmentHandle,
  ): SpatialSkeletonLogicalIdResolution<SegmentId> {
    return this.resolveTarget(
      handle.logicalId,
      this.segmentIds,
      (overlay) => overlay.segmentIds,
    );
  }

  resolve(
    handle: SpatialSkeletonLogicalResourceHandle,
  ): NodeId | SegmentId | undefined {
    return handle.kind === "node"
      ? this.nodeIds.get(handle.logicalId)
      : this.segmentIds.get(handle.logicalId);
  }

  bindNodes(
    bindings: Iterable<readonly [SpatialSkeletonLogicalNodeHandle, NodeId]>,
  ) {
    return this.apply({ nodes: [...bindings] });
  }

  bindSegment(
    handle: SpatialSkeletonLogicalSegmentHandle,
    physicalId: SegmentId,
  ) {
    return this.apply({ segments: [[handle, physicalId]] });
  }

  /** Advances the generation at most once per update. */
  apply(update: SpatialSkeletonLogicalIdMapUpdate<NodeId, SegmentId>) {
    let changed = false;
    let nextNodeIds = this.baselineNodeIds;
    let nextSegmentIds = this.baselineSegmentIds;
    for (const [handle, physicalId] of update.nodes ?? []) {
      if (handle.kind !== "node") {
        throw new Error("A node id update requires a logical node handle.");
      }
      if (
        !nextNodeIds.has(handle.logicalId) ||
        !Object.is(nextNodeIds.get(handle.logicalId), physicalId)
      ) {
        if (nextNodeIds === this.baselineNodeIds) {
          nextNodeIds = new Map(this.baselineNodeIds);
        }
        nextNodeIds.set(handle.logicalId, physicalId);
        changed = true;
      }
    }
    for (const [handle, physicalId] of update.segments ?? []) {
      if (handle.kind !== "segment") {
        throw new Error(
          "A segment id update requires a logical segment handle.",
        );
      }
      if (
        !nextSegmentIds.has(handle.logicalId) ||
        !Object.is(nextSegmentIds.get(handle.logicalId), physicalId)
      ) {
        if (nextSegmentIds === this.baselineSegmentIds) {
          nextSegmentIds = new Map(this.baselineSegmentIds);
        }
        nextSegmentIds.set(handle.logicalId, physicalId);
        changed = true;
      }
    }
    if (!changed) return false;
    this.baselineNodeIds = nextNodeIds;
    this.baselineSegmentIds = nextSegmentIds;
    this.rebuildEffectiveIds();
    return true;
  }

  /** An overlay with a later intentId overrides an earlier one. */
  stage(
    intentId: number,
    update: SpatialSkeletonLogicalIdMapUpdate<NodeId, SegmentId>,
  ): SpatialSkeletonLogicalIdOverlayToken {
    if (!Number.isSafeInteger(intentId) || intentId <= 0) {
      throw new Error("A logical id overlay requires a positive intent id.");
    }
    if (this.overlays.has(intentId)) {
      throw new Error(
        `Logical id overlay ${intentId} has already been staged.`,
      );
    }
    const token = Object.freeze({
      intentId,
      generation: this.nextOverlayGeneration++,
    });
    this.overlays.set(intentId, {
      token,
      nodeIds: new Map(
        (update.nodes ?? []).map(([handle, physicalId]) => [
          handle.logicalId,
          physicalId,
        ]),
      ),
      segmentIds: new Map(
        (update.segments ?? []).map(([handle, physicalId]) => [
          handle.logicalId,
          physicalId,
        ]),
      ),
    });
    this.rebuildEffectiveIds();
    return token;
  }

  commit(
    token: SpatialSkeletonLogicalIdOverlayToken,
    sourceUpdate?: SpatialSkeletonLogicalIdMapUpdate<NodeId, SegmentId>,
  ) {
    const overlay = this.getOwnedOverlay(token);
    if (overlay === undefined) return false;
    const nodeUpdates =
      sourceUpdate?.nodes ??
      [...overlay.nodeIds].map(
        ([logicalId, physicalId]) =>
          [spatialSkeletonLogicalNode(logicalId), physicalId] as const,
      );
    const segmentUpdates =
      sourceUpdate?.segments ??
      [...overlay.segmentIds].map(
        ([logicalId, physicalId]) =>
          [spatialSkeletonLogicalSegment(logicalId), physicalId] as const,
      );
    for (const [handle, physicalId] of nodeUpdates) {
      this.baselineNodeIds.set(handle.logicalId, physicalId);
    }
    for (const [handle, physicalId] of segmentUpdates) {
      this.baselineSegmentIds.set(handle.logicalId, physicalId);
    }
    this.overlays.delete(token.intentId);
    this.rebuildEffectiveIds();
    return true;
  }

  rollback(token: SpatialSkeletonLogicalIdOverlayToken) {
    if (this.getOwnedOverlay(token) === undefined) return false;
    this.overlays.delete(token.intentId);
    this.rebuildEffectiveIds();
    return true;
  }

  findNodes(physicalId: NodeId) {
    const logicalIds = this.getLogicalNodeIdsByPhysicalId().get(physicalId);
    if (logicalIds === undefined) return [];
    if (typeof logicalIds === "string") {
      return [spatialSkeletonLogicalNode(logicalIds)];
    }
    return logicalIds.map(spatialSkeletonLogicalNode);
  }

  findFirstNodes(physicalIds: readonly NodeId[]) {
    const result = new Map<NodeId, SpatialSkeletonLogicalNodeHandle>();
    if (physicalIds.length === 0) return result;
    const logicalNodeIdsByPhysicalId = this.getLogicalNodeIdsByPhysicalId();
    for (const physicalId of physicalIds) {
      const logicalIds = logicalNodeIdsByPhysicalId.get(physicalId);
      const logicalId =
        typeof logicalIds === "string" ? logicalIds : logicalIds?.[0];
      if (logicalId !== undefined) {
        result.set(physicalId, spatialSkeletonLogicalNode(logicalId));
      }
    }
    return result;
  }

  findSegments(physicalId: SegmentId) {
    const result: SpatialSkeletonLogicalSegmentHandle[] = [];
    for (const [logicalId, candidate] of this.segmentIds) {
      if (Object.is(candidate, physicalId)) {
        result.push(spatialSkeletonLogicalSegment(logicalId));
      }
    }
    return result;
  }

  clone(throughIntentId = Infinity) {
    const result = new SpatialSkeletonLogicalIdMap<NodeId, SegmentId>();
    const backup = this.backup();
    result.restore({
      ...backup,
      overlays: backup.overlays.filter(
        ({ intentId }) => intentId <= throughIntentId,
      ),
    });
    return result;
  }

  backup(): SpatialSkeletonLogicalIdMapBackup<NodeId, SegmentId> {
    return {
      baselineNodes: [...this.baselineNodeIds],
      baselineSegments: [...this.baselineSegmentIds],
      overlays: [...this.overlays.values()].map((overlay) => ({
        intentId: overlay.token.intentId,
        generation: overlay.token.generation,
        nodes: [...overlay.nodeIds],
        segments: [...overlay.segmentIds],
      })),
    };
  }

  restore(backup: SpatialSkeletonLogicalIdMapBackup<NodeId, SegmentId>) {
    const nextBaselineNodeIds = new Map(backup.baselineNodes);
    const nextBaselineSegmentIds = new Map(backup.baselineSegments);
    const nextOverlays = new Map(
      backup.overlays.map((overlay) => [
        overlay.intentId,
        {
          token: Object.freeze({
            intentId: overlay.intentId,
            generation: overlay.generation,
          }),
          nodeIds: new Map(overlay.nodes),
          segmentIds: new Map(overlay.segments),
        },
      ]),
    );
    if (
      mapsEqual(this.baselineNodeIds, nextBaselineNodeIds) &&
      mapsEqual(this.baselineSegmentIds, nextBaselineSegmentIds) &&
      this.overlaysEqual(nextOverlays)
    ) {
      return false;
    }
    this.baselineNodeIds = nextBaselineNodeIds;
    this.baselineSegmentIds = nextBaselineSegmentIds;
    this.overlays = nextOverlays;
    this.nextOverlayGeneration = Math.max(
      this.nextOverlayGeneration,
      1 + Math.max(0, ...backup.overlays.map(({ generation }) => generation)),
    );
    this.rebuildEffectiveIds();
    // Invalidates previews even when the effective ids are unchanged.
    ++this.currentGeneration;
    return true;
  }

  private resolveTarget<PhysicalId>(
    logicalId: string,
    values: ReadonlyMap<string, PhysicalId>,
    getOverlayValues: (
      overlay: LogicalIdOverlay<NodeId, SegmentId>,
    ) => ReadonlyMap<string, PhysicalId>,
  ): SpatialSkeletonLogicalIdResolution<PhysicalId> {
    let provisionalOwner: number | undefined;
    for (const [intentId, overlay] of [...this.overlays].sort(
      ([first], [second]) => second - first,
    )) {
      if (getOverlayValues(overlay).has(logicalId)) {
        provisionalOwner = intentId;
        break;
      }
    }
    if (!values.has(logicalId)) return { state: "unbound" };
    const physicalId = values.get(logicalId)!;
    return provisionalOwner === undefined
      ? { state: "authoritative", physicalId }
      : { state: "provisional", physicalId, ownerIntentId: provisionalOwner };
  }

  private getOwnedOverlay(token: SpatialSkeletonLogicalIdOverlayToken) {
    const overlay = this.overlays.get(token.intentId);
    return overlay?.token.generation === token.generation ? overlay : undefined;
  }

  private rebuildEffectiveIds() {
    const nextNodeIds = new Map(this.baselineNodeIds);
    const nextSegmentIds = new Map(this.baselineSegmentIds);
    for (const [, overlay] of [...this.overlays].sort(
      ([first], [second]) => first - second,
    )) {
      for (const [logicalId, physicalId] of overlay.nodeIds) {
        nextNodeIds.set(logicalId, physicalId);
      }
      for (const [logicalId, physicalId] of overlay.segmentIds) {
        nextSegmentIds.set(logicalId, physicalId);
      }
    }
    if (
      mapsEqual(this.nodeIds, nextNodeIds) &&
      mapsEqual(this.segmentIds, nextSegmentIds)
    ) {
      return;
    }
    this.nodeIds = nextNodeIds;
    this.segmentIds = nextSegmentIds;
    this.logicalNodeIdsByPhysicalId = undefined;
    ++this.currentGeneration;
  }

  private getLogicalNodeIdsByPhysicalId() {
    let result = this.logicalNodeIdsByPhysicalId;
    if (result === undefined) {
      result = new Map();
      for (const [logicalId, physicalId] of this.nodeIds) {
        const logicalIds = result.get(physicalId);
        if (logicalIds === undefined) result.set(physicalId, logicalId);
        else if (typeof logicalIds === "string") {
          result.set(physicalId, [logicalIds, logicalId]);
        } else logicalIds.push(logicalId);
      }
      this.logicalNodeIdsByPhysicalId = result;
    }
    return result;
  }

  private overlaysEqual(
    other: Map<number, LogicalIdOverlay<NodeId, SegmentId>>,
  ) {
    if (this.overlays.size !== other.size) return false;
    for (const [intentId, overlay] of this.overlays) {
      const candidate = other.get(intentId);
      if (
        candidate === undefined ||
        candidate.token.generation !== overlay.token.generation ||
        !mapsEqual(candidate.nodeIds, overlay.nodeIds) ||
        !mapsEqual(candidate.segmentIds, overlay.segmentIds)
      ) {
        return false;
      }
    }
    return true;
  }
}

function mapsEqual<Key, Value>(a: Map<Key, Value>, b: Map<Key, Value>) {
  if (a.size !== b.size) return false;
  for (const [key, value] of a) {
    if (!b.has(key) || !Object.is(b.get(key), value)) return false;
  }
  return true;
}

/** Planners keep logical handles in recipes and resolve physical ids only when a request is sent. */
export interface SpatialSkeletonIdentityService {
  getOrCreateNodeHandle(nodeId: bigint): SpatialSkeletonLogicalNodeHandle;
  getOrCreateNodeHandles(
    nodeIds: readonly bigint[],
  ): ReadonlyMap<bigint, SpatialSkeletonLogicalNodeHandle>;
  getOrCreateSegmentHandle(
    segmentId: bigint,
  ): SpatialSkeletonLogicalSegmentHandle;
  resolveNode(handle: SpatialSkeletonLogicalNodeHandle): bigint | undefined;
  resolveSegment(
    handle: SpatialSkeletonLogicalSegmentHandle,
  ): bigint | undefined;
  resolveAuthoritativeNode(
    handle: SpatialSkeletonLogicalNodeHandle,
  ): bigint | undefined;
  resolveAuthoritativeSegment(
    handle: SpatialSkeletonLogicalSegmentHandle,
  ): bigint | undefined;
  resolveNodeTarget(
    handle: SpatialSkeletonLogicalNodeHandle,
  ): SpatialSkeletonLogicalIdResolution<bigint>;
  resolveSegmentTarget(
    handle: SpatialSkeletonLogicalSegmentHandle,
  ): SpatialSkeletonLogicalIdResolution<bigint>;
}
