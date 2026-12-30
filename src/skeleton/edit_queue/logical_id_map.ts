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
  readonly nodeIds: ReadonlyMap<string, NodeId>;
  readonly segmentIds: ReadonlyMap<string, SegmentId>;
}

const REMOVED: unique symbol = Symbol("removed");

// Above this many changes, a clone first folds the changes into a new base.
const ID_TABLE_CLONE_COMPACTION_SIZE = 512;
// Above this many changes, an update folds them into a new base.
const ID_TABLE_UPDATE_COMPACTION_SIZE = 4096;

interface FrozenIdTableBase<PhysicalId> {
  readonly values: ReadonlyMap<string, PhysicalId>;
  /** Order of first insertion, kept by later changes of the value. */
  readonly ranks: ReadonlyMap<string, number>;
  logicalIdsByPhysicalId?: Map<PhysicalId, string | string[]>;
}

/**
 * A map from logical id to physical id whose clones share one frozen base and
 * copy only the changes made since it.
 */
class LogicalIdTable<PhysicalId> {
  private changes = new Map<string, PhysicalId | typeof REMOVED>();
  private changedRanks = new Map<string, number>();
  private changedLogicalIdsByPhysicalId: Map<PhysicalId, string[]> | undefined;

  constructor(
    private base: FrozenIdTableBase<PhysicalId>,
    private nextRank: number,
  ) {}

  static fromEntries<PhysicalId>(
    entries: Iterable<readonly [string, PhysicalId]>,
  ) {
    const values = new Map<string, PhysicalId>();
    const ranks = new Map<string, number>();
    for (const [logicalId, physicalId] of entries) {
      if (!values.has(logicalId)) ranks.set(logicalId, ranks.size);
      values.set(logicalId, physicalId);
    }
    return new LogicalIdTable({ values, ranks }, ranks.size);
  }

  get(logicalId: string): PhysicalId | undefined {
    if (this.changes.size !== 0) {
      const changed = this.changes.get(logicalId);
      if (changed !== undefined) {
        return changed === REMOVED ? undefined : changed;
      }
    }
    return this.base.values.get(logicalId);
  }

  has(logicalId: string) {
    const changed = this.changes.get(logicalId);
    if (changed !== undefined) return changed !== REMOVED;
    return this.base.values.has(logicalId);
  }

  rank(logicalId: string) {
    return this.changedRanks.get(logicalId) ?? this.base.ranks.get(logicalId);
  }

  /** Returns whether the value changed. */
  set(logicalId: string, physicalId: PhysicalId) {
    const present = this.has(logicalId);
    if (present && Object.is(this.get(logicalId), physicalId)) return false;
    if (!present) this.changedRanks.set(logicalId, this.nextRank++);
    this.changes.set(logicalId, physicalId);
    this.changedLogicalIdsByPhysicalId = undefined;
    return true;
  }

  /** Returns the removed value. */
  delete(logicalId: string) {
    if (!this.has(logicalId)) return undefined;
    const removed = this.get(logicalId);
    this.changes.set(logicalId, REMOVED);
    this.changedRanks.delete(logicalId);
    this.changedLogicalIdsByPhysicalId = undefined;
    return removed;
  }

  /** Logical ids that may hold `physicalId`. The caller checks each. */
  getCandidates(physicalId: PhysicalId): string[] {
    const fromBase = this.getBaseLogicalIdsByPhysicalId().get(physicalId);
    const fromChanges = this.getChangedLogicalIdsByPhysicalId().get(physicalId);
    const candidates: string[] = [];
    if (typeof fromBase === "string") candidates.push(fromBase);
    else if (fromBase !== undefined) candidates.push(...fromBase);
    if (fromChanges !== undefined) candidates.push(...fromChanges);
    return candidates;
  }

  entries(): (readonly [string, PhysicalId])[] {
    const result: (readonly [string, PhysicalId, number])[] = [];
    for (const [logicalId, physicalId] of this.base.values) {
      if (!this.changes.has(logicalId)) {
        result.push([logicalId, physicalId, this.base.ranks.get(logicalId)!]);
      }
    }
    for (const [logicalId, physicalId] of this.changes) {
      if (physicalId !== REMOVED) {
        result.push([logicalId, physicalId, this.rank(logicalId)!]);
      }
    }
    return result
      .sort((first, second) => first[2] - second[2])
      .map(([logicalId, physicalId]) => [logicalId, physicalId] as const);
  }

  clone() {
    if (this.changes.size > ID_TABLE_CLONE_COMPACTION_SIZE) this.compact();
    const result = new LogicalIdTable(this.base, this.nextRank);
    result.changes = new Map(this.changes);
    result.changedRanks = new Map(this.changedRanks);
    return result;
  }

  compactIfLarge() {
    if (this.changes.size > ID_TABLE_UPDATE_COMPACTION_SIZE) this.compact();
  }

  private compact() {
    const values = new Map(this.base.values);
    const ranks = new Map(this.base.ranks);
    for (const [logicalId, physicalId] of this.changes) {
      if (physicalId === REMOVED) {
        values.delete(logicalId);
        ranks.delete(logicalId);
      } else {
        values.set(logicalId, physicalId);
        const rank = this.changedRanks.get(logicalId);
        if (rank !== undefined) ranks.set(logicalId, rank);
      }
    }
    this.base = { values, ranks };
    this.changes = new Map();
    this.changedRanks = new Map();
    this.changedLogicalIdsByPhysicalId = undefined;
  }

  private getBaseLogicalIdsByPhysicalId() {
    let result = this.base.logicalIdsByPhysicalId;
    if (result === undefined) {
      result = new Map();
      for (const [logicalId, physicalId] of this.base.values) {
        const logicalIds = result.get(physicalId);
        if (logicalIds === undefined) result.set(physicalId, logicalId);
        else if (typeof logicalIds === "string") {
          result.set(physicalId, [logicalIds, logicalId]);
        } else logicalIds.push(logicalId);
      }
      this.base.logicalIdsByPhysicalId = result;
    }
    return result;
  }

  private getChangedLogicalIdsByPhysicalId() {
    let result = this.changedLogicalIdsByPhysicalId;
    if (result === undefined) {
      result = new Map();
      for (const [logicalId, physicalId] of this.changes) {
        if (physicalId === REMOVED) continue;
        const logicalIds = result.get(physicalId);
        if (logicalIds === undefined) result.set(physicalId, [logicalId]);
        else logicalIds.push(logicalId);
      }
      this.changedLogicalIdsByPhysicalId = result;
    }
    return result;
  }
}

function emptyLogicalIdTable<PhysicalId>() {
  return LogicalIdTable.fromEntries<PhysicalId>([]);
}

type EffectiveIdKeys = {
  readonly nodes: Iterable<string>;
  readonly segments: Iterable<string>;
};

export class SpatialSkeletonLogicalIdMap<NodeId, SegmentId> {
  private baselineNodeIds = emptyLogicalIdTable<NodeId>();
  private baselineSegmentIds = emptyLogicalIdTable<SegmentId>();
  private overlays = new Map<number, LogicalIdOverlay<NodeId, SegmentId>>();
  private overlaysNewestFirst:
    | readonly LogicalIdOverlay<NodeId, SegmentId>[]
    | undefined;
  private currentGeneration = 0;
  private nextOverlayGeneration = 1;

  get generation() {
    return this.currentGeneration;
  }

  getOverlayToken(intentId: number) {
    return this.overlays.get(intentId)?.token;
  }

  resolveNode(handle: SpatialSkeletonLogicalNodeHandle) {
    return this.getEffectiveNode(handle.logicalId);
  }

  resolveSegment(handle: SpatialSkeletonLogicalSegmentHandle) {
    return this.getEffectiveSegment(handle.logicalId);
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
      this.baselineNodeIds,
      (overlay) => overlay.nodeIds,
    );
  }

  resolveSegmentTarget(
    handle: SpatialSkeletonLogicalSegmentHandle,
  ): SpatialSkeletonLogicalIdResolution<SegmentId> {
    return this.resolveTarget(
      handle.logicalId,
      this.baselineSegmentIds,
      (overlay) => overlay.segmentIds,
    );
  }

  resolve(
    handle: SpatialSkeletonLogicalResourceHandle,
  ): NodeId | SegmentId | undefined {
    return handle.kind === "node"
      ? this.getEffectiveNode(handle.logicalId)
      : this.getEffectiveSegment(handle.logicalId);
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
    const nodes = update.nodes ?? [];
    const segments = update.segments ?? [];
    for (const [handle] of nodes) {
      if (handle.kind !== "node") {
        throw new Error("A node id update requires a logical node handle.");
      }
    }
    for (const [handle] of segments) {
      if (handle.kind !== "segment") {
        throw new Error(
          "A segment id update requires a logical segment handle.",
        );
      }
    }
    let changed = false;
    this.updateEffectiveIds(
      {
        nodes: nodes.map(([handle]) => handle.logicalId),
        segments: segments.map(([handle]) => handle.logicalId),
      },
      () => {
        for (const [handle, physicalId] of nodes) {
          if (this.baselineNodeIds.set(handle.logicalId, physicalId)) {
            changed = true;
          }
        }
        for (const [handle, physicalId] of segments) {
          if (this.baselineSegmentIds.set(handle.logicalId, physicalId)) {
            changed = true;
          }
        }
      },
    );
    return changed;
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
    const overlay: LogicalIdOverlay<NodeId, SegmentId> = {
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
    };
    this.updateEffectiveIds(getOverlayKeys(overlay), () => {
      this.overlays.set(intentId, overlay);
      this.overlaysNewestFirst = undefined;
    });
    return token;
  }

  commit(
    token: SpatialSkeletonLogicalIdOverlayToken,
    sourceUpdate?: SpatialSkeletonLogicalIdMapUpdate<NodeId, SegmentId>,
  ) {
    const overlay = this.getOwnedOverlay(token);
    if (overlay === undefined) return false;
    const nodeUpdates: readonly (readonly [string, NodeId])[] =
      sourceUpdate?.nodes?.map(
        ([handle, physicalId]) => [handle.logicalId, physicalId] as const,
      ) ?? [...overlay.nodeIds];
    const segmentUpdates: readonly (readonly [string, SegmentId])[] =
      sourceUpdate?.segments?.map(
        ([handle, physicalId]) => [handle.logicalId, physicalId] as const,
      ) ?? [...overlay.segmentIds];
    const overlayKeys = getOverlayKeys(overlay);
    this.updateEffectiveIds(
      {
        nodes: [
          ...overlayKeys.nodes,
          ...nodeUpdates.map(([logicalId]) => logicalId),
        ],
        segments: [
          ...overlayKeys.segments,
          ...segmentUpdates.map(([logicalId]) => logicalId),
        ],
      },
      () => {
        for (const [logicalId, physicalId] of nodeUpdates) {
          this.baselineNodeIds.set(logicalId, physicalId);
        }
        for (const [logicalId, physicalId] of segmentUpdates) {
          this.baselineSegmentIds.set(logicalId, physicalId);
        }
        this.overlays.delete(token.intentId);
        this.overlaysNewestFirst = undefined;
      },
    );
    return true;
  }

  rollback(token: SpatialSkeletonLogicalIdOverlayToken) {
    const overlay = this.getOwnedOverlay(token);
    if (overlay === undefined) return false;
    this.updateEffectiveIds(getOverlayKeys(overlay), () => {
      this.overlays.delete(token.intentId);
      this.overlaysNewestFirst = undefined;
    });
    return true;
  }

  /** Removes a saved id and returns it. Provisional overlays stay. */
  unbindAuthoritative(handle: SpatialSkeletonLogicalResourceHandle) {
    const table =
      handle.kind === "node" ? this.baselineNodeIds : this.baselineSegmentIds;
    if (!table.has(handle.logicalId)) return undefined;
    const removed = table.delete(handle.logicalId);
    // Invalidates previews even when an overlay hides the saved id.
    ++this.currentGeneration;
    return removed;
  }

  findNodes(physicalId: NodeId) {
    return this.findLogicalIds(
      physicalId,
      this.baselineNodeIds,
      (overlay) => overlay.nodeIds,
    ).map(spatialSkeletonLogicalNode);
  }

  findFirstNodes(physicalIds: readonly NodeId[]) {
    const result = new Map<NodeId, SpatialSkeletonLogicalNodeHandle>();
    for (const physicalId of physicalIds) {
      const [logicalId] = this.findLogicalIds(
        physicalId,
        this.baselineNodeIds,
        (overlay) => overlay.nodeIds,
      );
      if (logicalId !== undefined) {
        result.set(physicalId, spatialSkeletonLogicalNode(logicalId));
      }
    }
    return result;
  }

  findSegments(physicalId: SegmentId) {
    return this.findLogicalIds(
      physicalId,
      this.baselineSegmentIds,
      (overlay) => overlay.segmentIds,
    ).map(spatialSkeletonLogicalSegment);
  }

  getOverlays(): SpatialSkeletonLogicalIdOverlayBackup<NodeId, SegmentId>[] {
    return [...this.overlays.values()].map((overlay) => ({
      intentId: overlay.token.intentId,
      generation: overlay.token.generation,
      nodes: [...overlay.nodeIds],
      segments: [...overlay.segmentIds],
    }));
  }

  clone(throughIntentId = Infinity) {
    const result = new SpatialSkeletonLogicalIdMap<NodeId, SegmentId>();
    result.baselineNodeIds = this.baselineNodeIds.clone();
    result.baselineSegmentIds = this.baselineSegmentIds.clone();
    let droppedOverlay = false;
    for (const [intentId, overlay] of this.overlays) {
      if (intentId <= throughIntentId) result.overlays.set(intentId, overlay);
      else droppedOverlay = true;
    }
    result.nextOverlayGeneration = this.nextOverlayGeneration;
    result.currentGeneration =
      this.currentGeneration + (droppedOverlay ? 1 : 0);
    return result;
  }

  backup(): SpatialSkeletonLogicalIdMapBackup<NodeId, SegmentId> {
    return {
      baselineNodes: this.baselineNodeIds.entries(),
      baselineSegments: this.baselineSegmentIds.entries(),
      overlays: this.getOverlays(),
    };
  }

  restore(backup: SpatialSkeletonLogicalIdMapBackup<NodeId, SegmentId>) {
    const nextBaselineNodeIds = LogicalIdTable.fromEntries(
      backup.baselineNodes,
    );
    const nextBaselineSegmentIds = LogicalIdTable.fromEntries(
      backup.baselineSegments,
    );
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
      mapsEqual(
        new Map(this.baselineNodeIds.entries()),
        new Map(backup.baselineNodes),
      ) &&
      mapsEqual(
        new Map(this.baselineSegmentIds.entries()),
        new Map(backup.baselineSegments),
      ) &&
      this.overlaysEqual(nextOverlays)
    ) {
      return false;
    }
    this.baselineNodeIds = nextBaselineNodeIds;
    this.baselineSegmentIds = nextBaselineSegmentIds;
    this.overlays = nextOverlays;
    this.overlaysNewestFirst = undefined;
    this.nextOverlayGeneration = Math.max(
      this.nextOverlayGeneration,
      1 + Math.max(0, ...backup.overlays.map(({ generation }) => generation)),
    );
    // Invalidates previews even when the effective ids are unchanged.
    ++this.currentGeneration;
    return true;
  }

  private getOverlaysNewestFirst() {
    return (this.overlaysNewestFirst ??= [...this.overlays]
      .sort(([first], [second]) => second - first)
      .map(([, overlay]) => overlay));
  }

  private getEffectiveNode(logicalId: string) {
    if (this.overlays.size !== 0) {
      for (const overlay of this.getOverlaysNewestFirst()) {
        if (overlay.nodeIds.has(logicalId)) {
          return overlay.nodeIds.get(logicalId);
        }
      }
    }
    return this.baselineNodeIds.get(logicalId);
  }

  private getEffectiveSegment(logicalId: string) {
    if (this.overlays.size !== 0) {
      for (const overlay of this.getOverlaysNewestFirst()) {
        if (overlay.segmentIds.has(logicalId)) {
          return overlay.segmentIds.get(logicalId);
        }
      }
    }
    return this.baselineSegmentIds.get(logicalId);
  }

  private hasEffective<PhysicalId>(
    logicalId: string,
    baseline: LogicalIdTable<PhysicalId>,
    getOverlayValues: (
      overlay: LogicalIdOverlay<NodeId, SegmentId>,
    ) => ReadonlyMap<string, PhysicalId>,
  ) {
    for (const overlay of this.overlays.values()) {
      if (getOverlayValues(overlay).has(logicalId)) return true;
    }
    return baseline.has(logicalId);
  }

  /** Runs `change`, then advances the generation if an effective id of `keys` changed. */
  private updateEffectiveIds(keys: EffectiveIdKeys, change: () => void) {
    const nodeKeys = [...keys.nodes];
    const segmentKeys = [...keys.segments];
    const readNode = (logicalId: string) =>
      this.hasEffective(logicalId, this.baselineNodeIds, (o) => o.nodeIds)
        ? { value: this.getEffectiveNode(logicalId) }
        : undefined;
    const readSegment = (logicalId: string) =>
      this.hasEffective(logicalId, this.baselineSegmentIds, (o) => o.segmentIds)
        ? { value: this.getEffectiveSegment(logicalId) }
        : undefined;
    const nodesBefore = nodeKeys.map(readNode);
    const segmentsBefore = segmentKeys.map(readSegment);
    change();
    this.baselineNodeIds.compactIfLarge();
    this.baselineSegmentIds.compactIfLarge();
    const differs = (
      before: { value: unknown } | undefined,
      after: { value: unknown } | undefined,
    ) =>
      before === undefined || after === undefined
        ? before !== after
        : !Object.is(before.value, after.value);
    if (
      nodeKeys.some((logicalId, index) =>
        differs(nodesBefore[index], readNode(logicalId)),
      ) ||
      segmentKeys.some((logicalId, index) =>
        differs(segmentsBefore[index], readSegment(logicalId)),
      )
    ) {
      ++this.currentGeneration;
    }
  }

  private findLogicalIds<PhysicalId>(
    physicalId: PhysicalId,
    baseline: LogicalIdTable<PhysicalId>,
    getOverlayValues: (
      overlay: LogicalIdOverlay<NodeId, SegmentId>,
    ) => ReadonlyMap<string, PhysicalId>,
  ): string[] {
    const candidates = new Set(baseline.getCandidates(physicalId));
    for (const overlay of this.overlays.values()) {
      for (const [logicalId, candidate] of getOverlayValues(overlay)) {
        if (Object.is(candidate, physicalId)) candidates.add(logicalId);
      }
    }
    const resolveEffective = (logicalId: string) => {
      for (const overlay of this.getOverlaysNewestFirst()) {
        const values = getOverlayValues(overlay);
        if (values.has(logicalId)) return values.get(logicalId);
      }
      return baseline.get(logicalId);
    };
    const matches = [...candidates].filter(
      (logicalId) =>
        this.hasEffective(logicalId, baseline, getOverlayValues) &&
        Object.is(resolveEffective(logicalId), physicalId),
    );
    if (matches.length < 2) return matches;
    // The order in which each logical id first entered the effective map.
    const overlaysOldestFirst = [...this.overlays]
      .sort(([first], [second]) => first - second)
      .map(([, overlay]) => getOverlayValues(overlay));
    const orderOf = (logicalId: string): readonly [number, number, number] => {
      const rank = baseline.has(logicalId)
        ? baseline.rank(logicalId)
        : undefined;
      if (rank !== undefined) return [0, rank, 0];
      for (let index = 0; index < overlaysOldestFirst.length; ++index) {
        const keys = [...overlaysOldestFirst[index].keys()];
        const position = keys.indexOf(logicalId);
        if (position !== -1) return [1, index, position];
      }
      return [2, 0, 0];
    };
    const orders = new Map(
      matches.map((logicalId) => [logicalId, orderOf(logicalId)]),
    );
    return matches.sort((first, second) => {
      const a = orders.get(first)!;
      const b = orders.get(second)!;
      return a[0] - b[0] || a[1] - b[1] || a[2] - b[2];
    });
  }

  private resolveTarget<PhysicalId>(
    logicalId: string,
    baseline: LogicalIdTable<PhysicalId>,
    getOverlayValues: (
      overlay: LogicalIdOverlay<NodeId, SegmentId>,
    ) => ReadonlyMap<string, PhysicalId>,
  ): SpatialSkeletonLogicalIdResolution<PhysicalId> {
    for (const overlay of this.getOverlaysNewestFirst()) {
      const values = getOverlayValues(overlay);
      if (values.has(logicalId)) {
        return {
          state: "provisional",
          physicalId: values.get(logicalId)!,
          ownerIntentId: overlay.token.intentId,
        };
      }
    }
    if (!baseline.has(logicalId)) return { state: "unbound" };
    return { state: "authoritative", physicalId: baseline.get(logicalId)! };
  }

  private getOwnedOverlay(token: SpatialSkeletonLogicalIdOverlayToken) {
    const overlay = this.overlays.get(token.intentId);
    return overlay?.token.generation === token.generation ? overlay : undefined;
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

function getOverlayKeys<NodeId, SegmentId>(
  overlay: LogicalIdOverlay<NodeId, SegmentId>,
): EffectiveIdKeys {
  return { nodes: overlay.nodeIds.keys(), segments: overlay.segmentIds.keys() };
}

function mapsEqual<Key, Value>(
  a: ReadonlyMap<Key, Value>,
  b: ReadonlyMap<Key, Value>,
) {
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
