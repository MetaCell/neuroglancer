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
 * @file Builds the preview as retained history plus each active intent's delta
 * in order, and shows it in one step.
 */

import type {
  SpatialSkeletonAuthoritativeReconciliation,
  SpatialSkeletonEditTypes,
  SpatialSkeletonPreviewInspectionSeed,
  SpatialSkeletonPreviewIntentDelta,
  SpatialSkeletonPreviewUiHints,
} from "#src/skeleton/edit_queue/api.js";
import type { CompleteSkeleton } from "#src/skeleton/edit_queue/complete_skeleton.js";
import type {
  SpatialSkeletonEditDelta,
  CompleteSkeletonSetEntry,
} from "#src/skeleton/edit_queue/complete_skeleton_edits.js";
import {
  applySpatialSkeletonEditDelta,
  materializeCompleteSkeletonSet,
  ownsPhysicalSpatialSkeletonSegment,
  remapCompleteSkeletonSet,
  SpatialSkeletonEditValidationError,
  CompleteSkeletonSet,
} from "#src/skeleton/edit_queue/complete_skeleton_edits.js";
import { SpatialSkeletonEditPreviewError } from "#src/skeleton/edit_queue/edit_errors.js";
import type {
  SpatialSkeletonAuthoritativeUpdate,
  SpatialSkeletonPreviewHook,
  SpatialSkeletonIntentPreviewsListener,
  SpatialSkeletonIntentPreview,
  SpatialSkeletonPreviewRollbackReplayRequest,
} from "#src/skeleton/edit_queue/engine_hooks.js";
import type {
  SpatialSkeletonLogicalIdOverlayToken,
  SpatialSkeletonLogicalIdMapUpdate,
  SpatialSkeletonLogicalNodeHandle,
  SpatialSkeletonLogicalResourceHandle,
  SpatialSkeletonLogicalSegmentHandle,
} from "#src/skeleton/edit_queue/logical_id_map.js";
import {
  SpatialSkeletonLogicalIdMap,
  spatialSkeletonLogicalNode,
  spatialSkeletonLogicalSegment,
} from "#src/skeleton/edit_queue/logical_id_map.js";
import type {
  SegmentVisibilityState,
  SpatialSkeletonPreviewUiHintHook,
} from "#src/skeleton/edit_queue/preview_ui_hints.js";
import {
  applySpatialSkeletonPreviewUiHints,
  cloneSpatialSkeletonPreviewUiHints,
  mergeSpatialSkeletonPreviewUiHints,
} from "#src/skeleton/edit_queue/preview_ui_hints.js";
import { bigintCompare } from "#src/util/bigint.js";

/** The physical id shown for one logical segment. */
export interface SpatialSkeletonDisplayPhysicalAlias {
  readonly segmentId: bigint;
  readonly segment: SpatialSkeletonLogicalSegmentHandle;
  /** False while the physical id exists only in the preview. */
  readonly authoritative: boolean;
}

/** Only the target that staged it accepts it back. */
export type SpatialSkeletonStagedPreview = object;

/** The store and display changes of one preview. */
export interface SpatialSkeletonPreviewChangeRequest {
  /** `undefined` removes a skeleton. */
  readonly snapshots: ReadonlyMap<bigint, CompleteSkeleton | undefined>;
  readonly expectedGenerations: ReadonlyMap<bigint, number>;
  /** Confirmed deletions advance generations even for already-absent snapshots. */
  readonly retiredSegmentIds: ReadonlySet<bigint>;
  /** Sorted by segment id. */
  readonly physicalAliases: readonly SpatialSkeletonDisplayPhysicalAlias[];
  readonly provisionalNodeIds: readonly bigint[];
  readonly removedPendingEditIntentId?: number;
}

/** The store and display that a preview is shown in. */
export interface SpatialSkeletonPreviewTarget {
  getSnapshot(segmentId: bigint): CompleteSkeleton | undefined;
  getSegmentGeneration(segmentId: bigint): number;
  runDisplayTransaction<T>(
    callback: () => T,
    reportNotificationError?: (error: unknown) => void,
  ): T;
  /** Returns `undefined` if a segment no longer has its expected generation. */
  stage(
    request: SpatialSkeletonPreviewChangeRequest,
  ): SpatialSkeletonStagedPreview | undefined;
  /** Returns false if the store or display changed since `stage`. */
  apply(staged: SpatialSkeletonStagedPreview): boolean;
  finishApply(staged: SpatialSkeletonStagedPreview): void;
}

interface SpatialSkeletonPreviewEditTypes extends SpatialSkeletonEditTypes {
  readonly preview: SpatialSkeletonPreviewIntentDelta;
  readonly inversePreview: SpatialSkeletonEditDelta;
  readonly reconciliation: SpatialSkeletonAuthoritativeReconciliation;
}

/** A complete datasource read, keyed by physical id, that may replace confirmed skeletons. */
export interface SpatialSkeletonAuthoritativeReadSnapshot {
  readonly segmentId: bigint;
  readonly snapshot: CompleteSkeleton | undefined;
}

export interface SpatialSkeletonAuthoritativeReadOptions {
  /** Generations captured when the underlying GET began. */
  readonly expectedGenerations: ReadonlyMap<bigint, number>;
}

export interface SpatialSkeletonEditPreviewOptions {
  readonly uiHints?: SpatialSkeletonPreviewUiHintHook;
  readonly onAuxiliaryError?: (error: unknown) => void;
}

interface IntentPreview {
  readonly intentId: number;
  readonly preview: SpatialSkeletonPreviewIntentDelta;
  readonly mappingToken?: SpatialSkeletonLogicalIdOverlayToken;
  readonly inverseDelta: SpatialSkeletonEditDelta;
  readonly rollbackSegmentVisibilityState?: ReadonlyMap<
    string,
    SegmentVisibilityState
  >;
}

type IntentPreviewInput = Omit<IntentPreview, "mappingToken" | "inverseDelta">;

type PhysicalSegments = ReturnType<typeof materializeCompleteSkeletonSet>;

/** The active intents replayed over history, before the store and display are read. */
interface ReducedPreviewState {
  readonly generation: number;
  /** Generation of the live id map from which this state was derived. */
  readonly expectedMappingGeneration: number;
  readonly idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>;
  readonly activeIntents: Map<number, IntentPreview>;
  readonly retainedHistoryWorkspace: CompleteSkeletonSet;
  readonly previewedWorkspace: CompleteSkeletonSet;
  /** History segments that an active delta reads. */
  readonly candidateBaselinePhysical: PhysicalSegments;
  readonly historyPhysical: PhysicalSegments;
  readonly nextPhysical: PhysicalSegments;
}

interface StagedPreviewState {
  readonly generation: number;
  readonly expectedMappingGeneration: number;
  readonly request: SpatialSkeletonPreviewChangeRequest;
  readonly idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>;
  readonly activeIntents: Map<number, IntentPreview>;
  readonly retainedHistoryWorkspace: CompleteSkeletonSet;
  readonly previewedWorkspace: CompleteSkeletonSet;
  readonly staged: SpatialSkeletonStagedPreview;
}

interface ReduceStateOptions<T extends SpatialSkeletonPreviewEditTypes> {
  readonly activeIntents: ReadonlyMap<number, IntentPreviewInput>;
  /** A private clone that this call may change. */
  readonly idMap?: SpatialSkeletonLogicalIdMap<bigint, bigint>;
  readonly retainedHistoryWorkspace?: CompleteSkeletonSet;
  readonly precedingPreviews?: readonly SpatialSkeletonIntentPreview<T>[];
  readonly rebaseActivePreview?: SpatialSkeletonAuthoritativeUpdate<T>["rebaseActivePreview"];
}

interface StageReducedOptions {
  /** History snapshots that this application must show. */
  readonly showHistorySegmentIds?: readonly bigint[];
  /** Deletions whose generation advances although no preview shows them. */
  readonly retiredSegmentIds?: ReadonlySet<bigint>;
  readonly removedPendingEditIntentId?: number;
  readonly acceptedGenerations?: ReadonlyMap<bigint, number>;
}

function getRollbackUiHints({
  preview,
  rollbackSegmentVisibilityState,
}: IntentPreview): SpatialSkeletonPreviewUiHints | undefined {
  const hints = preview.rollbackUiHints;
  if (
    rollbackSegmentVisibilityState === undefined ||
    hints?.segmentVisibility === undefined
  ) {
    return hints;
  }
  // Use the current hints, which may have changed during a rebase.
  return {
    ...hints,
    segmentVisibility: hints.segmentVisibility.map((hint) => {
      if (!hint.restoreVisibilityState || !("segment" in hint)) {
        return hint;
      }
      const visibilityState = rollbackSegmentVisibilityState.get(
        hint.segment.logicalId,
      );
      return visibilityState === undefined
        ? hint
        : { ...hint, ...visibilityState };
    }),
  };
}

function cloneBindings(
  update: SpatialSkeletonLogicalIdMapUpdate<bigint, bigint> | undefined,
): SpatialSkeletonLogicalIdMapUpdate<bigint, bigint> | undefined {
  if (update === undefined) return undefined;
  const nodes = update.nodes?.map(
    ([handle, physicalId]) =>
      [Object.freeze({ ...handle }), physicalId] as const,
  );
  const segments = update.segments?.map(
    ([handle, physicalId]) =>
      [Object.freeze({ ...handle }), physicalId] as const,
  );
  return Object.freeze({
    ...(nodes === undefined ? {} : { nodes: Object.freeze(nodes) }),
    ...(segments === undefined ? {} : { segments: Object.freeze(segments) }),
  });
}

function hasBindings(
  update: SpatialSkeletonLogicalIdMapUpdate<bigint, bigint> | undefined,
) {
  return (
    (update?.nodes?.length ?? 0) !== 0 || (update?.segments?.length ?? 0) !== 0
  );
}

function validatePhysicalBindings(
  update: SpatialSkeletonLogicalIdMapUpdate<bigint, bigint> | undefined,
  context: string,
) {
  for (const [, physicalId] of [
    ...(update?.nodes ?? []),
    ...(update?.segments ?? []),
  ]) {
    if (physicalId === 0n) {
      throw new SpatialSkeletonEditValidationError(
        `${context} requires nonzero ids; received ${physicalId}.`,
      );
    }
  }
}

function bindingEntriesEqual(
  actual: readonly (readonly [string, bigint])[],
  expected:
    | readonly (readonly [
        SpatialSkeletonLogicalNodeHandle | SpatialSkeletonLogicalSegmentHandle,
        bigint,
      ])[]
    | undefined,
) {
  const expectedMap = new Map(
    (expected ?? []).map(([handle, physicalId]) => [
      handle.logicalId,
      physicalId,
    ]),
  );
  return (
    actual.length === expectedMap.size &&
    actual.every(([logicalId, physicalId]) =>
      Object.is(expectedMap.get(logicalId), physicalId),
    )
  );
}

function normalizePreview(
  preview: SpatialSkeletonPreviewIntentDelta,
): SpatialSkeletonPreviewIntentDelta {
  const inspectionSeed =
    preview.inspectionSeed === undefined
      ? undefined
      : Object.freeze({
          segments: Object.freeze(
            preview.inspectionSeed.segments.map(
              ({ segment, skeleton: snapshot }) =>
                Object.freeze({
                  segment: Object.freeze({ ...segment }),
                  skeleton: snapshot,
                }),
            ),
          ),
          authoritativeBindings: cloneBindings(
            preview.inspectionSeed.authoritativeBindings,
          )!,
          expectedCacheGenerations: new Map(
            preview.inspectionSeed.expectedCacheGenerations,
          ),
        });
  return Object.freeze({
    delta: preview.delta,
    ...(inspectionSeed === undefined ? {} : { inspectionSeed }),
    ...(preview.provisionalBindings === undefined
      ? {}
      : { provisionalBindings: cloneBindings(preview.provisionalBindings) }),
    ...(preview.uiHints === undefined
      ? {}
      : {
          uiHints: cloneSpatialSkeletonPreviewUiHints(preview.uiHints),
        }),
    ...(preview.rollbackUiHints === undefined
      ? {}
      : {
          rollbackUiHints: cloneSpatialSkeletonPreviewUiHints(
            preview.rollbackUiHints,
          ),
        }),
  });
}

function sortedIntentPreviews<T extends SpatialSkeletonPreviewEditTypes>(
  intentPreviews: readonly SpatialSkeletonIntentPreview<T>[],
) {
  return [...intentPreviews].sort(
    (first, second) => first.intentId - second.intentId,
  );
}

function getPreviewSegmentHandles(
  delta: SpatialSkeletonEditDelta,
): readonly SpatialSkeletonLogicalSegmentHandle[] {
  switch (delta.kind) {
    case "add":
    case "move":
    case "delete":
    case "reroot":
    case "node-attributes":
    case "restore-delete":
    case "restore-topology":
      return [delta.segment];
    case "split":
      return [delta.sourceSegment, delta.downstreamSegment];
    case "merge":
      return [delta.firstSegment, delta.secondSegment, delta.resultSegment];
    case "join-split":
      return [
        delta.sourceSegment,
        delta.downstreamSegment,
        delta.resultSegment,
      ];
    case "unmerge":
      return [delta.mergedSegment, delta.firstSegment, delta.secondSegment];
  }
}

function selectWorkspaceSegments(
  workspace: CompleteSkeletonSet,
  handles: Iterable<SpatialSkeletonLogicalSegmentHandle>,
) {
  const keys = new Set([...handles].map(({ logicalId }) => logicalId));
  return new CompleteSkeletonSet(
    workspace.segments.filter(({ segment }) => keys.has(segment.logicalId)),
  );
}

export class SpatialSkeletonEditPreview<
  T extends SpatialSkeletonPreviewEditTypes = SpatialSkeletonPreviewEditTypes,
> implements SpatialSkeletonPreviewHook<T> {
  private idMapValue: SpatialSkeletonLogicalIdMap<bigint, bigint>;
  private retainedHistoryWorkspaceValue: CompleteSkeletonSet;
  private previewedWorkspaceValue: CompleteSkeletonSet;
  private retainedHistorySegmentKeys = new Set<string>();
  private activeIntents = new Map<number, IntentPreview>();
  private appliedGenerations = new Map<bigint, number>();
  private preparedPreviews = new Map<
    number,
    {
      readonly preview: SpatialSkeletonPreviewIntentDelta;
      readonly inspectionSeed: SpatialSkeletonPreviewInspectionSeed | undefined;
      readonly reduced: ReducedPreviewState;
      /** Store generations of the segments that `reduced` shows, when it was prepared. */
      readonly segmentGenerations: ReadonlyMap<bigint, number>;
    }
  >();
  private generationValue = 0;
  private readonly physicalNodeHandles = new Map<
    bigint,
    SpatialSkeletonLogicalNodeHandle
  >();
  private readonly physicalSegmentHandles = new Map<
    bigint,
    SpatialSkeletonLogicalSegmentHandle
  >();
  private readonly intentPreviewListeners = new Set<
    SpatialSkeletonIntentPreviewsListener<T>
  >();

  constructor(
    private readonly target: SpatialSkeletonPreviewTarget,
    private readonly options: SpatialSkeletonEditPreviewOptions = {},
  ) {
    this.idMapValue = new SpatialSkeletonLogicalIdMap<bigint, bigint>();
    this.retainedHistoryWorkspaceValue = new CompleteSkeletonSet([]);
    this.previewedWorkspaceValue = new CompleteSkeletonSet([]);
  }

  get generation() {
    return this.generationValue;
  }

  get retainedHistoryWorkspace() {
    return this.retainedHistoryWorkspaceValue;
  }

  get previewedWorkspace() {
    return this.previewedWorkspaceValue;
  }

  get mappingGeneration() {
    return this.idMapValue.generation;
  }

  subscribeIntentPreviews(listener: SpatialSkeletonIntentPreviewsListener<T>) {
    this.intentPreviewListeners.add(listener);
    return () => this.intentPreviewListeners.delete(listener);
  }

  resolveNode(handle: SpatialSkeletonLogicalNodeHandle) {
    return this.idMapValue.resolveNode(handle);
  }

  getOrCreateNodeHandle(nodeId: bigint) {
    return this.getOrCreateNodeHandles([nodeId]).get(nodeId)!;
  }

  getOrCreateNodeHandles(nodeIds: readonly bigint[]) {
    const uniqueNodeIds: bigint[] = [];
    const requestedNodeIds = new Set<bigint>();
    // Validate every id first so that a bad batch binds nothing.
    for (const nodeId of nodeIds) {
      if (nodeId === 0n) {
        throw new RangeError(
          `A spatial skeleton node identity requires a nonzero id; received ${nodeId}.`,
        );
      }
      if (requestedNodeIds.has(nodeId)) continue;
      requestedNodeIds.add(nodeId);
      uniqueNodeIds.push(nodeId);
    }

    const result = new Map<bigint, SpatialSkeletonLogicalNodeHandle>();
    const unresolvedNodeIds: bigint[] = [];
    for (const nodeId of uniqueNodeIds) {
      const existing = this.physicalNodeHandles.get(nodeId);
      // A retired physical id keeps its first logical handle, so older history still finds the survivor.
      if (existing === undefined) {
        unresolvedNodeIds.push(nodeId);
      } else {
        result.set(nodeId, existing);
      }
    }

    const mappedNodes = this.idMapValue.findFirstNodes(unresolvedNodeIds);
    const newBindings: Array<
      readonly [SpatialSkeletonLogicalNodeHandle, bigint]
    > = [];
    for (const nodeId of unresolvedNodeIds) {
      const mapped = mappedNodes.get(nodeId);
      const handle =
        mapped ??
        this.createFreshAuthoritativeNodeHandle(this.idMapValue, nodeId);
      result.set(nodeId, handle);
      if (mapped === undefined) newBindings.push([handle, nodeId]);
    }
    if (newBindings.length !== 0) {
      this.idMapValue.bindNodes(newBindings);
    }
    for (const [nodeId, handle] of result) {
      this.physicalNodeHandles.set(nodeId, handle);
    }
    return result;
  }

  getOrCreateSegmentHandle(segmentId: bigint) {
    if (segmentId === 0n) {
      throw new RangeError(
        `A spatial skeleton segment identity requires a nonzero id; received ${segmentId}.`,
      );
    }
    const retainedOwner =
      this.previewedWorkspaceValue.segments.find(
        ({ segment }) => this.idMapValue.resolveSegment(segment) === segmentId,
      )?.segment ??
      this.retainedHistoryWorkspaceValue.segments.find(
        ({ segment }) =>
          this.idMapValue.resolveAuthoritativeSegment(segment) === segmentId,
      )?.segment;
    if (retainedOwner !== undefined) {
      this.physicalSegmentHandles.set(segmentId, retainedOwner);
      return retainedOwner;
    }
    const existing = this.physicalSegmentHandles.get(segmentId);
    if (existing !== undefined) return existing;
    const mapped = this.idMapValue.findSegments(segmentId).at(0);
    const handle =
      mapped ??
      this.createFreshAuthoritativeSegmentHandle(this.idMapValue, segmentId);
    if (mapped === undefined) this.idMapValue.bindSegment(handle, segmentId);
    this.physicalSegmentHandles.set(segmentId, handle);
    return handle;
  }

  resolveSegment(handle: SpatialSkeletonLogicalSegmentHandle) {
    return this.idMapValue.resolveSegment(handle);
  }

  resolveAuthoritativeNode(handle: SpatialSkeletonLogicalNodeHandle) {
    return this.idMapValue.resolveAuthoritativeNode(handle);
  }

  resolveAuthoritativeSegment(handle: SpatialSkeletonLogicalSegmentHandle) {
    return this.idMapValue.resolveAuthoritativeSegment(handle);
  }

  resolveNodeTarget(handle: SpatialSkeletonLogicalNodeHandle) {
    return this.idMapValue.resolveNodeTarget(handle);
  }

  resolveSegmentTarget(handle: SpatialSkeletonLogicalSegmentHandle) {
    return this.idMapValue.resolveSegmentTarget(handle);
  }

  getProtectedSegmentIds() {
    return Object.freeze([
      ...materializeCompleteSkeletonSet(
        this.previewedWorkspaceValue,
        this.idMapValue,
      ).keys(),
    ]);
  }

  ownsAuthoritativeReadSegment(segmentId: bigint) {
    return (
      this.retainedHistoryWorkspaceValue.segments.some(
        ({ segment }) =>
          this.idMapValue.resolveAuthoritativeSegment(segment) === segmentId,
      ) ||
      ownsPhysicalSpatialSkeletonSegment(
        this.previewedWorkspaceValue,
        this.idMapValue,
        segmentId,
      )
    );
  }

  setRetainedHistoryPreviews(
    previews: readonly SpatialSkeletonPreviewIntentDelta[],
  ) {
    const nextKeys = new Set(
      previews.flatMap(({ delta }) =>
        getPreviewSegmentHandles(delta).map(({ logicalId }) => logicalId),
      ),
    );
    // History replay may evict a segment that an unresolved active intent still needs.
    for (const { preview } of this.activeIntents.values()) {
      for (const { logicalId } of getPreviewSegmentHandles(preview.delta)) {
        nextKeys.add(logicalId);
      }
    }
    if (
      nextKeys.size === this.retainedHistorySegmentKeys.size &&
      [...nextKeys].every((key) => this.retainedHistorySegmentKeys.has(key))
    ) {
      return;
    }
    this.retainedHistorySegmentKeys = nextKeys;
    this.retainedHistoryWorkspaceValue = new CompleteSkeletonSet(
      this.retainedHistoryWorkspaceValue.segments.filter(({ segment }) =>
        nextKeys.has(segment.logicalId),
      ),
    );
    const ownedSegmentIds = new Set([
      ...materializeCompleteSkeletonSet(
        this.previewedWorkspaceValue,
        this.idMapValue,
      ).keys(),
      ...materializeCompleteSkeletonSet(
        this.retainedHistoryWorkspaceValue,
        this.idMapValue.clone(0),
      ).keys(),
    ]);
    for (const segmentId of this.appliedGenerations.keys()) {
      if (!ownedSegmentIds.has(segmentId)) {
        this.appliedGenerations.delete(segmentId);
      }
    }
    ++this.generationValue;
  }

  preparePreview(intentId: number, preview: SpatialSkeletonPreviewIntentDelta) {
    if (
      this.activeIntents.has(intentId) ||
      this.preparedPreviews.has(intentId)
    ) {
      throw new SpatialSkeletonEditPreviewError(
        `Preview intent ${intentId} has already been prepared or staged.`,
      );
    }
    // Only preparation and staging read the seed, so the stored preview leaves it out.
    const { inspectionSeed, ...storedPreview } = normalizePreview(preview);
    const normalized: SpatialSkeletonPreviewIntentDelta =
      Object.freeze(storedPreview);
    const reduced = this.reduceWithPreview(
      intentId,
      normalized,
      inspectionSeed,
    );
    const segmentGenerations = new Map<bigint, number>();
    for (const physical of [
      reduced.candidateBaselinePhysical,
      reduced.historyPhysical,
      reduced.nextPhysical,
    ]) {
      for (const segmentId of physical.keys()) {
        segmentGenerations.set(
          segmentId,
          this.target.getSegmentGeneration(segmentId),
        );
      }
    }
    this.preparedPreviews.set(intentId, {
      preview: normalized,
      inspectionSeed,
      reduced,
      segmentGenerations,
    });
    return Object.freeze({
      preview: normalized,
      inversePreview: reduced.activeIntents.get(intentId)!.inverseDelta,
    });
  }

  private reduceWithPreview(
    intentId: number,
    preview: SpatialSkeletonPreviewIntentDelta,
    inspectionSeed: SpatialSkeletonPreviewInspectionSeed | undefined,
  ) {
    const seeded = this.prepareInspectionSeed(inspectionSeed);
    const active = new Map<number, IntentPreviewInput>(this.activeIntents);
    active.set(intentId, { intentId, preview });
    return this.reduceState({
      activeIntents: active,
      idMap: seeded.idMap,
      retainedHistoryWorkspace: seeded.retainedHistoryWorkspace,
    });
  }

  discardPrepared(intentId: number) {
    this.preparedPreviews.delete(intentId);
  }

  /** Applies fresh reads, then replays the active intents on top. */
  applyAuthoritativeRead(
    snapshots: Iterable<SpatialSkeletonAuthoritativeReadSnapshot>,
    options: SpatialSkeletonAuthoritativeReadOptions,
  ) {
    const normalized = this.normalizeAuthoritativeReadSnapshots(snapshots);
    if (normalized.length === 0) return false;
    if (!this.authoritativeReadGenerationsAreCurrent(normalized, options)) {
      return false;
    }
    return this.applyNormalizedAuthoritativeRead(
      normalized,
      options.expectedGenerations,
    );
  }

  stagePreview(intentId: number) {
    const pending = this.preparedPreviews.get(intentId);
    if (pending === undefined) {
      throw new SpatialSkeletonEditPreviewError(
        `Preview intent ${intentId} was staged before it was prepared.`,
      );
    }
    const { preview, inspectionSeed } = pending;
    let reduced = pending.reduced;
    if (
      reduced.generation !== this.generationValue ||
      reduced.expectedMappingGeneration !== this.idMapValue.generation
    ) {
      reduced = this.reduceWithPreview(intentId, preview, inspectionSeed);
    } else {
      for (const [segmentId, generation] of pending.segmentGenerations) {
        if (this.target.getSegmentGeneration(segmentId) !== generation) {
          throw new SpatialSkeletonEditPreviewError(
            "A stale staged spatial skeleton preview cannot be applied.",
          );
        }
      }
    }
    const state = this.stageReduced(reduced, {
      acceptedGenerations: inspectionSeed?.expectedCacheGenerations,
      removedPendingEditIntentId: intentId,
    });
    const rollbackSegmentVisibilityState =
      this.captureRollbackSegmentVisibilityState(
        preview.rollbackUiHints,
        state.idMap,
      );
    if (rollbackSegmentVisibilityState !== undefined) {
      state.activeIntents.set(intentId, {
        ...state.activeIntents.get(intentId)!,
        rollbackSegmentVisibilityState,
      });
    }
    this.applyStagedState(state, {
      uiHints: preview.uiHints,
    });
    this.preparedPreviews.delete(intentId);
  }

  private captureRollbackSegmentVisibilityState(
    hints: SpatialSkeletonPreviewUiHints | undefined,
    idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
  ): IntentPreview["rollbackSegmentVisibilityState"] {
    const uiHintHook = this.options.uiHints;
    if (uiHintHook?.readSegmentVisibilityState === undefined) return undefined;
    try {
      let visibilityStateByHandle:
        | Map<string, SegmentVisibilityState>
        | undefined;
      for (const hint of hints?.segmentVisibility ?? []) {
        if (!hint.restoreVisibilityState || !("segment" in hint)) continue;
        const { segment } = hint;
        const segmentId = idMap.resolveSegment(segment);
        if (segmentId === undefined) continue;
        const { visible, temporaryVisible, starred } =
          uiHintHook.readSegmentVisibilityState(segmentId);
        (visibilityStateByHandle ??= new Map()).set(segment.logicalId, {
          visible,
          temporaryVisible,
          starred,
        });
      }
      return visibilityStateByHandle;
    } catch (error) {
      this.reportAuxiliaryError(error);
      return undefined;
    }
  }

  rollbackAndReplay(request: SpatialSkeletonPreviewRollbackReplayRequest<T>) {
    const active = new Map(this.activeIntents);
    const removedIntents: IntentPreview[] = [];
    for (const { intentId } of request.rollbackIntents) {
      const removed = active.get(intentId);
      if (removed !== undefined) {
        removedIntents.push(removed);
        active.delete(intentId);
      }
      this.preparedPreviews.delete(intentId);
    }
    let replayChanged = false;
    for (const intentPreview of sortedIntentPreviews(request.replayIntents)) {
      const { intentId } = intentPreview;
      const existing = active.get(intentId);
      if (existing?.preview === intentPreview.preview) continue;
      replayChanged = true;
      active.set(intentId, {
        intentId,
        preview: intentPreview.preview,
        inverseDelta: intentPreview.inversePreview,
        rollbackSegmentVisibilityState:
          existing?.rollbackSegmentVisibilityState,
      });
    }
    if (removedIntents.length === 0 && !replayChanged) return;
    const restoredHistorySegmentIds = new Set<bigint>();
    for (const { preview } of removedIntents) {
      for (const handle of getPreviewSegmentHandles(preview.delta)) {
        const segmentId = this.idMapValue.resolveAuthoritativeSegment(handle);
        if (segmentId !== undefined) restoredHistorySegmentIds.add(segmentId);
      }
    }
    const state = this.stageState({
      activeIntents: active,
      showHistorySegmentIds: [...restoredHistorySegmentIds],
    });
    const rollbackUiHints = mergeSpatialSkeletonPreviewUiHints(
      removedIntents
        .sort((first, second) => second.intentId - first.intentId)
        .map(getRollbackUiHints),
    );
    this.applyStagedState(state, {
      uiHints: rollbackUiHints,
      // Resolves the rolled-back handles, which the applied idMap no longer holds.
      fallbackUiHintMappings: this.idMapValue,
    });
  }

  applyAuthoritative(update: SpatialSkeletonAuthoritativeUpdate<T>) {
    const { intentId } = update;
    const committed = this.activeIntents.get(intentId);
    if (committed === undefined) {
      throw new SpatialSkeletonEditPreviewError(
        `Cannot reconcile preview intent ${intentId} because it is not active.`,
      );
    }

    validatePhysicalBindings(
      update.reconciliation.bindings,
      "Authoritative spatial skeleton reconciliation",
    );

    // Finalized before binding, which maps both merge sources to one survivor.
    const preBindingMappings = this.idMapValue.clone(intentId);
    let nextBaseline = this.retainedHistoryWorkspaceValue;
    const finalizedDelta =
      update.reconciliation.finalizedPreviewDelta ?? committed.preview.delta;
    const finalizedPreview =
      finalizedDelta === committed.preview.delta
        ? committed.preview
        : Object.freeze({ ...committed.preview, delta: finalizedDelta });
    const promoted = applySpatialSkeletonEditDelta(
      nextBaseline,
      finalizedDelta,
      preBindingMappings,
    );
    nextBaseline = promoted.edit;
    const finalizedInverse = promoted.inverseDelta;
    const finalizedIntentPreview = Object.freeze({
      intentId,
      preview: finalizedPreview,
      inversePreview: finalizedInverse,
    });

    const idMap = this.idMapValue.clone();
    const nodeRemappings = new Map<bigint, bigint>();
    const segmentRemappings = new Map<bigint, bigint>();
    const bindingRemappings = [
      [update.reconciliation.bindings?.nodes, nodeRemappings],
      [update.reconciliation.bindings?.segments, segmentRemappings],
    ] as const;
    for (const [bindings, remappings] of bindingRemappings) {
      for (const [handle, physicalId] of bindings ?? []) {
        const previous = preBindingMappings.resolve(handle);
        if (previous !== undefined && previous !== physicalId) {
          remappings.set(previous, physicalId);
        }
      }
    }

    if (committed.mappingToken === undefined) {
      idMap.apply(update.reconciliation.bindings ?? {});
    } else if (
      !idMap.commit(committed.mappingToken, update.reconciliation.bindings)
    ) {
      throw new SpatialSkeletonEditPreviewError(
        `Preview intent ${intentId} lost its provisional identity overlay.`,
      );
    }

    nextBaseline = remapCompleteSkeletonSet(
      nextBaseline,
      nodeRemappings,
      segmentRemappings,
    );

    const active = new Map<number, IntentPreview>();
    for (const intentPreview of sortedIntentPreviews(update.activePreviews)) {
      active.set(intentPreview.intentId, {
        intentId: intentPreview.intentId,
        preview: intentPreview.preview,
        inverseDelta: intentPreview.inversePreview,
        rollbackSegmentVisibilityState: this.activeIntents.get(
          intentPreview.intentId,
        )?.rollbackSegmentVisibilityState,
      });
    }
    this.reconcileMappingOverlays(idMap, active);
    const retiredSegmentIds = new Set(
      update.reconciliation.retiredSegmentIds ?? [],
    );
    for (const resource of update.reconciliation.retiredResources ?? []) {
      const segmentId = this.retireAuthoritativeBinding(idMap, resource);
      if (segmentId !== undefined) retiredSegmentIds.add(segmentId);
    }

    const state = this.stageState({
      activeIntents: active,
      idMap,
      retainedHistoryWorkspace: nextBaseline,
      retiredSegmentIds,
      showHistorySegmentIds: [
        ...materializeCompleteSkeletonSet(
          selectWorkspaceSegments(
            nextBaseline,
            getPreviewSegmentHandles(finalizedDelta),
          ),
          idMap.clone(0),
        ).keys(),
      ],
      precedingPreviews: [finalizedIntentPreview],
      rebaseActivePreview: update.rebaseActivePreview,
    });
    // A remap follows the shown id, so an earlier creation never remaps a later Redo's node.
    for (const [bindings, remappings] of bindingRemappings) {
      remappings.clear();
      for (const [handle] of bindings ?? []) {
        const before = this.idMapValue.resolve(handle);
        const after = state.idMap.resolve(handle);
        if (before !== undefined && after !== undefined && before !== after) {
          remappings.set(before, after);
        }
      }
    }
    // A rebased Undo may restore a merge's other side, so remap to the final preview's owners.
    for (const { segment } of this.previewedWorkspaceValue.segments) {
      if (state.previewedWorkspace.getSegment(segment) === undefined) continue;
      const before = this.idMapValue.resolveSegment(segment);
      const after = state.idMap.resolveSegment(segment);
      if (before !== undefined && after !== undefined && before !== after) {
        segmentRemappings.set(before, after);
      }
    }
    this.applyStagedState(state, {
      uiHints: update.reconciliation.uiHints,
      nodeIdRemappings: nodeRemappings,
      segmentIdRemappings: segmentRemappings,
    });
    this.preparedPreviews.delete(intentId);
    return finalizedIntentPreview;
  }

  private normalizeAuthoritativeReadSnapshots(
    snapshots: Iterable<SpatialSkeletonAuthoritativeReadSnapshot>,
  ) {
    const bySegmentId = new Map<
      bigint,
      SpatialSkeletonAuthoritativeReadSnapshot
    >();
    for (const { segmentId, snapshot } of snapshots) {
      if (segmentId === 0n) {
        throw new SpatialSkeletonEditValidationError(
          `An authoritative spatial skeleton read has invalid segment id ${segmentId}.`,
        );
      }
      if (bySegmentId.has(segmentId)) {
        throw new SpatialSkeletonEditValidationError(
          `An authoritative spatial skeleton read contains duplicate segment ${segmentId}.`,
        );
      }
      bySegmentId.set(segmentId, Object.freeze({ segmentId, snapshot }));
    }
    return Object.freeze([...bySegmentId.values()]);
  }

  private authoritativeReadGenerationsAreCurrent(
    snapshots: readonly SpatialSkeletonAuthoritativeReadSnapshot[],
    options: SpatialSkeletonAuthoritativeReadOptions,
  ) {
    for (const { segmentId } of snapshots) {
      if (
        options.expectedGenerations.get(segmentId) !==
        this.target.getSegmentGeneration(segmentId)
      ) {
        return false;
      }
    }
    return true;
  }

  private applyNormalizedAuthoritativeRead(
    snapshots: readonly SpatialSkeletonAuthoritativeReadSnapshot[],
    acceptedGenerations: ReadonlyMap<bigint, number>,
  ) {
    const idMap = this.idMapValue.clone();
    let retainedHistoryWorkspace = this.retainedHistoryWorkspaceValue;
    const baselineByPhysical = materializeCompleteSkeletonSet(
      retainedHistoryWorkspace,
      idMap.clone(0),
    );
    const previewedByPhysical = materializeCompleteSkeletonSet(
      this.previewedWorkspaceValue,
      idMap,
    );
    const changes: Array<{
      readonly segment: SpatialSkeletonLogicalSegmentHandle;
      readonly skeleton: CompleteSkeleton | undefined;
    }> = [];

    for (const { segmentId, snapshot } of snapshots) {
      const baselineEntry = baselineByPhysical.get(segmentId);
      const previewedEntry = previewedByPhysical.get(segmentId);
      if (
        baselineEntry === undefined &&
        previewedEntry !== undefined &&
        this.activeIntents.size !== 0
      ) {
        throw new SpatialSkeletonEditPreviewError(
          `Cannot apply an ordinary read for active-only segment ${segmentId} before its creating intent settles.`,
        );
      }

      const segment =
        baselineEntry?.segment ??
        previewedEntry?.segment ??
        idMap.findSegments(segmentId).at(-1) ??
        this.createFreshAuthoritativeSegmentHandle(idMap, segmentId);
      if (idMap.resolveAuthoritativeSegment(segment) === undefined) {
        idMap.bindSegment(segment, segmentId);
      }
      if (idMap.resolveAuthoritativeSegment(segment) !== segmentId) {
        throw new SpatialSkeletonEditPreviewError(
          `Logical segment ${segment.logicalId} no longer resolves to authoritative read segment ${segmentId}.`,
        );
      }

      changes.push({ segment, skeleton: snapshot });
    }

    retainedHistoryWorkspace = retainedHistoryWorkspace.withChanges(changes);
    const state = this.stageState({
      activeIntents: this.activeIntents,
      idMap,
      retainedHistoryWorkspace,
      showHistorySegmentIds: snapshots.map(({ segmentId }) => segmentId),
      acceptedGenerations,
    });
    this.applyStagedState(state);
    // A read already shown advances no generation, but the preview still records the one it saw.
    const generations = new Map(this.appliedGenerations);
    for (const { segmentId } of snapshots) {
      generations.set(segmentId, this.target.getSegmentGeneration(segmentId));
    }
    this.appliedGenerations = generations;
    return true;
  }

  private createFreshAuthoritativeSegmentHandle(
    idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
    segmentId: bigint,
  ) {
    const base = `authority:${segmentId}`;
    for (let suffix = 0; ; ++suffix) {
      const handle = spatialSkeletonLogicalSegment(
        suffix === 0 ? base : `${base}:read:${suffix}`,
      );
      const current = idMap.resolveSegment(handle);
      if (current === undefined || current === segmentId) return handle;
    }
  }

  private createFreshAuthoritativeNodeHandle(
    idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
    nodeId: bigint,
  ) {
    const base = `authority:${nodeId}`;
    for (let suffix = 0; ; ++suffix) {
      const handle = spatialSkeletonLogicalNode(
        suffix === 0 ? base : `${base}:read:${suffix}`,
      );
      const current = idMap.resolveNode(handle);
      if (current === undefined || current === nodeId) return handle;
    }
  }

  private stageState(
    options: ReduceStateOptions<T> & StageReducedOptions,
  ): StagedPreviewState {
    return this.stageReduced(this.reduceState(options), options);
  }

  private reduceState(options: ReduceStateOptions<T>): ReducedPreviewState {
    const expectedMappingGeneration = this.idMapValue.generation;
    const idMap = options.idMap ?? this.idMapValue.clone();
    const active = new Map(options.activeIntents);
    this.reconcileMappingOverlays(idMap, active);
    const retainedHistoryWorkspace =
      options.retainedHistoryWorkspace ?? this.retainedHistoryWorkspaceValue;
    const ordered = [...active.values()].sort(
      (first, second) => first.intentId - second.intentId,
    );
    const activeSegmentHandles = ordered.flatMap(({ preview }) =>
      getPreviewSegmentHandles(preview.delta),
    );
    const activeBaseline = selectWorkspaceSegments(
      retainedHistoryWorkspace,
      activeSegmentHandles,
    );
    // Each provisional binding enters just before its delta, so a later Undo cannot move an earlier delta's inputs.
    const replayMappings = idMap.clone(0);
    const candidateBaselinePhysical = materializeCompleteSkeletonSet(
      activeBaseline,
      replayMappings,
    );
    const historyPhysical = materializeCompleteSkeletonSet(
      retainedHistoryWorkspace,
      replayMappings,
    );
    let previewedWorkspace = activeBaseline;
    const precedingPreviews = [...(options.precedingPreviews ?? [])];
    const reducedActive = new Map<number, IntentPreview>();
    for (let input of ordered) {
      const rebased = options.rebaseActivePreview?.(
        input.intentId,
        precedingPreviews,
      );
      if (rebased !== undefined) {
        input = { ...input, preview: normalizePreview(rebased) };
        active.set(input.intentId, input);
        // A corrected inverse can restore a merge's other side, so rebind it in this candidate only.
        const token = idMap.getOverlayToken(input.intentId);
        if (token !== undefined) idMap.rollback(token);
        this.reconcileMappingOverlays(idMap, active);
      }
      if (input.preview.provisionalBindings !== undefined) {
        replayMappings.stage(input.intentId, input.preview.provisionalBindings);
      }
      const applied = applySpatialSkeletonEditDelta(
        previewedWorkspace,
        input.preview.delta,
        replayMappings,
      );
      previewedWorkspace = applied.edit;
      reducedActive.set(input.intentId, {
        ...input,
        mappingToken: idMap.getOverlayToken(input.intentId),
        inverseDelta: applied.inverseDelta,
      });
      precedingPreviews.push({
        intentId: input.intentId,
        preview: input.preview,
        inversePreview: applied.inverseDelta,
      });
    }

    return Object.freeze({
      generation: this.generationValue,
      expectedMappingGeneration,
      idMap,
      activeIntents: reducedActive,
      retainedHistoryWorkspace,
      previewedWorkspace,
      candidateBaselinePhysical,
      historyPhysical,
      nextPhysical: materializeCompleteSkeletonSet(previewedWorkspace, idMap),
    });
  }

  private stageReduced(
    reduced: ReducedPreviewState,
    options: StageReducedOptions,
  ): StagedPreviewState {
    const { idMap, candidateBaselinePhysical, historyPhysical, nextPhysical } =
      reduced;
    const currentPhysical = materializeCompleteSkeletonSet(
      this.previewedWorkspaceValue,
      this.idMapValue,
    );
    const snapshots = new Map<bigint, CompleteSkeleton | undefined>();
    const showHistorySegmentIds = new Set(options.showHistorySegmentIds ?? []);
    const retiredSegmentIds = options.retiredSegmentIds ?? new Set<bigint>();
    const candidateSegmentIds = new Set([
      ...retiredSegmentIds,
      ...currentPhysical.keys(),
      ...candidateBaselinePhysical.keys(),
      ...nextPhysical.keys(),
      ...showHistorySegmentIds,
    ]);
    for (const segmentId of candidateSegmentIds) {
      const previewed = nextPhysical.get(segmentId);
      // A baseline segment that an active delta removed stays hidden, even when history holds it.
      const removedByActivePreview =
        previewed === undefined && candidateBaselinePhysical.has(segmentId);
      const desired =
        previewed?.skeleton ??
        (!removedByActivePreview &&
        (showHistorySegmentIds.has(segmentId) || currentPhysical.has(segmentId))
          ? historyPhysical.get(segmentId)?.skeleton
          : undefined);
      const visible = this.target.getSnapshot(segmentId);
      if (desired !== visible || retiredSegmentIds.has(segmentId)) {
        snapshots.set(segmentId, desired);
      }
    }

    const expectedGenerations = new Map<bigint, number>();
    for (const segmentId of snapshots.keys()) {
      const currentGeneration = this.target.getSegmentGeneration(segmentId);
      const appliedGeneration = this.appliedGenerations.get(segmentId);
      const currentSnapshot = this.target.getSnapshot(segmentId);
      // After eviction the preview may show its own snapshot again under the new generation.
      const isOwnedSnapshotInvalidation =
        currentSnapshot === undefined &&
        (currentPhysical.has(segmentId) ||
          historyPhysical.has(segmentId) ||
          retiredSegmentIds.has(segmentId));
      if (
        appliedGeneration !== undefined &&
        currentGeneration !== appliedGeneration &&
        options.acceptedGenerations?.get(segmentId) !== currentGeneration &&
        !isOwnedSnapshotInvalidation
      ) {
        throw new SpatialSkeletonEditPreviewError(
          `Spatial skeleton preview for segment ${segmentId} expected generation ${appliedGeneration}, found ${currentGeneration}.`,
        );
      }
      expectedGenerations.set(segmentId, currentGeneration);
    }

    // History keeps its physical aliases after the last active delta settles.
    const presentedPhysical = new Map(
      [...historyPhysical].filter(
        ([segmentId]) => !candidateBaselinePhysical.has(segmentId),
      ),
    );
    for (const [segmentId, segment] of nextPhysical) {
      presentedPhysical.set(segmentId, segment);
    }
    const physicalAliases: SpatialSkeletonDisplayPhysicalAlias[] = [];
    for (const [segmentId, { segment }] of presentedPhysical) {
      physicalAliases.push(
        Object.freeze({
          segmentId,
          segment,
          authoritative:
            idMap.resolveSegmentTarget(segment).state === "authoritative",
        }),
      );
    }
    physicalAliases.sort((first, second) =>
      bigintCompare(first.segmentId, second.segmentId),
    );

    const provisionalNodeIds = new Set<bigint>();
    for (const overlay of idMap.backup().overlays) {
      for (const [, nodeId] of overlay.nodes) {
        if (nodeId === 0n) {
          throw new SpatialSkeletonEditValidationError(
            `A provisional node requires a nonzero id; received ${nodeId}.`,
          );
        }
        provisionalNodeIds.add(nodeId);
      }
    }

    const request: SpatialSkeletonPreviewChangeRequest = Object.freeze({
      snapshots,
      expectedGenerations,
      retiredSegmentIds,
      physicalAliases: Object.freeze(physicalAliases),
      provisionalNodeIds: Object.freeze(
        [...provisionalNodeIds].sort(bigintCompare),
      ),
      removedPendingEditIntentId: options.removedPendingEditIntentId,
    });
    const staged = this.target.stage(request);
    if (staged === undefined) {
      throw new SpatialSkeletonEditPreviewError(
        "Spatial skeleton presentation changed while its preview was being staged.",
      );
    }

    return Object.freeze({
      generation: reduced.generation,
      expectedMappingGeneration: reduced.expectedMappingGeneration,
      request,
      idMap,
      activeIntents: reduced.activeIntents,
      retainedHistoryWorkspace: reduced.retainedHistoryWorkspace,
      previewedWorkspace: reduced.previewedWorkspace,
      staged,
    });
  }

  private applyStagedState(
    state: StagedPreviewState,
    options: {
      readonly uiHints?: SpatialSkeletonPreviewUiHints;
      readonly nodeIdRemappings?: ReadonlyMap<bigint, bigint>;
      readonly segmentIdRemappings?: ReadonlyMap<bigint, bigint>;
      readonly fallbackUiHintMappings?: SpatialSkeletonLogicalIdMap<
        bigint,
        bigint
      >;
    } = {},
  ) {
    if (state.generation !== this.generationValue) {
      throw new SpatialSkeletonEditPreviewError(
        "A stale staged spatial skeleton preview cannot be applied.",
      );
    }
    if (state.expectedMappingGeneration !== this.idMapValue.generation) {
      throw new SpatialSkeletonEditPreviewError(
        "A spatial skeleton preview was staged from a stale logical id map.",
      );
    }
    for (const [segmentId, expectedGeneration] of state.request
      .expectedGenerations) {
      const actualGeneration = this.target.getSegmentGeneration(segmentId);
      if (actualGeneration !== expectedGeneration) {
        throw new SpatialSkeletonEditPreviewError(
          `Spatial skeleton preview for segment ${segmentId} expected generation ${expectedGeneration}, found ${actualGeneration}.`,
        );
      }
    }

    this.target.runDisplayTransaction(
      () => {
        if (!this.target.apply(state.staged)) {
          throw new SpatialSkeletonEditPreviewError(
            "A stale staged spatial skeleton preview cannot be applied.",
          );
        }

        this.idMapValue = state.idMap;
        this.activeIntents = state.activeIntents;
        this.retainedHistoryWorkspaceValue = state.retainedHistoryWorkspace;
        this.previewedWorkspaceValue = state.previewedWorkspace;
        ++this.generationValue;
        const appliedGenerations = new Map(this.appliedGenerations);
        for (const segmentId of state.request.snapshots.keys()) {
          appliedGenerations.set(
            segmentId,
            this.target.getSegmentGeneration(segmentId),
          );
        }
        this.appliedGenerations = appliedGenerations;
      },
      (error) => this.reportAuxiliaryError(error),
    );
    this.target.finishApply(state.staged);

    // Replay can change an inverse although its forward delta is unchanged, so report every active intent.
    const intentPreviews = Object.freeze(
      [...state.activeIntents.values()]
        .sort((first, second) => first.intentId - second.intentId)
        .map(({ intentId, preview, inverseDelta }) =>
          Object.freeze({
            intentId,
            preview,
            inversePreview: inverseDelta,
          }),
        ),
    );
    for (const listener of this.intentPreviewListeners) {
      try {
        listener(intentPreviews);
      } catch (error) {
        this.reportAuxiliaryError(error);
      }
    }

    // A UI hint never undoes an applied preview.
    applySpatialSkeletonPreviewUiHints({
      uiHintHook: this.options.uiHints,
      hints: options.uiHints,
      idMap: this.idMapValue,
      fallbackMappings: options.fallbackUiHintMappings,
      nodeIdRemappings: options.nodeIdRemappings,
      segmentIdRemappings: options.segmentIdRemappings,
      reportError: (error) => this.reportAuxiliaryError(error),
    });
  }

  private reportAuxiliaryError(error: unknown) {
    try {
      this.options.onAuxiliaryError?.(error);
    } catch {
      // Reporting cannot fail an applied preview.
    }
  }

  private reconcileMappingOverlays(
    idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
    active: ReadonlyMap<number, IntentPreviewInput>,
  ) {
    const desired = new Set(
      [...active.values()]
        .filter(({ preview }) => hasBindings(preview.provisionalBindings))
        .map(({ intentId }) => intentId),
    );
    for (const overlay of idMap.backup().overlays) {
      if (desired.has(overlay.intentId)) continue;
      idMap.rollback({
        intentId: overlay.intentId,
        generation: overlay.generation,
      });
    }
    const existingSnapshots = new Map(
      idMap.backup().overlays.map((overlay) => [overlay.intentId, overlay]),
    );
    for (const { intentId, preview } of [...active.values()].sort(
      (first, second) => first.intentId - second.intentId,
    )) {
      if (!hasBindings(preview.provisionalBindings)) {
        continue;
      }
      validatePhysicalBindings(
        preview.provisionalBindings,
        `Preview intent ${intentId}`,
      );
      const existing = existingSnapshots.get(intentId);
      if (existing !== undefined) {
        if (
          !bindingEntriesEqual(
            existing.nodes,
            preview.provisionalBindings?.nodes,
          ) ||
          !bindingEntriesEqual(
            existing.segments,
            preview.provisionalBindings?.segments,
          )
        ) {
          throw new SpatialSkeletonEditPreviewError(
            `Preview intent ${intentId} changed its immutable provisional bindings.`,
          );
        }
        continue;
      }
      idMap.stage(intentId, preview.provisionalBindings!);
    }
  }

  private prepareInspectionSeed(
    seed: SpatialSkeletonPreviewInspectionSeed | undefined,
  ) {
    const idMap = this.idMapValue.clone();
    let retainedHistoryWorkspace = this.retainedHistoryWorkspaceValue;
    if (seed === undefined) return { idMap, retainedHistoryWorkspace };

    validatePhysicalBindings(
      seed.authoritativeBindings,
      "A retained spatial skeleton inspection",
    );
    for (const [
      segmentId,
      expectedGeneration,
    ] of seed.expectedCacheGenerations) {
      if (segmentId === 0n) {
        throw new SpatialSkeletonEditValidationError(
          `A retained inspection has invalid segment id ${segmentId}.`,
        );
      }
      const actualGeneration = this.target.getSegmentGeneration(segmentId);
      const alreadyOwnedSegment =
        ownsPhysicalSpatialSkeletonSegment(
          this.retainedHistoryWorkspaceValue,
          this.idMapValue,
          segmentId,
        ) ||
        ownsPhysicalSpatialSkeletonSegment(
          this.previewedWorkspaceValue,
          this.idMapValue,
          segmentId,
        );
      if (actualGeneration !== expectedGeneration && !alreadyOwnedSegment) {
        throw new SpatialSkeletonEditPreviewError(
          `Spatial skeleton preview for segment ${segmentId} expected generation ${expectedGeneration}, found ${actualGeneration}.`,
        );
      }
    }

    const applyOnlyUnbound = <
      THandle extends
        | SpatialSkeletonLogicalNodeHandle
        | SpatialSkeletonLogicalSegmentHandle,
    >(
      bindings: readonly (readonly [THandle, bigint])[] | undefined,
      resolve: (handle: THandle) => bigint | undefined,
    ) => {
      const result: (readonly [THandle, bigint])[] = [];
      for (const [handle, physicalId] of bindings ?? []) {
        const current = resolve(handle);
        if (current !== undefined && current !== physicalId) {
          throw new SpatialSkeletonEditValidationError(
            `Retained inspection identity ${handle.logicalId} changed from ${current} to ${physicalId}.`,
          );
        }
        if (current === undefined) result.push([handle, physicalId]);
      }
      return result;
    };
    idMap.apply({
      nodes: applyOnlyUnbound(seed.authoritativeBindings.nodes, (handle) =>
        idMap.resolveNode(handle),
      ),
      segments: applyOnlyUnbound(
        seed.authoritativeBindings.segments,
        (handle) => idMap.resolveSegment(handle),
      ),
    });

    const additions: CompleteSkeletonSetEntry[] = [];
    const previewedPhysicalSegments = materializeCompleteSkeletonSet(
      this.previewedWorkspaceValue,
      idMap,
    );
    for (const retained of seed.segments) {
      if (
        retainedHistoryWorkspace.resolveSegment(retained.segment, idMap) !==
          undefined ||
        this.previewedWorkspaceValue.resolveSegment(retained.segment, idMap) !==
          undefined
      ) {
        continue;
      }
      const segmentId = idMap.resolveSegment(retained.segment);
      if (segmentId === undefined) {
        throw new SpatialSkeletonEditValidationError(
          `Retained inspection segment ${retained.segment.logicalId} has no authoritative binding.`,
        );
      }
      if (previewedPhysicalSegments.has(segmentId)) continue;
      if (!seed.expectedCacheGenerations.has(segmentId)) {
        throw new SpatialSkeletonEditValidationError(
          `Retained inspection segment ${segmentId} has no expected generation.`,
        );
      }
      additions.push(retained);
    }
    if (additions.length !== 0) {
      retainedHistoryWorkspace = new CompleteSkeletonSet([
        ...retainedHistoryWorkspace.segments,
        ...additions,
      ]);
    }
    return { idMap, retainedHistoryWorkspace };
  }

  /** Retires only the confirmed physical id. */
  private retireAuthoritativeBinding(
    idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>,
    resource: SpatialSkeletonLogicalResourceHandle,
  ) {
    const snapshot = idMap.backup();
    // A later Undo may already overlay a provisional replacement.
    const retiredSegmentId =
      resource.kind === "segment"
        ? snapshot.baselineSegments.find(
            ([logicalId]) => logicalId === resource.logicalId,
          )?.[1]
        : undefined;
    idMap.restore({
      ...snapshot,
      baselineNodes:
        resource.kind === "node"
          ? snapshot.baselineNodes.filter(
              ([logicalId]) => logicalId !== resource.logicalId,
            )
          : snapshot.baselineNodes,
      baselineSegments:
        resource.kind === "segment"
          ? snapshot.baselineSegments.filter(
              ([logicalId]) => logicalId !== resource.logicalId,
            )
          : snapshot.baselineSegments,
    });
    return retiredSegmentId;
  }
}
