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
 * @file Moves each execute, undo or redo intent from admission through preview
 * and edit requests to its outcome, rolling back its preview and history when
 * the authority rejects it.
 */

import type {
  SpatialSkeletonIntentDescription,
  SpatialSkeletonIntentPlan,
  SpatialSkeletonEditPlanner,
  SpatialSkeletonPreviewHistoryRecipe,
  SpatialSkeletonEditRequestAttempt,
  SpatialSkeletonEditTypes,
} from "#src/skeleton/edit_queue/api.js";
import {
  SpatialSkeletonInspectionRequiredError,
  SpatialSkeletonEditQueueCapacityError,
} from "#src/skeleton/edit_queue/edit_errors.js";
import type { SpatialSkeletonIntentRecord } from "#src/skeleton/edit_queue/edit_intent_journal.js";
import { SpatialSkeletonIntentJournal } from "#src/skeleton/edit_queue/edit_intent_journal.js";
import type { SpatialSkeletonEditQueueRow } from "#src/skeleton/edit_queue/edit_queue_rows.js";
import {
  buildSpatialSkeletonEditQueueRows,
  buildSpatialSkeletonEditRecentActivity,
} from "#src/skeleton/edit_queue/edit_queue_rows.js";
import type {
  SpatialSkeletonIntentPreview,
  SpatialSkeletonHistoryHook,
  SpatialSkeletonPendingEditHook,
  SpatialSkeletonPreviewHook,
} from "#src/skeleton/edit_queue/engine_hooks.js";
import { spatialSkeletonLogicalSegment } from "#src/skeleton/edit_queue/logical_id_map.js";
import type {
  SpatialSkeletonPreparedQueueInput,
  SpatialSkeletonQueueInput,
  SpatialSkeletonQueueInputPreparation,
} from "#src/skeleton/edit_queue/queue_input.js";
import type {
  SpatialSkeletonEditRequestAttemptOutcome,
  SpatialSkeletonRequestScheduler,
  SpatialSkeletonEditRequestAttemptSubmission,
  SpatialSkeletonEditRequestLock,
  SpatialSkeletonEditRequestOutcome,
} from "#src/skeleton/edit_queue/request_scheduler.js";
import type {
  SpatialSkeletonEditExecution,
  SpatialSkeletonEditOutcome,
  SpatialSkeletonIntentKind,
  SpatialSkeletonReloadRequiredHook,
  SpatialSkeletonUnchangedReason,
} from "#src/skeleton/edit_queue/types.js";
import {
  DEFAULT_SPATIAL_SKELETON_HISTORY_NODE_LIMIT,
  SPATIAL_SKELETON_EDIT_ACTIVITY_CAPACITY,
  committedSpatialSkeletonEditOutcome,
  freezeSpatialSkeletonReloadRequiredDetails,
  SpatialSkeletonReloadRequiredError,
  unchangedSpatialSkeletonEditOutcome,
} from "#src/skeleton/edit_queue/types.js";
import type { SpatialSkeletonUndoHistoryStep } from "#src/skeleton/edit_queue/undo_history.js";
import { NullarySignal } from "#src/util/signal.js";

class SpatialSkeletonEditQueueDisposedError extends Error {
  constructor() {
    super("The optimistic queue was disposed before the intent settled.");
    this.name = "SpatialSkeletonEditQueueDisposedError";
  }
}

interface SpatialSkeletonEditQueueOptions<T extends SpatialSkeletonEditTypes> {
  readonly planner: SpatialSkeletonEditPlanner<T>;
  readonly preview: SpatialSkeletonPreviewHook<T>;
  readonly history: SpatialSkeletonHistoryHook;
  readonly attempts: SpatialSkeletonRequestScheduler<
    T["editRequest"],
    T["result"]
  >;
  readonly pendingEdit?: SpatialSkeletonPendingEditHook;
  /** The first reason recorded wins. */
  readonly reloadRequired: SpatialSkeletonReloadRequiredHook;
  readonly onListenerError?: (error: unknown) => void;
  readonly historyNodeLimit?: number;
}

interface QueueIntentRuntime<TResult> {
  readonly previewShown: PromiseWithResolvers<boolean>;
  readonly outcome: PromiseWithResolvers<SpatialSkeletonEditOutcome<TResult>>;
  inputAbortController?: AbortController;
  releaseAdmissionInputs?: () => void;
  lock?: SpatialSkeletonEditRequestLock;
  submission?: SpatialSkeletonEditRequestAttemptSubmission<TResult>;
}

interface ReloadRequiredFault {
  readonly intentId: number;
  readonly handling: "keep-preview" | "roll-back-preview" | "rejecting-suffix";
}

export function createSpatialSkeletonNoOpExecution<TResult>(value: boolean) {
  const promise = Promise.resolve(value) as SpatialSkeletonEditExecution<
    boolean,
    TResult
  >;
  Object.defineProperties(promise, {
    outcome: {
      value: Promise.resolve(unchangedSpatialSkeletonEditOutcome("no-op")),
    },
  });
  return promise;
}

function createSpatialSkeletonExecution<TResult>(
  runtime: QueueIntentRuntime<TResult>,
) {
  const execution = runtime.previewShown
    .promise as SpatialSkeletonEditExecution<boolean, TResult>;
  Object.defineProperties(execution, {
    outcome: { value: runtime.outcome.promise },
  });
  return execution;
}

function settleRuntimeUnchanged<TResult>(
  runtime: QueueIntentRuntime<TResult>,
  reason: Exclude<SpatialSkeletonUnchangedReason, "no-op">,
  error: unknown,
) {
  runtime.previewShown.reject(error);
  runtime.outcome.resolve(unchangedSpatialSkeletonEditOutcome(reason, error));
  runtime.lock?.release();
}

let nextSpatialSkeletonEditQueueInstanceId = 1;

export class SpatialSkeletonEditQueue<T extends SpatialSkeletonEditTypes> {
  private readonly journal: SpatialSkeletonIntentJournal<T>;
  private readonly runtimes = new Map<
    number,
    QueueIntentRuntime<T["result"]>
  >();
  /** Ascending by intentId. */
  private readonly compactedRows: SpatialSkeletonEditQueueRow[] = [];
  private readonly queueInstanceId = nextSpatialSkeletonEditQueueInstanceId++;
  private readonly changed = new NullarySignal();
  private readonly disposalCompletion = Promise.withResolvers<void>();
  private retainedHistoryPreviews: readonly T["preview"][] = [];
  private stoppedForReload = false;
  private intentPreviewSubscriptionCleanup?: () => void;
  private activePlanCount = 0;
  private authorityGeneration = 0;
  private disposed = false;

  constructor(private readonly options: SpatialSkeletonEditQueueOptions<T>) {
    this.journal = new SpatialSkeletonIntentJournal(options.history.capacity);
    this.intentPreviewSubscriptionCleanup =
      options.preview.subscribeIntentPreviews((intentPreviews) =>
        this.refreshIntentPreviews(intentPreviews),
      );
  }

  submitExecute(
    input: T["input"],
    queueInput:
      | SpatialSkeletonQueueInput
      | SpatialSkeletonQueueInputPreparation,
  ): SpatialSkeletonEditExecution<boolean, T["result"]> {
    return this.submitIntent(input, "execute", queueInput);
  }

  submitUndo(): SpatialSkeletonEditExecution<boolean, T["result"]> {
    return this.submitIntent(undefined, "undo");
  }

  submitRedo(): SpatialSkeletonEditExecution<boolean, T["result"]> {
    return this.submitIntent(undefined, "redo");
  }

  private submitIntent(
    input: T["input"] | undefined,
    kind: SpatialSkeletonIntentKind,
    queueInput?:
      | SpatialSkeletonQueueInput
      | SpatialSkeletonQueueInputPreparation,
  ): SpatialSkeletonEditExecution<boolean, T["result"]> {
    this.requireActive();
    this.requireEditingAllowed();
    const previewedOppositeIntentId =
      kind === "execute"
        ? undefined
        : this.getPreviewedQueuedOppositeTarget(kind);
    if (
      previewedOppositeIntentId === undefined
        ? !this.journal.canAdmit()
        : !this.journal.canCancel(previewedOppositeIntentId)
    ) {
      throw new SpatialSkeletonEditQueueCapacityError(this.journal.capacity);
    }
    let inputPreparation =
      queueInput !== undefined && "acquire" in queueInput
        ? queueInput
        : undefined;
    let releaseAdmissionInputs = inputPreparation?.validate("execute");
    const reservation = this.journal.reserveIntentId();
    let historyStep: SpatialSkeletonUndoHistoryStep | undefined;
    try {
      historyStep =
        kind === "execute"
          ? this.options.history.pushExecute(input!.label)
          : kind === "undo"
            ? this.options.history.pushUndo()
            : this.options.history.pushRedo();
    } catch (error) {
      this.journal.cancelIntentIdReservation(reservation);
      releaseAdmissionInputs?.();
      throw error;
    }
    if (historyStep === undefined) {
      this.journal.cancelIntentIdReservation(reservation);
      releaseAdmissionInputs?.();
      return createSpatialSkeletonNoOpExecution<T["result"]>(false);
    }
    const historyEntryId = historyStep.entryId;
    let descriptor: SpatialSkeletonIntentDescription &
      Partial<SpatialSkeletonIntentPlan<T["plan"], T["preview"]>>;
    let historyDependencyIntentIds: number[];
    let intentInput: T["input"];
    let cancelsIntentId: number | undefined;
    try {
      historyDependencyIntentIds =
        historyStep.semanticDependencyStepIds.flatMap((stepId) => {
          const dependency = this.journal.getByHistoryStep(stepId);
          return dependency === undefined ? [] : [dependency.intentId];
        });
      cancelsIntentId =
        this.getQueuedOppositeTarget(
          kind,
          historyEntryId,
          historyDependencyIntentIds,
        ) ?? previewedOppositeIntentId;
      const executeInput =
        kind === "execute"
          ? input
          : this.journal.getHistoryEntryRecord(historyEntryId)?.input;
      if (executeInput === undefined) {
        throw new Error("Command history lost its Execute intent.");
      }
      intentInput = executeInput;
      if (kind !== "execute") {
        inputPreparation = this.journal.getHistoryEntryRecord(
          historyEntryId,
          (record) => record.kind === "execute",
        )?.inputPreparation;
      }
      const target =
        cancelsIntentId === undefined
          ? undefined
          : this.journal.get(cancelsIntentId);
      if (target !== undefined) {
        descriptor = {
          authorityLabels: target.authorityLabels,
          logicalResources: target.resources,
          preview: target.preview,
          plan: target.plan,
        };
      } else if (kind === "execute") {
        if (queueInput === undefined)
          throw new Error("Execute is missing its input policy.");
        descriptor =
          inputPreparation !== undefined
            ? this.options.planner.describeIntent(intentInput)
            : this.options.planner.planIntent(intentInput, {
                intentId: reservation.intentId,
                kind,
                queueInput: queueInput as SpatialSkeletonQueueInput,
              });
      } else {
        const recipe = this.getHistoryRecipe(historyEntryId);
        if (
          (recipe === undefined || recipe.inversePreview === undefined) &&
          kind === "redo" &&
          inputPreparation !== undefined
        ) {
          releaseAdmissionInputs = inputPreparation.validate("redo");
          descriptor = this.options.planner.describeIntent(intentInput);
        } else {
          if (
            recipe === undefined ||
            (kind === "undo" && recipe.inversePreview === undefined)
          ) {
            throw new Error("History is missing its recipe.");
          }
          descriptor = this.options.planner.planIntent(intentInput, {
            intentId: reservation.intentId,
            kind,
            recipe,
          });
        }
      }
    } catch (error) {
      this.journal.cancelIntentIdReservation(reservation);
      this.options.history.abandonLatest(historyStep);
      releaseAdmissionInputs?.();
      throw error;
    }
    const semanticDependencyIntentIds = [...historyDependencyIntentIds];
    // An intent whose resources are unknown until preparation waits for every earlier intent.
    const isBarrier =
      (kind === "execute" && inputPreparation !== undefined) ||
      descriptor.plan === undefined;
    for (const entry of this.journal.values()) {
      if (!entry.terminal && (isBarrier || entry.plan === undefined)) {
        semanticDependencyIntentIds.push(entry.intentId);
      }
    }
    let admitted;
    try {
      admitted = this.journal.admit(
        {
          historyStep,
          input: intentInput,
          inputPreparation,
          authorityLabels: descriptor.authorityLabels,
          resources: descriptor.logicalResources ?? [
            {
              handle: spatialSkeletonLogicalSegment("queue-input-preparation"),
              access: "write" as const,
            },
          ],
          semanticDependencyIntentIds,
          plan: descriptor.plan,
          preview: descriptor.preview,
          cancelsIntentId,
        },
        reservation,
      );
    } catch (error) {
      this.journal.cancelIntentIdReservation(reservation);
      this.options.history.abandonLatest(historyStep);
      releaseAdmissionInputs?.();
      throw error;
    }
    const runtime: QueueIntentRuntime<T["result"]> = {
      previewShown: Promise.withResolvers<boolean>(),
      outcome: Promise.withResolvers<SpatialSkeletonEditOutcome<T["result"]>>(),
      releaseAdmissionInputs,
    };
    void runtime.previewShown.promise.catch(() => undefined);
    void runtime.outcome.promise.catch(() => undefined);
    this.runtimes.set(admitted.intentId, runtime);
    this.syncRetainedHistoryPreviews();
    if (descriptor.pendingEdit !== undefined) {
      try {
        this.options.pendingEdit?.show(
          admitted.intentId,
          kind,
          descriptor.pendingEdit,
        );
      } catch (error) {
        this.options.onListenerError?.(error);
      }
    }
    this.notifyChanged();
    if (cancelsIntentId !== undefined) {
      this.cancelQueuedPair(admitted.intentId, runtime, cancelsIntentId);
    } else {
      this.pumpPreparations();
    }
    return createSpatialSkeletonExecution(runtime);
  }

  subscribe(listener: () => void) {
    return this.changed.add(listener);
  }

  canUndo() {
    if (this.getReloadRequired() !== undefined) return false;
    return this.options.history.canPush("undo");
  }

  canRedo() {
    if (this.getReloadRequired() !== undefined) return false;
    return this.options.history.canPush("redo");
  }

  hasUnconfirmedActions() {
    return (
      this.getReloadRequired() !== undefined ||
      this.journal.getFirstUnresolved() !== undefined
    );
  }

  getReloadRequired() {
    return this.options.reloadRequired.get();
  }

  stopForReloadRequired() {
    this.handleReloadRequired();
  }

  getProtectedPreviewSegmentIds() {
    const segmentIds = new Set(this.options.preview.getProtectedSegmentIds());
    for (const entry of this.journal.values()) {
      if (entry.terminal || entry.inputPreparation === undefined) continue;
      for (const segmentId of entry.inputPreparation.getProtectedSegmentIds()) {
        segmentIds.add(segmentId);
      }
    }
    return [...segmentIds];
  }

  ownsAuthoritativeReadSegment(segmentId: bigint) {
    return this.options.preview.ownsAuthoritativeReadSegment(segmentId);
  }

  getSnapshot() {
    return buildSpatialSkeletonEditQueueRows(
      this.getRows(),
      this.queueInstanceId,
    );
  }

  getRecentActivity() {
    return buildSpatialSkeletonEditRecentActivity(
      this.getRows(),
      SPATIAL_SKELETON_EDIT_ACTIVITY_CAPACITY,
    );
  }

  private getRows(): readonly SpatialSkeletonEditQueueRow[] {
    return [...this.compactedRows, ...this.journal.values()].sort(
      (first, second) => first.intentId - second.intentId,
    );
  }

  private getQueuedOppositeTarget(
    kind: SpatialSkeletonIntentKind,
    historyEntryId: number,
    dependencyIntentIds: readonly number[],
  ) {
    if (kind === "execute") return undefined;
    for (let index = dependencyIntentIds.length - 1; index >= 0; --index) {
      const dependency = this.journal.get(dependencyIntentIds[index]);
      if (
        dependency !== undefined &&
        !dependency.terminal &&
        dependency.state.authority === "queued" &&
        dependency.historyStep.entryId === historyEntryId &&
        dependency.kind !== kind &&
        !this.hasUnresolvedSameEntryDependency(dependency)
      ) {
        return dependency.intentId;
      }
    }
    return undefined;
  }

  private getPreviewedQueuedOppositeTarget(kind: "undo" | "redo") {
    const historyEntryId = this.options.history.getPreviewedEntryId(kind);
    if (historyEntryId === undefined) return undefined;
    let target: number | undefined;
    for (const entry of this.journal.values()) {
      if (
        !entry.terminal &&
        entry.historyStep.entryId === historyEntryId &&
        entry.kind !== kind &&
        entry.state.authority === "queued" &&
        !this.hasUnresolvedSameEntryDependency(entry)
      ) {
        target = entry.intentId;
      }
    }
    return target;
  }

  private hasUnresolvedSameEntryDependency(
    entry: SpatialSkeletonIntentRecord<T>,
  ) {
    return this.journal.hasUnresolvedDependency(
      entry.intentId,
      (dependency) =>
        dependency.historyStep.entryId === entry.historyStep.entryId,
    );
  }

  private getIntentPreview(
    entry: SpatialSkeletonIntentRecord<T> | undefined,
  ): SpatialSkeletonIntentPreview<T> | undefined {
    if (entry?.preview === undefined || entry.inversePreview === undefined) {
      return undefined;
    }
    return {
      intentId: entry.intentId,
      preview: entry.preview,
      inversePreview: entry.inversePreview,
    };
  }

  private getIntentPreviews(intentIds: Iterable<number>) {
    const previews: SpatialSkeletonIntentPreview<T>[] = [];
    for (const intentId of intentIds) {
      const preview = this.getIntentPreview(this.journal.get(intentId));
      if (preview !== undefined) previews.push(preview);
    }
    return previews;
  }

  private getActiveIntentPreviews(include: (intentId: number) => boolean) {
    const previews: SpatialSkeletonIntentPreview<T>[] = [];
    for (const entry of this.journal.values()) {
      if (
        entry.terminal ||
        entry.state.preview !== "exact" ||
        !include(entry.intentId)
      ) {
        continue;
      }
      const preview = this.getIntentPreview(entry);
      if (preview !== undefined) previews.push(preview);
    }
    return previews;
  }

  private getHistoryRecipe(
    historyEntryId: number,
  ): SpatialSkeletonPreviewHistoryRecipe<T> | undefined {
    const entry = this.journal.getHistoryEntryRecord(
      historyEntryId,
      (record) => record.preview !== undefined,
    );
    return entry?.preview === undefined || entry.plan === undefined
      ? undefined
      : {
          plan: entry.plan,
          preview: entry.preview,
          inversePreview: entry.inversePreview,
        };
  }

  private refreshRecipeFromRedo(
    redoEntry: SpatialSkeletonIntentRecord<T>,
    intentPreview: SpatialSkeletonIntentPreview<T>,
  ) {
    if (redoEntry.kind !== "redo") return;
    const historyEntryId = redoEntry.historyStep.entryId;
    const executeRecord = this.journal.getHistoryEntryRecord(
      historyEntryId,
      (record) => record.kind === "execute",
    );
    if (executeRecord === undefined) {
      throw new Error(
        `History entry ${historyEntryId} lost its Execute recipe.`,
      );
    }
    this.journal.refreshRetainedRecord(executeRecord.intentId, {
      preview: intentPreview.preview,
      inversePreview: intentPreview.inversePreview,
      plan: redoEntry.plan,
    });
  }

  /** Oldest entry first. */
  private getRetainedHistoryPreviews(retainedEntryIds: ReadonlySet<number>) {
    const previews: { entryId: number; preview: T["preview"] }[] = [];
    for (const entry of this.journal.values()) {
      if (
        entry.kind === "execute" &&
        entry.preview !== undefined &&
        retainedEntryIds.has(entry.historyStep.entryId)
      ) {
        previews.push({
          entryId: entry.historyStep.entryId,
          preview: entry.preview,
        });
      }
    }
    return previews.sort((a, b) => a.entryId - b.entryId);
  }

  /**
   * The number of droppable entries to drop: the fewest that bring the kept
   * nodes under the limit, or else the fewest that keep the least. The newest
   * entry always stays.
   */
  private countHistoryEntriesOverNodeLimit(
    previews: readonly { entryId: number; preview: T["preview"] }[],
  ) {
    const limit =
      this.options.historyNodeLimit ??
      DEFAULT_SPATIAL_SKELETON_HISTORY_NODE_LIMIT;
    const { preview } = this.options;
    const keptPreviews = (droppedEntryIds: ReadonlySet<number>) =>
      previews
        .filter(({ entryId }) => !droppedEntryIds.has(entryId))
        .map((entry) => entry.preview);
    let leastNodeCount = preview.countRetainedHistoryNodes(
      keptPreviews(new Set()),
    );
    if (leastNodeCount <= limit) return 0;
    const droppableEntryIds = this.options.history.getDroppableEntryIds();
    const maxDropCount = Math.min(
      droppableEntryIds.length,
      previews.length - 1,
    );
    let dropCount = 0;
    for (let count = 1; count <= maxDropCount; ++count) {
      const nodeCount = preview.countRetainedHistoryNodes(
        keptPreviews(new Set(droppableEntryIds.slice(0, count))),
      );
      if (nodeCount <= limit) return count;
      if (nodeCount < leastNodeCount) {
        leastNodeCount = nodeCount;
        dropCount = count;
      }
    }
    return dropCount;
  }

  private syncRetainedHistoryPreviews() {
    const { history } = this.options;
    let retainedEntryIds = new Set(history.getRetainedEntryIds());
    let retained = this.getRetainedHistoryPreviews(retainedEntryIds);
    const dropCount = this.countHistoryEntriesOverNodeLimit(retained);
    if (dropCount !== 0 && history.dropOldestEntries(dropCount) !== 0) {
      retainedEntryIds = new Set(history.getRetainedEntryIds());
      retained = this.getRetainedHistoryPreviews(retainedEntryIds);
    }
    const previews = retained.map(({ preview }) => preview);
    const previous = this.retainedHistoryPreviews;
    if (
      previews.length !== previous.length ||
      previews.some((preview, index) => preview !== previous[index])
    ) {
      this.options.preview.setRetainedHistoryPreviews(previews);
      this.retainedHistoryPreviews = previews;
    }
    return retainedEntryIds;
  }

  private compactTerminalState() {
    const retainedEntryIds = this.syncRetainedHistoryPreviews();
    const compacted = this.journal.compactTerminalRecords(retainedEntryIds);
    for (const intentId of this.runtimes.keys()) {
      // Dispose still rolls back the preview of an edit that requires a reload.
      if (this.journal.get(intentId)?.terminal ?? true) {
        this.runtimes.delete(intentId);
      }
    }
    for (const intent of compacted) {
      this.compactedRows.push({
        intentId: intent.intentId,
        kind: intent.kind,
        state: intent.state,
        terminal: true,
        rejectionReason: intent.rejectionReason,
        canceledLaterIntentCount: intent.canceledLaterIntentCount,
        commandLabel: intent.commandLabel,
        authorityLabels: intent.authorityLabels,
      });
    }
    const excess =
      this.compactedRows.length - SPATIAL_SKELETON_EDIT_ACTIVITY_CAPACITY;
    if (excess > 0) this.compactedRows.splice(0, excess);
  }

  dispose() {
    if (this.disposed) return this.disposalCompletion.promise;
    this.disposed = true;
    this.intentPreviewSubscriptionCleanup?.();
    this.intentPreviewSubscriptionCleanup = undefined;
    this.options.attempts.dispose();
    const runtimes = [...this.runtimes.entries()];
    const disposalError = new SpatialSkeletonEditQueueDisposedError();

    const rollbackIntents = this.getIntentPreviews(
      [...this.runtimes.keys()].reverse(),
    );
    if (rollbackIntents.length !== 0) {
      try {
        this.options.preview.rollbackAndReplay({
          rollbackIntents,
          replayIntents: [],
        });
      } catch (error) {
        this.markLocalPreviewResetFailure(
          rollbackIntents[0]!.intentId,
          error,
          "keep-preview",
        );
        this.options.onListenerError?.(error);
      }
    }

    this.options.history.reset();
    for (const [intentId, runtime] of runtimes) {
      const entry = this.journal.get(intentId);
      if (entry === undefined || entry.terminal) continue;
      this.removePendingEdit(intentId);
      runtime.previewShown.reject(disposalError);
      if (
        entry.state.authority === "committed" ||
        entry.state.authority === "indeterminate" ||
        entry.state.reconciliation === "blocked"
      ) {
        runtime.lock?.keepLocked();
        continue;
      }
      if (
        entry.state.preview !== "rolled-back" &&
        entry.state.preview !== "promoted"
      ) {
        this.journal.setPreviewState(intentId, "rolled-back");
      }
      this.options.preview.discardPrepared(intentId);
      if (entry.committedEditRequestAttempts.length !== 0) {
        this.blockForReload(intentId, runtime, "committed", disposalError);
        continue;
      }
      if (runtime.submission !== undefined) {
        runtime.submission.cancelBeforeCommit(disposalError);
        continue;
      }
      this.finishDisposedUnchanged(
        intentId,
        runtime,
        "not-started",
        disposalError,
      );
    }
    this.syncRetainedHistoryPreviews();
    this.notifyChanged();
    this.resolveDisposalCompletionIfReady();
    return this.disposalCompletion.promise;
  }

  private refreshIntentPreviews(
    intentPreviews: readonly SpatialSkeletonIntentPreview<T>[],
  ) {
    if (this.disposed || intentPreviews.length === 0) return;
    try {
      this.journal.refreshIntentPreviews(intentPreviews);
    } catch (error) {
      // The previews are already shown, so a listener error must not roll them back.
      try {
        this.options.onListenerError?.(error);
      } catch {
        // Reporting is best effort.
      }
    }
  }

  private startPreparation(
    intentId: number,
    runtime: QueueIntentRuntime<T["result"]>,
  ) {
    this.journal.setPreviewState(intentId, "preparing");
    this.notifyChanged();
    // Defers so that callers observe admission before preparation work starts.
    void Promise.resolve().then(() => this.preparePreview(intentId, runtime));
  }

  private async preparePreview(
    intentId: number,
    runtime: QueueIntentRuntime<T["result"]>,
  ): Promise<void> {
    try {
      const entry = this.requireJournalEntry(intentId);
      if (this.disposed || this.isTerminal(intentId)) return;
      let acquired: SpatialSkeletonPreparedQueueInput | undefined;
      const generation = this.authorityGeneration;
      try {
        const compilingInputs = entry.plan === undefined;
        if (compilingInputs) {
          const inputs = entry.inputPreparation;
          if (inputs === undefined)
            throw new Error("Preparing intent lost its input policy.");
          const controller = new AbortController();
          runtime.inputAbortController = controller;
          acquired = await inputs.acquire(
            controller.signal,
            entry.kind === "redo" ? "redo" : "execute",
          );
          if (this.disposed || this.isTerminal(intentId)) return;
          acquired.assertCurrent();
          const compiled = this.options.planner.planIntent(entry.input, {
            intentId,
            kind: "execute",
            queueInput: acquired.input,
          });
          this.journal.refreshIntentPreviews([
            {
              intentId,
              preview: compiled.preview,
              inversePreview: undefined,
              plan: compiled.plan,
            },
          ]);
          if (compiled.pendingEdit !== undefined) {
            this.options.pendingEdit?.show(
              intentId,
              entry.kind,
              compiled.pendingEdit,
            );
          }
        }
        const historyRecipe =
          entry.kind === "execute" || compilingInputs
            ? undefined
            : this.getHistoryRecipe(entry.historyStep.entryId);
        const descriptor =
          historyRecipe === undefined || entry.kind === "execute"
            ? undefined
            : this.options.planner.planIntent(entry.input, {
                intentId,
                kind: entry.kind,
                recipe: historyRecipe,
              });
        const previewValue = descriptor?.preview ?? entry.preview;
        if (previewValue === undefined) {
          throw new Error(
            `Optimistic intent ${intentId} has no preview recipe.`,
          );
        }
        const prepared = await this.options.preview.preparePreview(
          intentId,
          previewValue,
        );
        if (this.disposed || this.isTerminal(intentId)) {
          this.options.preview.discardPrepared(intentId);
          return;
        }
        if (historyRecipe !== undefined) {
          const latest = this.getHistoryRecipe(entry.historyStep.entryId);
          if (
            latest?.preview !== historyRecipe.preview ||
            latest?.inversePreview !== historyRecipe.inversePreview
          ) {
            // The authority finished while this preview prepared, so prepare again from the new recipe.
            this.options.preview.discardPrepared(intentId);
            return this.preparePreview(intentId, runtime);
          }
        }
        // Stored first so that an inverse rebuilt while staging overwrites it.
        this.journal.refreshIntentPreviews([
          {
            intentId,
            preview: prepared.preview,
            inversePreview: prepared.inversePreview,
            plan: descriptor?.plan,
          },
        ]);
        acquired?.assertCurrent();
        this.options.preview.stagePreview(intentId);
        // A redo whose execute was canceled before its inputs loaded becomes the history recipe.
        if (compilingInputs && entry.kind === "redo") {
          this.refreshRecipeFromRedo(entry, {
            intentId,
            preview: entry.preview!,
            inversePreview: entry.inversePreview!,
          });
        }
        this.syncRetainedHistoryPreviews();
        // stagePreview removed the marker in the same redraw.
        this.releasePreparationInputs(intentId);
        this.journal.setPreviewState(intentId, "exact");
        this.notifyChanged();
        this.pumpPreparations();
        this.pump();
        // Start unblocked requests before resolving, so a synchronous adapter does not race the pump.
        runtime.previewShown.resolve(true);
      } catch (error) {
        if (
          !this.disposed &&
          !this.isTerminal(intentId) &&
          generation !== this.authorityGeneration &&
          error instanceof SpatialSkeletonInspectionRequiredError &&
          (error.reason === "skeleton-changed" ||
            error.reason === "requirements-changed")
        ) {
          this.options.preview.discardPrepared(intentId);
          runtime.inputAbortController?.abort(
            new DOMException("Input versions changed.", "AbortError"),
          );
          this.journal.resetPreparation(intentId);
          acquired?.release();
          acquired = undefined;
          return this.preparePreview(intentId, runtime);
        }
        throw error;
      } finally {
        acquired?.release();
      }
    } catch (error) {
      this.options.preview.discardPrepared(intentId);
      if (this.isTerminal(intentId) || this.disposed) return;
      this.rejectBeforeAttempt(intentId, error);
    }
  }

  /** Preparation never waits for the authority, only for the earlier intent previews it depends on. */
  private pumpPreparations() {
    if (this.disposed || this.getReloadRequired() !== undefined) return;
    for (const [intentId, runtime] of this.runtimes) {
      const entry = this.journal.get(intentId);
      if (
        entry === undefined ||
        entry.terminal ||
        entry.state.preview !== "reserved" ||
        this.journal.hasUnresolvedDependency(
          intentId,
          (dependency) =>
            dependency.state.preview === "reserved" ||
            dependency.state.preview === "preparing",
        )
      ) {
        continue;
      }
      this.startPreparation(intentId, runtime);
    }
  }

  private pump() {
    if (
      this.disposed ||
      this.getReloadRequired() !== undefined ||
      this.activePlanCount !== 0
    ) {
      return;
    }
    const entry = this.journal.getFirstUnresolved();
    if (
      entry === undefined ||
      entry.state.preview !== "exact" ||
      entry.state.authority !== "queued"
    ) {
      return;
    }
    const runtime = this.runtimes.get(entry.intentId);
    if (runtime === undefined) return;
    if (!this.journal.claimAuthorityPlan(entry.intentId)) return;
    ++this.activePlanCount;
    this.notifyChanged();
    void this.runPlan(entry.intentId, runtime);
  }

  private async runPlan(
    intentId: number,
    runtime: QueueIntentRuntime<T["result"]>,
  ) {
    try {
      const entry = this.requireJournalEntry(intentId);
      const context = () =>
        Object.freeze({
          intentId,
          kind: entry.kind,
          committedAttempts: entry.committedEditRequestAttempts,
        });
      while (true) {
        if (
          this.isTerminal(intentId) ||
          this.getReloadRequired() !== undefined
        ) {
          return;
        }
        if (this.handleDisposedPlan(intentId, runtime)) return;
        const attempt = await this.options.planner.nextAttempt(
          this.requirePreparedPlan(entry),
          context(),
        );
        if (
          this.isTerminal(intentId) ||
          this.getReloadRequired() !== undefined
        ) {
          return;
        }
        if (this.handleDisposedPlan(intentId, runtime)) return;
        if (attempt === undefined) break;
        this.journal.setReconciliationState(intentId, "waiting");
        this.notifyChanged();
        const request = this.createScheduledRequest(intentId, runtime, attempt);
        const submission =
          runtime.lock === undefined
            ? this.options.attempts.schedule(entry.kind, request)
            : this.options.attempts.runWithLock(
                runtime.lock,
                entry.kind,
                request,
              );
        runtime.submission = submission;
        const attemptOutcome = await submission.attemptOutcome;
        runtime.submission = undefined;
        if (attemptOutcome.lock !== undefined)
          runtime.lock = attemptOutcome.lock;
        if (this.isTerminal(intentId)) {
          runtime.lock?.release();
          return;
        }
        if (this.disposed) {
          this.handleDisposedPlan(intentId, runtime, attemptOutcome.outcome);
          return;
        }
        if (attemptOutcome.outcome.status !== "committed") {
          this.handleAttemptFailure(intentId, runtime, attemptOutcome);
          return;
        }
        this.journal.recordCommittedEditRequestAttempt(
          intentId,
          Object.freeze({
            editRequest: attemptOutcome.outcome.editRequest,
            result: attemptOutcome.outcome.result,
          }),
        );
        if (this.disposed) {
          this.handleDisposedPlan(intentId, runtime);
          return;
        }
        if (this.getReloadRequired() !== undefined) {
          this.blockForReload(
            intentId,
            runtime,
            "committed",
            this.getReloadRequired(),
          );
          return;
        }
      }

      if (this.disposed) {
        this.handleDisposedPlan(intentId, runtime);
        return;
      }
      if (entry.committedEditRequestAttempts.length === 0) {
        this.finishSuccessfully(intentId, runtime, "no-op");
        return;
      }
      this.journal.markAuthorityCommitted(intentId);
      this.journal.setReconciliationState(intentId, "pending");
      this.notifyChanged();
      let reconciliation: T["reconciliation"];
      try {
        this.journal.setReconciliationState(intentId, "applying");
        reconciliation = await this.options.planner.createReconciliation(
          this.requirePreparedPlan(entry),
          context(),
        );
        if (this.getReloadRequired() !== undefined) {
          this.blockForReload(
            intentId,
            runtime,
            "committed",
            this.getReloadRequired(),
          );
          return;
        }
        if (this.disposed) {
          this.handleDisposedPlan(intentId, runtime);
          return;
        }
        const rebasedPlans = new Map<number, T["plan"]>();
        const finalizedIntentPreview = this.options.preview.applyAuthoritative({
          intentId,
          reconciliation,
          activePreviews: this.getActiveIntentPreviews(
            (activeIntentId) => activeIntentId !== intentId,
          ),
          rebaseActivePreview: (activeIntentId, precedingPreviews) => {
            const active = this.requireJournalEntry(activeIntentId);
            if (active.kind === "execute") return undefined;
            const executePreview = precedingPreviews.findLast(
              (intentPreview) => {
                const prior = this.requireJournalEntry(intentPreview.intentId);
                return (
                  prior.kind !== "undo" &&
                  prior.historyStep.entryId === active.historyStep.entryId
                );
              },
            );
            if (executePreview === undefined) return undefined;
            const descriptor = this.options.planner.planIntent(active.input, {
              intentId: activeIntentId,
              kind: active.kind,
              recipe: {
                plan:
                  rebasedPlans.get(executePreview.intentId) ??
                  this.requirePreparedPlan(
                    this.requireJournalEntry(executePreview.intentId),
                  ),
                preview: executePreview.preview,
                inversePreview: executePreview.inversePreview,
              },
            });
            rebasedPlans.set(activeIntentId, descriptor.plan);
            return descriptor.preview;
          },
        });
        ++this.authorityGeneration;
        this.journal.refreshIntentPreviews([
          {
            intentId,
            preview: finalizedIntentPreview.preview,
            inversePreview: finalizedIntentPreview.inversePreview,
          },
          ...Array.from(rebasedPlans, ([rebasedIntentId, plan]) => {
            const active = this.requireJournalEntry(rebasedIntentId);
            return {
              intentId: rebasedIntentId,
              preview: active.preview,
              inversePreview: active.inversePreview,
              plan,
            };
          }),
        ]);
        this.refreshRecipeFromRedo(entry, finalizedIntentPreview);
        if (this.getReloadRequired() !== undefined) {
          this.blockForReload(
            intentId,
            runtime,
            "committed",
            this.getReloadRequired(),
          );
          return;
        }
        if (this.handleDisposedPlan(intentId, runtime)) return;
      } catch (error) {
        this.blockForReload(intentId, runtime, "committed", error);
        return;
      }
      this.finishSuccessfully(intentId, runtime, "committed");
    } catch (error) {
      const entry = this.journal.get(intentId);
      if (entry?.terminal === true) return;
      if (this.handleDisposedPlan(intentId, runtime, undefined, error)) {
        return;
      }
      if ((entry?.committedEditRequestAttempts.length ?? 0) !== 0) {
        this.blockForReload(intentId, runtime, "committed", error);
      } else this.rollbackDefinitive(intentId, "not-started", error);
    } finally {
      --this.activePlanCount;
      this.notifyChanged();
      this.resolveDisposalCompletionIfReady();
      this.pump();
    }
  }

  private createScheduledRequest(
    intentId: number,
    runtime: QueueIntentRuntime<T["result"]>,
    attempt: SpatialSkeletonEditRequestAttempt<T["editRequest"]>,
  ) {
    return {
      materializeEditRequest: attempt.materializeEditRequest,
      onLockAcquired: (lock: SpatialSkeletonEditRequestLock) => {
        runtime.lock = lock;
      },
      onCommitStarting: () => {
        if (this.journal.markAuthorityCommitStarted(intentId)) {
          this.notifyChanged();
        }
      },
    };
  }

  private resolveDisposalCompletionIfReady() {
    if (this.disposed && this.activePlanCount === 0) {
      this.disposalCompletion.resolve();
    }
  }

  /** A request sent before disposal still reports its outcome, and may require a reload. */
  private handleDisposedPlan(
    intentId: number,
    runtime: QueueIntentRuntime<T["result"]>,
    outcome?: SpatialSkeletonEditRequestOutcome<T["result"]>,
    cause?: unknown,
  ) {
    if (!this.disposed) return false;
    const entry = this.journal.get(intentId);
    if (entry === undefined || entry.terminal) {
      runtime.lock?.release();
      return true;
    }
    const disposedError =
      cause ??
      (outcome !== undefined && outcome.status !== "committed"
        ? outcome.error
        : new SpatialSkeletonEditQueueDisposedError());
    if (outcome?.status === "indeterminate") {
      this.enterReloadRequired(
        intentId,
        runtime,
        "indeterminate",
        outcome.error,
        "keep-preview",
      );
      this.requireReloadFor(intentId, runtime, "indeterminate");
      this.notifyChanged();
      return true;
    }
    if (
      outcome?.status === "committed" ||
      entry.committedEditRequestAttempts.length !== 0
    ) {
      this.blockForReload(intentId, runtime, "committed", disposedError);
      return true;
    }

    // Disposal removed the previews, and history may belong to a new source.
    this.finishDisposedUnchanged(
      intentId,
      runtime,
      outcome?.status === "rejected" ? "rejected" : "not-started",
      disposedError,
    );
    return true;
  }

  private finishDisposedUnchanged(
    intentId: number,
    runtime: QueueIntentRuntime<T["result"]>,
    reason: "not-started" | "rejected",
    error: unknown,
  ) {
    if (this.journal.get(intentId)?.state.reconciliation === "blocked") return;
    this.removePendingEdit(intentId);
    this.options.preview.discardPrepared(intentId);
    this.journal.resolveUnchanged(intentId, reason, error);
    settleRuntimeUnchanged(runtime, reason, error);
  }

  private handleAttemptFailure(
    intentId: number,
    runtime: QueueIntentRuntime<T["result"]>,
    attemptOutcome: SpatialSkeletonEditRequestAttemptOutcome<T["result"]>,
  ) {
    const { outcome } = attemptOutcome;
    if (outcome.status === "committed") return;
    if (
      this.requireJournalEntry(intentId).committedEditRequestAttempts.length !==
      0
    ) {
      // An earlier attempt already committed, so only a reload can recover.
      this.blockForReload(intentId, runtime, "committed", outcome);
      return;
    }
    if (outcome.status === "indeterminate") {
      this.rollbackUnknown(intentId, runtime, outcome);
      return;
    }
    this.rollbackDefinitive(intentId, outcome.status, outcome.error);
  }

  private rejectBeforeAttempt(intentId: number, error: unknown) {
    this.rollbackDefinitive(intentId, "not-started", error);
    this.pumpPreparations();
    this.pump();
  }

  private rollbackDefinitive(
    intentId: number,
    reason: "not-started" | "rejected",
    error: unknown,
  ) {
    const suffixIds: number[] = [];
    for (const entry of this.journal.values()) {
      if (!entry.terminal && entry.intentId >= intentId) {
        suffixIds.push(entry.intentId);
      }
    }
    const laterError = new Error(
      "Canceled because an earlier edit was not saved.",
    );
    try {
      this.options.preview.rollbackAndReplay({
        rollbackIntents: this.getIntentPreviews(suffixIds.slice().reverse()),
        replayIntents: this.getActiveIntentPreviews(
          (activeIntentId) => activeIntentId < intentId,
        ),
      });
    } catch (applyError) {
      // The preview may no longer match the journal, so require a reload but release the lock.
      this.markLocalPreviewResetFailure(
        intentId,
        applyError,
        "rejecting-suffix",
      );
      this.options.onListenerError?.(applyError);
    }
    try {
      for (const suffixIntentId of suffixIds) {
        this.removePendingEdit(suffixIntentId);
        this.options.preview.discardPrepared(suffixIntentId);
      }
      this.journal.rejectActiveSuffix(intentId, {
        rootReason: reason,
        rootError: error,
        laterError,
      });
      if (this.getReloadRequired() === undefined) {
        try {
          this.options.history.rollbackFrom(
            this.requireJournalEntry(intentId).historyStep,
          );
        } catch (historyError) {
          this.markLocalPreviewResetFailure(
            intentId,
            historyError,
            "rejecting-suffix",
          );
          this.options.onListenerError?.(historyError);
        }
      }
      this.syncRetainedHistoryPreviews();
    } catch (cleanupError) {
      // Settle the intents and release the lock even when cleanup fails.
      this.markLocalPreviewResetFailure(
        intentId,
        cleanupError,
        "rejecting-suffix",
      );
      this.options.onListenerError?.(cleanupError);
    }
    for (const suffixIntentId of suffixIds) {
      const suffixRuntime = this.runtimes.get(suffixIntentId);
      if (suffixRuntime === undefined) continue;
      const isRoot = suffixIntentId === intentId;
      settleRuntimeUnchanged(
        suffixRuntime,
        isRoot ? reason : "not-started",
        isRoot ? error : laterError,
      );
    }
    this.compactTerminalState();
    this.notifyChanged();
    this.pumpPreparations();
  }

  private markLocalPreviewResetFailure(
    intentId: number,
    error: unknown,
    handling: "keep-preview" | "rejecting-suffix",
  ) {
    if (this.getReloadRequired() !== undefined) return;
    const marked = this.options.reloadRequired.mark(
      freezeSpatialSkeletonReloadRequiredDetails({
        reason: "local-preview-reset-failed",
        intentId,
        cause: error,
      }),
    );
    this.requireMarkedReloadRequired();
    if (marked) {
      this.stoppedForReload = true;
      this.cancelUnsentForReloadRequired({ intentId, handling });
    } else {
      this.handleReloadRequired({ intentId, handling: "keep-preview" });
    }
  }

  private rollbackUnknown(
    intentId: number,
    runtime: QueueIntentRuntime<T["result"]>,
    outcome: Exclude<
      SpatialSkeletonEditRequestOutcome<T["result"]>,
      { status: "committed" }
    >,
  ) {
    this.enterReloadRequired(
      intentId,
      runtime,
      "indeterminate",
      outcome.error,
      "roll-back-preview",
    );
    const journalRecord = this.journal.get(intentId);
    if (
      journalRecord !== undefined &&
      (journalRecord.state.preview === "reserved" ||
        journalRecord.state.preview === "preparing" ||
        journalRecord.state.preview === "exact")
    ) {
      this.journal.setPreviewState(intentId, "rolled-back");
    }
    this.requireReloadFor(intentId, runtime, "indeterminate");
    this.notifyChanged();
  }

  private blockForReload(
    intentId: number,
    runtime: QueueIntentRuntime<T["result"]>,
    authority: "committed" | "indeterminate",
    error: unknown,
  ) {
    this.enterReloadRequired(
      intentId,
      runtime,
      authority,
      error,
      "keep-preview",
    );
    const journalRecord = this.journal.get(intentId);
    if (journalRecord !== undefined && !journalRecord.terminal) {
      this.requireReloadFor(intentId, runtime, authority);
    }
    this.notifyChanged();
  }

  /** Runs before the lock is kept, so cancellation reaches every attempt still waiting for a lock. */
  private enterReloadRequired(
    faultingIntentId: number,
    faultingRuntime: QueueIntentRuntime<T["result"]>,
    authority: "committed" | "indeterminate",
    error: unknown,
    handling: "keep-preview" | "roll-back-preview",
  ) {
    if (this.getReloadRequired() !== undefined) {
      this.handleReloadRequired({
        intentId: faultingIntentId,
        handling: "keep-preview",
      });
      faultingRuntime.lock?.keepLocked();
      return;
    }
    const marked = this.options.reloadRequired.mark(
      freezeSpatialSkeletonReloadRequiredDetails({
        reason:
          authority === "indeterminate"
            ? "authority-indeterminate"
            : "committed-preview-apply-failed",
        intentId: faultingIntentId,
        cause: error,
      }),
    );
    this.requireMarkedReloadRequired();
    if (marked) {
      this.stoppedForReload = true;
      this.cancelUnsentForReloadRequired({
        intentId: faultingIntentId,
        handling,
      });
    }
    faultingRuntime.lock?.keepLocked();
  }

  private requireMarkedReloadRequired() {
    const reloadRequired = this.options.reloadRequired.get();
    if (reloadRequired === undefined) {
      throw new Error("The Reload-required hook discarded its first value.");
    }
    return reloadRequired;
  }

  private requireReloadFor(
    intentId: number,
    runtime: QueueIntentRuntime<T["result"]>,
    authority: "committed" | "indeterminate",
  ) {
    this.journal.requireReloadFor(intentId, authority);
    runtime.outcome.resolve({
      status: "reload-required",
      reloadRequired: this.requireMarkedReloadRequired(),
    });
  }

  private handleReloadRequired(fault?: ReloadRequiredFault) {
    if (this.disposed) return;
    if (this.stoppedForReload) return;
    if (this.options.reloadRequired.get() === undefined) return;
    this.stoppedForReload = true;
    this.cancelUnsentForReloadRequired(fault);
    this.notifyChanged();
  }

  private cancelUnsentForReloadRequired(fault?: ReloadRequiredFault) {
    const cancellationError = new Error(
      "Canceled because another edit requires a page reload.",
    );
    this.options.history.reset();
    const canceled: Array<readonly [number, QueueIntentRuntime<T["result"]>]> =
      [];
    for (const [intentId, runtime] of this.runtimes) {
      const entry = this.journal.get(intentId);
      if (
        entry === undefined ||
        entry.terminal ||
        (fault !== undefined &&
          (intentId === fault.intentId ||
            (fault.handling === "rejecting-suffix" &&
              intentId > fault.intentId)))
      ) {
        continue;
      }
      const { submission } = runtime;
      const canceledBeforeCommit =
        submission === undefined ||
        submission.cancelBeforeCommit(cancellationError) === "canceled";
      if (entry.committedEditRequestAttempts.length !== 0) {
        // An earlier attempt committed, so keep the lock until reload.
        runtime.lock?.keepLocked();
        if (canceledBeforeCommit) {
          this.requireReloadFor(intentId, runtime, "committed");
        }
        continue;
      }
      if (submission !== undefined && !canceledBeforeCommit) {
        // The request was sent and must report its outcome.
        continue;
      }
      canceled.push([intentId, runtime]);
    }
    const rolledBackIds = new Set(canceled.map(([intentId]) => intentId));
    if (fault?.handling === "roll-back-preview") {
      rolledBackIds.add(fault.intentId);
    }
    const rollbackIntents = this.getIntentPreviews(
      [...rolledBackIds].sort((first, second) => second - first),
    );
    if (rollbackIntents.length !== 0) {
      try {
        this.options.preview.rollbackAndReplay({
          rollbackIntents,
          replayIntents: this.getActiveIntentPreviews(
            (intentId) => !rolledBackIds.has(intentId),
          ),
        });
      } catch (applyError) {
        this.options.onListenerError?.(applyError);
      }
    }

    for (const [intentId, runtime] of canceled) {
      this.removePendingEdit(intentId);
      try {
        this.options.preview.discardPrepared(intentId);
        this.journal.resolveUnchanged(
          intentId,
          "not-started",
          cancellationError,
        );
        settleRuntimeUnchanged(runtime, "not-started", cancellationError);
      } catch (journalError) {
        this.options.onListenerError?.(journalError);
      }
    }
    this.syncRetainedHistoryPreviews();
  }

  private finishSuccessfully(
    intentId: number,
    runtime: QueueIntentRuntime<T["result"]>,
    outcome: "committed" | "no-op",
  ) {
    const entry = this.requireJournalEntry(intentId);
    const lastResult = entry.committedEditRequestAttempts.at(-1)?.result;
    this.options.history.confirm(entry.historyStep);
    this.journal.resolveCommitted(intentId, outcome);
    this.removePendingEdit(intentId);
    runtime.lock?.release();
    runtime.outcome.resolve(
      outcome === "committed"
        ? committedSpatialSkeletonEditOutcome(lastResult)
        : unchangedSpatialSkeletonEditOutcome("no-op"),
    );
    this.compactTerminalState();
  }

  private cancelQueuedPair(
    oppositeIntentId: number,
    opposite: QueueIntentRuntime<T["result"]>,
    targetIntentId: number,
  ) {
    const target = this.runtimes.get(targetIntentId);
    const targetEntry = this.journal.get(targetIntentId);
    if (
      target === undefined ||
      targetEntry === undefined ||
      targetEntry.state.authority !== "queued" ||
      targetEntry.terminal
    ) {
      this.rejectBeforeAttempt(
        oppositeIntentId,
        new Error("The queued opposite can no longer be canceled."),
      );
      return;
    }
    try {
      const rollbackIntents = this.getIntentPreviews([targetIntentId]);
      if (rollbackIntents.length !== 0) {
        this.options.preview.rollbackAndReplay({
          rollbackIntents,
          replayIntents: [],
        });
      }
      // Neither preview was shown, so no inverse is needed to remove them.
      this.options.preview.discardPrepared(targetIntentId);
      this.options.preview.discardPrepared(oppositeIntentId);
      this.removePendingEdit(targetIntentId);
      this.removePendingEdit(oppositeIntentId);
      this.journal.setPreviewState(oppositeIntentId, "exact");
      this.journal.resolveQueuedCancellationPair(
        targetIntentId,
        oppositeIntentId,
      );
      this.options.history.confirm(targetEntry.historyStep);
      this.options.history.confirm(
        this.requireJournalEntry(oppositeIntentId).historyStep,
      );
      for (const runtime of [target, opposite]) {
        runtime.previewShown.resolve(true);
        runtime.outcome.resolve(unchangedSpatialSkeletonEditOutcome("no-op"));
      }
      this.compactTerminalState();
      this.notifyChanged();
      this.pumpPreparations();
      this.pump();
    } catch (error) {
      // Rejecting only the opposite would leave the target free to start.
      this.rejectBeforeAttempt(targetIntentId, error);
    }
  }

  private requirePreparedPlan(entry: { readonly plan?: T["plan"] }): T["plan"] {
    if (entry.plan === undefined) {
      throw new Error(
        "An unprepared intent cannot start a server edit request.",
      );
    }
    return entry.plan;
  }

  private releasePreparationInputs(intentId: number) {
    const runtime = this.runtimes.get(intentId);
    runtime?.inputAbortController?.abort(
      new DOMException("Intent preparation ended.", "AbortError"),
    );
    runtime?.releaseAdmissionInputs?.();
    if (runtime !== undefined) {
      runtime.inputAbortController = undefined;
      runtime.releaseAdmissionInputs = undefined;
    }
  }

  private removePendingEdit(intentId: number) {
    this.releasePreparationInputs(intentId);
    try {
      this.options.pendingEdit?.remove(intentId);
    } catch (error) {
      this.options.onListenerError?.(error);
    }
  }

  private requireJournalEntry(intentId: number) {
    const entry = this.journal.get(intentId);
    if (entry === undefined) {
      throw new Error(`Missing optimistic intent journal entry ${intentId}.`);
    }
    return entry;
  }

  private isTerminal(intentId: number) {
    return this.journal.get(intentId)?.terminal ?? true;
  }

  private requireActive() {
    if (this.disposed) {
      throw new SpatialSkeletonEditQueueDisposedError();
    }
  }

  private requireEditingAllowed() {
    const reloadRequired = this.getReloadRequired();
    if (reloadRequired !== undefined) {
      throw new SpatialSkeletonReloadRequiredError(reloadRequired);
    }
  }

  private notifyChanged() {
    try {
      this.changed.dispatch();
    } catch (error) {
      try {
        this.options.onListenerError?.(error);
      } catch {
        // Reporting is best effort.
      }
    }
  }
}
