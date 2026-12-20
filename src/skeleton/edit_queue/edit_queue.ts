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
 * @file Moves each Execute, Undo or Redo intent from admission through preview
 * and edit requests to settlement, rolling back its preview and history when
 * the authority rejects it.
 */

import type {
  SpatialSkeletonIntentDescription,
  SpatialSkeletonIntentPlan,
  SpatialSkeletonEditRequestOutcome,
  SpatialSkeletonIntentPreview,
  SpatialSkeletonEditPlanner,
  SpatialSkeletonHistoryPort,
  SpatialSkeletonPendingEditPort,
  SpatialSkeletonPreviewPort,
  SpatialSkeletonPreviewHistoryRecipe,
  SpatialSkeletonCommittedEditRequestAttempt,
} from "#src/skeleton/edit_queue/api.js";
import {
  SpatialSkeletonInspectionRequiredError,
  SpatialSkeletonEditQueueCapacityError,
} from "#src/skeleton/edit_queue/edit_errors.js";
import type {
  SpatialSkeletonIntentKind,
  SpatialSkeletonIntentRecord,
} from "#src/skeleton/edit_queue/edit_intent_journal.js";
import { SpatialSkeletonIntentJournal } from "#src/skeleton/edit_queue/edit_intent_journal.js";
import {
  buildSpatialSkeletonEditQueueRows,
  buildSpatialSkeletonEditRecentActivity,
} from "#src/skeleton/edit_queue/edit_queue_rows.js";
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
} from "#src/skeleton/edit_queue/request_scheduler.js";
import type {
  SpatialSkeletonEditExecution,
  SpatialSkeletonSessionEditQueue,
  SpatialSkeletonEditOutcome,
  SpatialSkeletonReloadRequiredDetails,
  SpatialSkeletonAuthorityLabels,
  SpatialSkeletonReloadRequiredPort,
} from "#src/skeleton/edit_queue/types.js";
import {
  committedSpatialSkeletonEditOutcome,
  freezeSpatialSkeletonReloadRequiredDetails,
  SpatialSkeletonReloadRequiredError,
  unchangedSpatialSkeletonEditOutcome,
} from "#src/skeleton/edit_queue/types.js";
import { NullarySignal } from "#src/util/signal.js";

export interface SpatialSkeletonEditQueueHistoryOptions<
  TInput,
  THistoryStep,
  TPlan,
  TPreview,
  TEditRequest,
  TResult,
  TReconciliation,
  TInversePreview,
> {
  readonly journal: QueueIntentJournal<
    TInput,
    TPlan,
    THistoryStep,
    TPreview,
    TInversePreview,
    TEditRequest,
    TResult
  >;
  readonly runtimes: Map<number, QueueIntentRuntime<TResult>>;
  readonly history: SpatialSkeletonHistoryPort<TInput, THistoryStep>;
  readonly preview: SpatialSkeletonPreviewPort<
    TPreview,
    TReconciliation,
    TInversePreview
  >;
}

/** Read-only recipe and retention queries over canonical engine state. */
class SpatialSkeletonEditQueueHistory<
  TInput,
  THistoryStep,
  TPlan,
  TPreview,
  TEditRequest,
  TResult,
  TReconciliation,
  TInversePreview,
> {
  constructor(
    private readonly options: SpatialSkeletonEditQueueHistoryOptions<
      TInput,
      THistoryStep,
      TPlan,
      TPreview,
      TEditRequest,
      TResult,
      TReconciliation,
      TInversePreview
    >,
  ) {}

  getQueuedOppositeTarget(
    kind: SpatialSkeletonIntentKind,
    historyEntryId: string | number,
    dependencySequences: readonly number[],
  ) {
    if (kind === "execute") return undefined;
    for (const dependencyId of [...dependencySequences].reverse()) {
      const dependency = this.options.journal.get(dependencyId);
      if (
        dependency !== undefined &&
        !dependency.terminal &&
        dependency.state.authority === "queued" &&
        dependency.metadata.historyEntryId === historyEntryId &&
        dependency.kind !== kind &&
        !this.hasUnresolvedSameEntryDependency(dependency.sequence)
      ) {
        return dependency.sequence;
      }
    }
    return undefined;
  }

  getPreviewedQueuedOppositeTarget(kind: "undo" | "redo") {
    const historyEntryId = this.options.history.getPreviewedEntryId(kind);
    if (historyEntryId === undefined) return undefined;
    return this.options.journal
      .getEntries({ includeTerminal: false })
      .reverse()
      .find(
        (entry) =>
          entry.metadata.historyEntryId === historyEntryId &&
          entry.kind !== kind &&
          entry.state.authority === "queued" &&
          !this.hasUnresolvedSameEntryDependency(entry.sequence),
      )?.sequence;
  }

  private hasUnresolvedSameEntryDependency(intentId: number) {
    const entry = this.options.journal.get(intentId);
    if (entry === undefined) return false;
    return this.options.journal
      .getBlockingDependencies(intentId)
      .some(
        (dependencyId) =>
          this.options.journal.get(dependencyId)?.metadata.historyEntryId ===
          entry.metadata.historyEntryId,
      );
  }

  getActiveIntentPreviews(excludeIntentId?: number) {
    return this.options.journal
      .getEntries({ includeTerminal: false })
      .filter(
        (entry) =>
          entry.sequence !== excludeIntentId && entry.state.preview === "exact",
      )
      .flatMap((entry) => this.getIntentPreview(entry.sequence));
  }

  getIntentPreviews(intentIds: readonly number[]) {
    return intentIds.flatMap((intentId) => this.getIntentPreview(intentId));
  }

  private getIntentPreview(
    intentId: number,
  ): readonly SpatialSkeletonIntentPreview<TPreview, TInversePreview>[] {
    const entry = this.options.journal.get(intentId);
    const preview = entry?.requestedResult.value;
    const inversePreview = entry?.inverseDelta.value;
    return preview === undefined || inversePreview === undefined
      ? []
      : [{ intentId, preview, inversePreview }];
  }

  getHistoryRecipeByEntryId(
    historyEntryId: string | number,
  ):
    | SpatialSkeletonPreviewHistoryRecipe<TPlan, TPreview, TInversePreview>
    | undefined {
    const candidates = this.options.journal
      .getEntries()
      .filter(
        (entry) =>
          entry.metadata.historyEntryId === historyEntryId &&
          entry.requestedResult.value !== undefined,
      );
    return this.createHistoryRecipe(
      candidates.find((candidate) => candidate.kind === "execute") ??
        candidates.at(-1),
    );
  }

  getExecuteInput(historyEntryId: string | number) {
    const candidates = this.options.journal
      .getEntries()
      .filter((entry) => entry.metadata.historyEntryId === historyEntryId);
    return (
      candidates.find((candidate) => candidate.kind === "execute") ??
      candidates.at(-1)
    )?.metadata.input;
  }

  getExecuteInputPreparation(historyEntryId: string | number) {
    return this.options.journal
      .getEntries()
      .find(
        (entry) =>
          entry.kind === "execute" &&
          entry.metadata.historyEntryId === historyEntryId,
      )?.metadata.inputPreparation;
  }

  private createHistoryRecipe(
    entry:
      | QueueIntentRecord<
          TInput,
          TPlan,
          THistoryStep,
          TPreview,
          TInversePreview,
          TEditRequest,
          TResult
        >
      | undefined,
  ) {
    const preview = entry?.requestedResult.value;
    return entry === undefined ||
      preview === undefined ||
      entry.metadata.plan === undefined
      ? undefined
      : {
          plan: entry.metadata.plan,
          preview,
          inversePreview: entry.inverseDelta.value,
        };
  }

  refreshRecipeFromRedo(
    redoEntry: QueueIntentRecord<
      TInput,
      TPlan,
      THistoryStep,
      TPreview,
      TInversePreview,
      TEditRequest,
      TResult
    >,
    intentPreview: SpatialSkeletonIntentPreview<TPreview, TInversePreview>,
  ) {
    if (redoEntry.kind !== "redo") return;
    const executeRecord = this.options.journal
      .getEntries()
      .find(
        (entry) =>
          entry.kind === "execute" &&
          entry.metadata.historyEntryId === redoEntry.metadata.historyEntryId,
      );
    if (executeRecord === undefined) {
      throw new Error(
        `History entry ${redoEntry.metadata.historyEntryId} lost its canonical Execute recipe.`,
      );
    }
    this.options.journal.refreshRetainedRecord(executeRecord.sequence, {
      requestedResult: { value: intentPreview.preview },
      inverseDelta: { value: intentPreview.inversePreview },
      metadata: {
        ...executeRecord.metadata,
        plan: redoEntry.metadata.plan,
      },
    });
  }

  syncRetainedHistoryResources() {
    const retainedEntryIds = new Set(
      this.options.history.getRetainedEntryIds(),
    );
    const previews = this.options.journal
      .getEntries()
      .filter(
        (entry) =>
          entry.kind === "execute" &&
          retainedEntryIds.has(entry.metadata.historyEntryId),
      )
      .flatMap((entry) => {
        const preview = entry.requestedResult.value;
        return preview === undefined ? [] : [preview];
      });
    this.options.preview.setRetainedHistoryPreviews(previews);
  }

  compactTerminalState() {
    const retainedEntryIds = new Set(
      this.options.history.getRetainedEntryIds(),
    );
    const executeSequences = this.options.journal
      .getEntries()
      .filter(
        (entry) =>
          entry.kind === "execute" &&
          retainedEntryIds.has(entry.metadata.historyEntryId),
      )
      .map(({ sequence }) => sequence);
    this.syncRetainedHistoryResources();
    this.options.journal.compactTerminalRecords({
      retainRecent: this.options.history.capacity,
      preserveSequences: executeSequences,
    });
    for (const [intentId, runtime] of this.options.runtimes) {
      if (runtime.outcome.settled) this.options.runtimes.delete(intentId);
    }
  }
}

export interface PromiseResolver<T> {
  readonly promise: Promise<T>;
  readonly settled: boolean;
  resolve(value: T | PromiseLike<T>): void;
  reject(reason?: unknown): void;
}

function createPromiseResolver<T>(): PromiseResolver<T> {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  let settled = false;
  return {
    promise,
    get settled() {
      return settled;
    },
    resolve(value) {
      if (settled) return;
      settled = true;
      resolve(value);
    },
    reject(reason) {
      if (settled) return;
      settled = true;
      reject(reason);
    },
  };
}

export class SpatialSkeletonEditQueueDisposedError extends Error {
  constructor() {
    super("The optimistic queue was disposed before the intent settled.");
    this.name = "SpatialSkeletonEditQueueDisposedError";
  }
}

export interface SpatialSkeletonEditQueueOptions<
  TInput,
  THistoryStep,
  TPlan,
  TPreview,
  TEditRequest,
  TResult,
  TReconciliation,
  TInversePreview = TPreview,
> {
  readonly planner: SpatialSkeletonEditPlanner<
    TInput,
    TPlan,
    TPreview,
    TEditRequest,
    TResult,
    TReconciliation,
    TInversePreview
  >;
  readonly preview: SpatialSkeletonPreviewPort<
    TPreview,
    TReconciliation,
    TInversePreview
  >;
  readonly history: SpatialSkeletonHistoryPort<TInput, THistoryStep>;
  readonly attempts: SpatialSkeletonRequestScheduler<TEditRequest, TResult>;
  readonly pendingEdit?: SpatialSkeletonPendingEditPort;
  /** Layer-scoped, first-write-wins Reload-required state owned by SpatialSkeletonEditSession. */
  readonly reloadRequired: SpatialSkeletonReloadRequiredPort;
  readonly onListenerError?: (error: unknown) => void;
}

export interface PreviewValue<T> {
  value?: T;
}

export interface QueueMetadata<TInput, TPlan, THistoryStep> {
  readonly input: TInput;
  readonly plan?: TPlan;
  readonly inputPreparation?: SpatialSkeletonQueueInputPreparation;
  readonly historyStep: THistoryStep;
  readonly historyEntryId: string | number;
  readonly operation: string;
  readonly commandLabel?: string;
  readonly authorityLabels?: SpatialSkeletonAuthorityLabels;
}

type QueueIntentRecord<
  TInput,
  TPlan,
  THistoryStep,
  TPreview,
  TInversePreview,
  TEditRequest,
  TResult,
> = SpatialSkeletonIntentRecord<
  PreviewValue<TPreview>,
  PreviewValue<TInversePreview>,
  QueueMetadata<TInput, TPlan, THistoryStep>,
  SpatialSkeletonCommittedEditRequestAttempt<TEditRequest, TResult>
>;

type QueueIntentJournal<
  TInput,
  TPlan,
  THistoryStep,
  TPreview,
  TInversePreview,
  TEditRequest,
  TResult,
> = SpatialSkeletonIntentJournal<
  string | number,
  PreviewValue<TPreview>,
  PreviewValue<TInversePreview>,
  QueueMetadata<TInput, TPlan, THistoryStep>,
  SpatialSkeletonCommittedEditRequestAttempt<TEditRequest, TResult>
>;

/**
 * The only non-canonical per-intent runtime state. Semantic plan state,
 * lifecycle, attempts, dependencies, and history identity live in the journal.
 */
interface QueueIntentRuntime<TResult> {
  readonly previewShown: PromiseResolver<boolean>;
  readonly outcome: PromiseResolver<SpatialSkeletonEditOutcome<TResult>>;
  inputAbortController?: AbortController;
  releaseAdmissionInputs?: () => void;
  lock?: SpatialSkeletonEditRequestLock;
  submission?: SpatialSkeletonEditRequestAttemptSubmission<TResult>;
}

function createSpatialSkeletonNoOpExecution<TResult>(value: boolean) {
  const promise = Promise.resolve(value) as SpatialSkeletonEditExecution<
    boolean,
    TResult
  >;
  Object.defineProperties(promise, {
    acceptedByQueue: { value: Promise.resolve() },
    outcome: {
      value: Promise.resolve(unchangedSpatialSkeletonEditOutcome("no-op")),
    },
  });
  return promise;
}

function createSpatialSkeletonReloadRequiredExecution<TResult>(
  reloadRequired: SpatialSkeletonReloadRequiredDetails,
) {
  const error = new SpatialSkeletonReloadRequiredError(reloadRequired);
  const promise = Promise.reject(error) as SpatialSkeletonEditExecution<
    boolean,
    TResult
  >;
  Object.defineProperties(promise, {
    acceptedByQueue: { value: Promise.reject(error) },
    settled: {
      value: Promise.resolve(
        unchangedSpatialSkeletonEditOutcome("not-started", error),
      ),
    },
  });
  // `acceptedByQueue` may be deliberately ignored by direct callers observing the
  // main execution promise.
  void promise.acceptedByQueue.catch(() => undefined);
  return promise;
}

function createSpatialSkeletonExecution<TResult>(
  runtime: QueueIntentRuntime<TResult>,
) {
  const execution = runtime.previewShown
    .promise as SpatialSkeletonEditExecution<boolean, TResult>;
  Object.defineProperties(execution, {
    acceptedByQueue: { value: Promise.resolve() },
    outcome: { value: runtime.outcome.promise },
  });
  return execution;
}

let nextSpatialSkeletonEditQueueInstanceId = 1;

/**
 * Datasource-neutral optimistic queue for logical user/history intents.
 *
 * The engine owns admission, dependency order, lifecycle, history settlement,
 * rollback closure selection, physical-attempt scheduling, and reload-required
 * lease ownership. Provider ports own opaque preview values and plan
 * details.
 */
export class SpatialSkeletonEditQueue<
  TInput,
  THistoryStep,
  TPlan,
  TPreview,
  TEditRequest,
  TResult,
  TReconciliation,
  TInversePreview = TPreview,
> implements SpatialSkeletonSessionEditQueue {
  private readonly journal: QueueIntentJournal<
    TInput,
    TPlan,
    THistoryStep,
    TPreview,
    TInversePreview,
    TEditRequest,
    TResult
  >;

  private readonly runtimes = new Map<number, QueueIntentRuntime<TResult>>();
  private readonly queueInstanceId = nextSpatialSkeletonEditQueueInstanceId++;
  private readonly changed = new NullarySignal();
  private readonly historyOperations: SpatialSkeletonEditQueueHistory<
    TInput,
    THistoryStep,
    TPlan,
    TPreview,
    TEditRequest,
    TResult,
    TReconciliation,
    TInversePreview
  >;
  private readonly options: SpatialSkeletonEditQueueOptions<
    TInput,
    THistoryStep,
    TPlan,
    TPreview,
    TEditRequest,
    TResult,
    TReconciliation,
    TInversePreview
  >;
  private handledReloadRequired?: SpatialSkeletonReloadRequiredDetails;
  private intentPreviewSubscriptionCleanup?: () => void;
  private readonly disposalCompletionResolver = createPromiseResolver<void>();
  private activePlanCount = 0;
  private authorityGeneration = 0;
  private disposed = false;

  constructor(
    options: SpatialSkeletonEditQueueOptions<
      TInput,
      THistoryStep,
      TPlan,
      TPreview,
      TEditRequest,
      TResult,
      TReconciliation,
      TInversePreview
    >,
  ) {
    this.options = options;
    this.journal = new SpatialSkeletonIntentJournal(options.history.capacity);
    this.historyOperations = new SpatialSkeletonEditQueueHistory({
      journal: this.journal,
      runtimes: this.runtimes,
      history: options.history,
      preview: options.preview,
    });
    this.intentPreviewSubscriptionCleanup =
      options.preview.subscribeIntentPreviews((intentPreviews) =>
        this.refreshIntentPreviews(intentPreviews),
      );
  }

  submitExecute(
    input: TInput,
    queueInput:
      | SpatialSkeletonQueueInput
      | SpatialSkeletonQueueInputPreparation,
  ): SpatialSkeletonEditExecution<boolean, TResult> {
    return this.submitIntent(input, "execute", queueInput);
  }

  submitUndo(): SpatialSkeletonEditExecution<boolean, TResult> {
    return this.submitIntent(undefined, "undo");
  }

  submitRedo(): SpatialSkeletonEditExecution<boolean, TResult> {
    return this.submitIntent(undefined, "redo");
  }

  private submitIntent(
    input: TInput | undefined,
    kind: SpatialSkeletonIntentKind,
    queueInput?:
      | SpatialSkeletonQueueInput
      | SpatialSkeletonQueueInputPreparation,
  ): SpatialSkeletonEditExecution<boolean, TResult> {
    this.requireActive();
    this.requireEditingAllowed();
    const capacityCoalescingTarget =
      kind === "execute"
        ? undefined
        : this.historyOperations.getPreviewedQueuedOppositeTarget(kind);
    if (!this.journal.canAdmit(capacityCoalescingTarget)) {
      throw new SpatialSkeletonEditQueueCapacityError(this.journal.capacity);
    }
    let inputPreparation =
      queueInput !== undefined && "acquire" in queueInput
        ? queueInput
        : undefined;
    let releaseAdmissionInputs = inputPreparation?.validate("execute");
    const reservation = this.journal.reserveSequence();
    let historyStep: THistoryStep | undefined;
    try {
      historyStep =
        kind === "execute"
          ? this.options.history.pushExecute(input!)
          : kind === "undo"
            ? this.options.history.pushUndo()
            : this.options.history.pushRedo();
    } catch (error) {
      this.journal.cancelSequenceReservation(reservation);
      releaseAdmissionInputs?.();
      throw error;
    }
    if (historyStep === undefined) {
      this.journal.cancelSequenceReservation(reservation);
      releaseAdmissionInputs?.();
      return createSpatialSkeletonNoOpExecution<TResult>(false);
    }
    let historyStepId: string | number;
    let historyEntryId: string | number;
    let descriptor: SpatialSkeletonIntentDescription &
      Partial<SpatialSkeletonIntentPlan<TPlan, TPreview>>;
    let historyDependencySequences: number[];
    let intentInput: TInput;
    let coalescesSequence: number | undefined;
    try {
      historyStepId = this.options.history.getStepId(historyStep);
      historyEntryId = this.options.history.getEntryId(historyStep);
      historyDependencySequences = this.options.history
        .getSemanticDependencyStepIds(historyStep)
        .flatMap((stepId) => {
          const dependency = this.journal.getByHistoryStep(stepId);
          return dependency === undefined ? [] : [dependency.sequence];
        });
      coalescesSequence =
        this.historyOperations.getQueuedOppositeTarget(
          kind,
          historyEntryId,
          historyDependencySequences,
        ) ?? capacityCoalescingTarget;
      intentInput =
        kind === "execute"
          ? input!
          : this.historyOperations.getExecuteInput(historyEntryId)!;
      if (intentInput === undefined) {
        throw new Error("Command history lost its canonical intent.");
      }
      if (kind !== "execute") {
        inputPreparation =
          this.historyOperations.getExecuteInputPreparation(historyEntryId);
      }
      const target =
        coalescesSequence === undefined
          ? undefined
          : this.journal.get(coalescesSequence);
      if (target !== undefined) {
        descriptor = {
          operation: target.metadata.operation,
          commandLabel: target.metadata.commandLabel,
          authorityLabels: target.metadata.authorityLabels,
          logicalResources: target.resources,
          preview: target.requestedResult.value,
          plan: target.metadata.plan,
        };
      } else if (kind === "execute") {
        if (queueInput === undefined)
          throw new Error("Execute is missing its input policy.");
        descriptor =
          inputPreparation !== undefined
            ? this.options.planner.describeIntent(intentInput)
            : this.options.planner.planIntent(intentInput, {
                intentId: reservation.sequence,
                kind,
                queueInput: queueInput as SpatialSkeletonQueueInput,
              });
      } else {
        const recipe =
          this.historyOperations.getHistoryRecipeByEntryId(historyEntryId);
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
            throw new Error("History is missing its exact recipe.");
          }
          descriptor = this.options.planner.planIntent(intentInput, {
            intentId: reservation.sequence,
            kind,
            recipe,
          });
        }
      }
    } catch (error) {
      this.journal.cancelSequenceReservation(reservation);
      this.options.history.abandonLatest(historyStep);
      releaseAdmissionInputs?.();
      throw error;
    }
    let admitted;
    try {
      admitted = this.journal.admit(
        {
          kind: kind,
          historyStepId,
          resources: descriptor.logicalResources ?? [
            {
              handle: spatialSkeletonLogicalSegment("queue-input-preparation"),
              access: "write" as const,
            },
          ],
          semanticDependencySequences: [
            ...historyDependencySequences,
            ...(descriptor.semanticDependencies ?? []),
            // Unknown preparation resources form a conservative layer barrier.
            // New intents acquire their inputs against the preceding exact state.
            ...this.journal
              .getEntries({ includeTerminal: false })
              .filter(
                (entry) =>
                  (kind === "execute" && inputPreparation !== undefined) ||
                  descriptor.plan === undefined ||
                  entry.metadata.plan === undefined,
              )
              .map((entry) => entry.sequence),
          ],
          requestedResult: { value: descriptor.preview },
          inverseDelta: {},
          metadata: {
            input: intentInput,
            plan: descriptor.plan,
            inputPreparation,
            historyStep,
            historyEntryId,
            operation: descriptor.operation,
            commandLabel: descriptor.commandLabel,
            authorityLabels: descriptor.authorityLabels,
          },
          coalescesSequence,
        },
        reservation,
      );
    } catch (error) {
      this.journal.cancelSequenceReservation(reservation);
      this.options.history.abandonLatest(historyStep);
      releaseAdmissionInputs?.();
      throw error;
    }
    const runtime: QueueIntentRuntime<TResult> = {
      previewShown: createPromiseResolver<boolean>(),
      outcome: createPromiseResolver<SpatialSkeletonEditOutcome<TResult>>(),
      releaseAdmissionInputs,
    };
    void runtime.previewShown.promise.catch(() => undefined);
    void runtime.outcome.promise.catch(() => undefined);
    this.runtimes.set(admitted.sequence, runtime);
    this.historyOperations.syncRetainedHistoryResources();
    if (descriptor.pendingEdit !== undefined) {
      try {
        this.options.pendingEdit?.publish(
          admitted.sequence,
          kind,
          descriptor.pendingEdit,
        );
      } catch (error) {
        this.options.onListenerError?.(error);
      }
    }
    this.notifyChanged();
    if (coalescesSequence !== undefined) {
      this.coalesceQueuedOpposite(
        admitted.sequence,
        runtime,
        coalescesSequence,
      );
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

  undoLatest() {
    const reloadRequired = this.getReloadRequired();
    if (reloadRequired !== undefined) {
      return createSpatialSkeletonReloadRequiredExecution<TResult>(
        reloadRequired,
      );
    }
    return this.submitHistoryTransition("undo");
  }

  redoLatest() {
    const reloadRequired = this.getReloadRequired();
    if (reloadRequired !== undefined) {
      return createSpatialSkeletonReloadRequiredExecution<TResult>(
        reloadRequired,
      );
    }
    return this.submitHistoryTransition("redo");
  }

  hasUnconfirmedActions() {
    return (
      this.getReloadRequired() !== undefined ||
      this.journal.hasUnresolvedIntents
    );
  }

  getReloadRequired() {
    return this.options.reloadRequired.get();
  }

  handleReloadRequiredLatched(
    reloadRequired: SpatialSkeletonReloadRequiredDetails,
  ) {
    this.options.reloadRequired.mark(reloadRequired);
    this.handleReloadRequired();
  }

  getProtectedPreviewSegmentIds() {
    return [
      ...new Set([
        ...this.options.preview.getProtectedSegmentIds(),
        ...this.journal
          .getEntries({ includeTerminal: false })
          .flatMap(
            (entry) =>
              entry.metadata.inputPreparation?.getProtectedSegmentIds() ?? [],
          ),
      ]),
    ];
  }

  ownsAuthoritativeReadSegment(segmentId: bigint) {
    return this.options.preview.ownsAuthoritativeReadSegment(segmentId);
  }

  getSnapshot() {
    return buildSpatialSkeletonEditQueueRows(
      this.journal.getEntries(),
      this.queueInstanceId,
    );
  }

  getRecentActivity() {
    return buildSpatialSkeletonEditRecentActivity(
      this.journal.getEntries(),
      this.options.history.capacity,
    );
  }

  dispose() {
    if (this.disposed) return this.disposalCompletionResolver.promise;
    this.disposed = true;
    this.intentPreviewSubscriptionCleanup?.();
    this.intentPreviewSubscriptionCleanup = undefined;
    this.options.attempts.dispose();
    const runtimes = [...this.runtimes.entries()];
    const disposalError = new SpatialSkeletonEditQueueDisposedError();

    const rollbackIntents = this.historyOperations.getIntentPreviews(
      runtimes.map(([intentId]) => intentId).sort((a, b) => b - a),
    );
    if (rollbackIntents.length !== 0) {
      try {
        this.options.preview.rollbackAndReplay({
          rollbackIntents,
          replayIntents: [],
        });
      } catch (error) {
        this.markLocalPreviewResetFailure(rollbackIntents[0]!.intentId, error);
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
    this.historyOperations.syncRetainedHistoryResources();
    this.notifyChanged();
    this.resolveDisposalCompletionIfReady();
    return this.disposalCompletionResolver.promise;
  }

  private refreshIntentPreviews(
    intentPreviews: readonly SpatialSkeletonIntentPreview<
      TPreview,
      TInversePreview
    >[],
  ) {
    if (this.disposed || intentPreviews.length === 0) return;
    try {
      this.journal.refreshIntentPreviews(
        intentPreviews.map(({ intentId, preview, inversePreview }) => ({
          sequence: intentId,
          requestedResult: { value: preview },
          inverseDelta: { value: inversePreview },
        })),
      );
    } catch (error) {
      // Preview adoption has already completed. A listener invariant is a
      // reporting-only fault and must never trigger preview rollback or a
      // datasource retry.
      try {
        this.options.onListenerError?.(error);
      } catch {
        // Reporting is best effort after an already-adopted publication.
      }
    }
  }

  private submitHistoryTransition(kind: "undo" | "redo") {
    return kind === "undo" ? this.submitUndo() : this.submitRedo();
  }

  private startPreparation(
    intentId: number,
    runtime: QueueIntentRuntime<TResult>,
  ) {
    this.journal.setPreviewState(intentId, "preparing");
    this.notifyChanged();
    // Admission and its truthful preparation cue are observable before any
    // potentially expensive reducer/materialization work begins. Warm exact
    // previews still publish on the next microtask and never wait for a lease.
    void Promise.resolve().then(() => this.preparePreview(intentId, runtime));
  }

  private async preparePreview(
    intentId: number,
    runtime: QueueIntentRuntime<TResult>,
  ): Promise<void> {
    try {
      let entry = this.requireJournalEntry(intentId);
      if (this.disposed || this.isTerminal(intentId)) return;
      let acquired: SpatialSkeletonPreparedQueueInput | undefined;
      const generation = this.authorityGeneration;
      try {
        const compilingInputs = entry.metadata.plan === undefined;
        if (compilingInputs) {
          const inputs = entry.metadata.inputPreparation;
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
          const compiled = this.options.planner.planIntent(
            entry.metadata.input,
            {
              intentId,
              kind: "execute",
              queueInput: acquired.input,
            },
          );
          this.journal.refreshIntentPreviews([
            {
              sequence: intentId,
              requestedResult: { value: compiled.preview },
              inverseDelta: {},
              metadata: { ...entry.metadata, plan: compiled.plan },
            },
          ]);
          entry = this.requireJournalEntry(intentId);
          if (compiled.pendingEdit !== undefined) {
            this.options.pendingEdit?.publish(
              intentId,
              entry.kind,
              compiled.pendingEdit,
            );
          }
        }
        const historyRecipe =
          entry.kind === "execute" || compilingInputs
            ? undefined
            : this.historyOperations.getHistoryRecipeByEntryId(
                entry.metadata.historyEntryId,
              );
        const descriptor =
          historyRecipe === undefined || entry.kind === "execute"
            ? undefined
            : this.options.planner.planIntent(entry.metadata.input, {
                intentId,
                kind: entry.kind,
                recipe: historyRecipe,
              });
        const previewValue = descriptor?.preview ?? entry.requestedResult.value;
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
          const latest = this.historyOperations.getHistoryRecipeByEntryId(
            entry.metadata.historyEntryId,
          );
          if (
            latest?.preview !== historyRecipe.preview ||
            latest?.inversePreview !== historyRecipe.inversePreview
          ) {
            // Authority may finish while an asynchronous history preview is
            // preparing. Discard that candidate and use the corrected recipe.
            this.options.preview.discardPrepared(intentId);
            return this.preparePreview(intentId, runtime);
          }
        }
        // Store the initially prepared pair before publication. If publication
        // rebuilds against a newer retained/read generation, its synchronous
        // artifact notification must remain the last writer of the inverse.
        this.journal.refreshIntentPreviews([
          {
            sequence: intentId,
            requestedResult: { value: prepared.preview },
            inverseDelta: { value: prepared.inversePreview },
            metadata:
              descriptor === undefined
                ? undefined
                : { ...entry.metadata, plan: descriptor.plan },
          },
        ]);
        acquired?.assertCurrent();
        this.options.preview.stagePreview(intentId, prepared.preview);
        // A Redo whose Execute was canceled before input compilation publishes
        // its inspection seed once, then becomes the canonical history recipe.
        if (compilingInputs && entry.kind === "redo") {
          const stagedRecord = this.requireJournalEntry(intentId);
          this.historyOperations.refreshRecipeFromRedo(stagedRecord, {
            intentId,
            preview: stagedRecord.requestedResult.value!,
            inversePreview: stagedRecord.inverseDelta.value!,
          });
        }
        this.historyOperations.syncRetainedHistoryResources();
        this.removePendingEdit(intentId);
        this.journal.setPreviewState(intentId, "exact");
        this.notifyChanged();
        this.pumpPreparations();
        this.pump();
        // Start any now-unblocked plan before exposing exact-preview
        // completion. The promise still means only "preview is exact", but a
        // caller that immediately observes a synchronous adapter does not race
        // the queue's own pump microtask.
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
          this.journal.refreshIntentPreviews([
            {
              sequence: intentId,
              requestedResult: {},
              inverseDelta: {},
              metadata: {
                ...this.requireJournalEntry(intentId).metadata,
                plan: undefined,
              },
            },
          ]);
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

  /**
   * Starts every independent preparation whose logical predecessors already
   * own an exact preview. Preparing work never waits for authority, but a
   * touching intent must not reduce against a workspace that is still missing
   * an earlier local delta.
   */
  private pumpPreparations() {
    if (this.disposed || this.getReloadRequired() !== undefined) return;
    for (const [intentId, runtime] of this.runtimes) {
      const entry = this.journal.get(intentId);
      if (
        entry === undefined ||
        entry.terminal ||
        entry.state.preview !== "reserved"
      ) {
        continue;
      }
      const waitsForPreview = entry.dependencySequences.some((dependencyId) => {
        const dependency = this.journal.get(dependencyId);
        return (
          dependency !== undefined &&
          !dependency.terminal &&
          (dependency.state.preview === "reserved" ||
            dependency.state.preview === "preparing")
        );
      });
      if (waitsForPreview) continue;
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
    const entry = this.journal
      .getEntries({ includeTerminal: false })
      .sort((a, b) => a.sequence - b.sequence)[0];
    if (
      entry === undefined ||
      entry.state.preview !== "exact" ||
      entry.state.authority !== "queued" ||
      this.journal.getBlockingDependencies(entry.sequence).length !== 0
    ) {
      return;
    }
    const runtime = this.runtimes.get(entry.sequence);
    if (runtime === undefined) return;
    if (!this.journal.claimAuthorityPlan(entry.sequence)) return;
    ++this.activePlanCount;
    this.notifyChanged();
    void this.runPlan(entry.sequence, runtime);
  }

  private async runPlan(
    intentId: number,
    runtime: QueueIntentRuntime<TResult>,
  ) {
    try {
      const entry = this.requireJournalEntry(intentId);
      const context = () => this.createPlanContext(intentId);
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
        const submission =
          runtime.lock === undefined
            ? this.options.attempts.schedule(entry.kind, {
                materializeEditRequest: attempt.materializeEditRequest,
                onLockAcquired: (lock) => {
                  runtime.lock = lock;
                },
                onCommitStarting: () => {
                  if (this.journal.markAuthorityCommitStarted(intentId)) {
                    this.notifyChanged();
                  }
                },
              })
            : this.options.attempts.runWithLock(runtime.lock, entry.kind, {
                materializeEditRequest: attempt.materializeEditRequest,
                onLockAcquired: (lock) => {
                  runtime.lock = lock;
                },
                onCommitStarting: () => {
                  if (this.journal.markAuthorityCommitStarted(intentId)) {
                    this.notifyChanged();
                  }
                },
              });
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
        if (attemptOutcome.editRequest === undefined) {
          throw new Error(
            "A committed edit request settlement lost its request.",
          );
        }
        this.journal.recordCommittedEditRequestAttempt(
          intentId,
          Object.freeze({
            editRequest: attemptOutcome.editRequest,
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
      if (
        this.requireJournalEntry(intentId).committedEditRequestAttempts
          .length === 0
      ) {
        this.finishNoOp(intentId, runtime);
        return;
      }
      this.journal.markAuthorityCommitted(intentId);
      this.journal.setReconciliationState(intentId, "pending");
      this.notifyChanged();
      let reconciliation: TReconciliation;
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
        const rebasedPlans = new Map<number, TPlan>();
        const finalizedIntentPreview = this.options.preview.applyAuthoritative({
          intentId,
          reconciliation,
          activePreviews:
            this.historyOperations.getActiveIntentPreviews(intentId),
          rebaseActivePreview: (activeIntentId, precedingPreviews) => {
            const active = this.requireJournalEntry(activeIntentId);
            if (active.kind === "execute") return undefined;
            const executeRecord = [...precedingPreviews]
              .reverse()
              .find((intentPreview) => {
                const prior = this.requireJournalEntry(intentPreview.intentId);
                return (
                  prior.kind !== "undo" &&
                  prior.metadata.historyEntryId ===
                    active.metadata.historyEntryId
                );
              });
            if (executeRecord === undefined) return undefined;
            const prior = this.requireJournalEntry(executeRecord.intentId);
            const descriptor = this.options.planner.planIntent(
              active.metadata.input,
              {
                intentId: activeIntentId,
                kind: active.kind,
                recipe: {
                  plan:
                    rebasedPlans.get(executeRecord.intentId) ??
                    this.requirePreparedPlan(prior),
                  preview: executeRecord.preview,
                  inversePreview: executeRecord.inversePreview,
                },
              },
            );
            rebasedPlans.set(activeIntentId, descriptor.plan);
            return descriptor.preview;
          },
        });
        ++this.authorityGeneration;
        this.journal.refreshIntentPreviews([
          {
            sequence: intentId,
            requestedResult: { value: finalizedIntentPreview.preview },
            inverseDelta: { value: finalizedIntentPreview.inversePreview },
          },
          ...[...rebasedPlans].map(([sequence, plan]) => {
            const active = this.requireJournalEntry(sequence);
            return {
              sequence,
              requestedResult: active.requestedResult,
              inverseDelta: active.inverseDelta,
              metadata: { ...active.metadata, plan },
            };
          }),
        ]);
        this.historyOperations.refreshRecipeFromRedo(
          entry,
          finalizedIntentPreview,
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
        if (this.handleDisposedPlan(intentId, runtime)) return;
      } catch (error) {
        this.blockForReload(intentId, runtime, "committed", error);
        return;
      }
      this.finishCommitted(intentId, runtime);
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

  private resolveDisposalCompletionIfReady() {
    if (this.disposed && this.activePlanCount === 0) {
      this.disposalCompletionResolver.resolve(undefined);
    }
  }

  private createPlanContext(intentId: number) {
    const entry = this.requireJournalEntry(intentId);
    const committedAttempts = entry.committedEditRequestAttempts;
    return Object.freeze({
      intentId,
      kind: entry.kind,
      committedAttempts,
    });
  }

  /**
   * Finishes classification for transport which outlived its queue instance.
   * Source/engine replacement is not allowed to turn an unsafe authoritative
   * result into a silent detached fence.
   */
  private handleDisposedPlan(
    intentId: number,
    runtime: QueueIntentRuntime<TResult>,
    outcome?: SpatialSkeletonEditRequestOutcome<TResult>,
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
      );
      this.journal.requireReloadFor(intentId, "indeterminate");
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

    // Authority is definitively unchanged. Disposal already removed every old
    // preview, and the history store may belong to a replacement source, so
    // settle only the detached canonical records and lease.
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
    runtime: QueueIntentRuntime<TResult>,
    reason: "not-started" | "rejected",
    error: unknown,
  ) {
    if (runtime.outcome.settled) return;
    this.removePendingEdit(intentId);
    this.options.preview.discardPrepared(intentId);
    runtime.previewShown.reject(error);
    this.journal.resolveUnchanged(intentId, reason, error);
    runtime.outcome.resolve(unchangedSpatialSkeletonEditOutcome(reason, error));
    runtime.lock?.release();
  }

  private handleAttemptFailure(
    intentId: number,
    runtime: QueueIntentRuntime<TResult>,
    attemptOutcome: SpatialSkeletonEditRequestAttemptOutcome<TResult>,
  ) {
    const { outcome } = attemptOutcome;
    if (outcome.status === "committed") return;
    if (
      this.requireJournalEntry(intentId).committedEditRequestAttempts.length !==
      0
    ) {
      // A later plan step cannot erase a commit already observed from
      // authority. Keep the lease and require a reload instead of attempting
      // another edit request or background reconciliation.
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
    const suffix = this.journal
      .getEntries({ includeTerminal: false })
      .filter((entry) => entry.sequence >= intentId)
      .sort((a, b) => a.sequence - b.sequence);
    const laterError = new Error(
      "Canceled because an earlier edit was not saved.",
    );
    for (const entry of suffix.slice(1)) {
      const laterRuntime = this.runtimes.get(entry.sequence);
      if (
        laterRuntime?.submission !== undefined &&
        !laterRuntime.submission.cancelBeforeCommit(laterError)
      ) {
        this.blockForReload(
          entry.sequence,
          laterRuntime,
          "indeterminate",
          laterError,
        );
        return;
      }
    }
    const suffixIds = suffix.map(({ sequence }) => sequence);
    const suffixIdSet = new Set(suffixIds);
    try {
      this.options.preview.rollbackAndReplay({
        rollbackIntents: this.historyOperations.getIntentPreviews(
          [...suffixIds].reverse(),
        ),
        replayIntents: this.historyOperations
          .getActiveIntentPreviews()
          .filter(
            ({ intentId: activeIntentId }) => !suffixIdSet.has(activeIntentId),
          ),
      });
    } catch (applyError) {
      // Authority is definitively unchanged, but the layer can no longer
      // prove that its adopted preview matches canonical queue state.
      // Stop this layer, settle the rejected suffix, and require a reload
      // without retaining the datasource-wide lane.
      this.markLocalPreviewResetFailure(intentId, applyError, true);
      this.options.onListenerError?.(applyError);
    }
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
          this.requireJournalEntry(intentId).metadata.historyStep,
        );
      } catch (historyError) {
        this.markLocalPreviewResetFailure(intentId, historyError, true);
        this.options.onListenerError?.(historyError);
      }
    }
    this.historyOperations.syncRetainedHistoryResources();
    for (const suffixIntentId of suffixIds) {
      const suffixRuntime = this.runtimes.get(suffixIntentId);
      if (suffixRuntime === undefined) continue;
      const isRoot = suffixIntentId === intentId;
      const outcomeError = isRoot ? error : laterError;
      suffixRuntime.previewShown.reject(outcomeError);
      suffixRuntime.outcome.resolve(
        unchangedSpatialSkeletonEditOutcome(
          isRoot ? reason : "not-started",
          outcomeError,
        ),
      );
      suffixRuntime.lock?.release();
    }
    this.historyOperations.compactTerminalState();
    this.notifyChanged();
    this.pumpPreparations();
  }

  private markLocalPreviewResetFailure(
    intentId: number,
    error: unknown,
    preserveRejectedSuffix = false,
  ) {
    if (this.getReloadRequired() !== undefined) return false;
    const reloadRequired = freezeSpatialSkeletonReloadRequiredDetails({
      reason: "local-preview-reset-failed",
      authority: "unchanged",
      intentId,
      cause: error,
    });
    const alreadyRequired = this.options.reloadRequired.mark(reloadRequired);
    const effectiveReloadRequired = this.options.reloadRequired.get();
    if (effectiveReloadRequired === undefined) {
      throw new Error(
        "The session-owned Reload-required latch discarded its first value.",
      );
    }
    if (alreadyRequired) {
      this.handledReloadRequired = effectiveReloadRequired;
      this.cancelUnsentForReloadRequired(
        intentId,
        false,
        preserveRejectedSuffix ? intentId : undefined,
      );
    } else {
      this.handleReloadRequired(intentId);
    }
    return alreadyRequired;
  }

  private rollbackUnknown(
    intentId: number,
    runtime: QueueIntentRuntime<TResult>,
    outcome: Exclude<
      SpatialSkeletonEditRequestOutcome<TResult>,
      { status: "committed" }
    >,
  ) {
    this.enterReloadRequired(
      intentId,
      runtime,
      "indeterminate",
      outcome.error,
      true,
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
    this.journal.requireReloadFor(intentId, "indeterminate");
    // Settlement remains intentionally pending until the page is reloaded.
    this.notifyChanged();
  }

  private blockForReload(
    intentId: number,
    runtime: QueueIntentRuntime<TResult>,
    authority: "committed" | "indeterminate",
    error: unknown,
  ) {
    this.enterReloadRequired(intentId, runtime, authority, error);
    const journalRecord = this.journal.get(intentId);
    if (journalRecord !== undefined && !journalRecord.terminal) {
      this.journal.requireReloadFor(intentId, authority);
    }
    this.notifyChanged();
  }

  /**
   * Enters the layer-scoped terminal editing state before retaining authority.
   * This ordering lets cancellation win every waiting-for-lease attempt before
   * the coordinator can hand it the source lease released by an unsafe result.
   */
  private enterReloadRequired(
    faultingIntentId: number,
    faultingRuntime: QueueIntentRuntime<TResult>,
    authority: "committed" | "indeterminate",
    error: unknown,
    rollbackFaultingPreview = false,
  ) {
    const existing = this.getReloadRequired();
    if (existing !== undefined) {
      this.handleReloadRequired(faultingIntentId);
      faultingRuntime.lock?.keepLocked();
      return false;
    }
    const reloadRequired = freezeSpatialSkeletonReloadRequiredDetails({
      reason:
        authority === "indeterminate"
          ? "authority-indeterminate"
          : "committed-preview-apply-failed",
      authority,
      intentId: faultingIntentId,
      cause: error,
    });
    const alreadyRequired = this.options.reloadRequired.mark(reloadRequired);
    const effectiveReloadRequired = this.options.reloadRequired.get();
    if (effectiveReloadRequired === undefined) {
      throw new Error(
        "The session-owned Reload-required latch discarded its first value.",
      );
    }
    if (alreadyRequired) {
      this.handledReloadRequired = effectiveReloadRequired;
      this.cancelUnsentForReloadRequired(
        faultingIntentId,
        rollbackFaultingPreview,
      );
    }
    faultingRuntime.lock?.keepLocked();
    return alreadyRequired;
  }

  private handleReloadRequired(faultingIntentId?: number) {
    if (this.disposed) return;
    const effectiveReloadRequired = this.options.reloadRequired.get();
    if (effectiveReloadRequired === undefined) return;
    if (this.handledReloadRequired === effectiveReloadRequired) return;
    this.handledReloadRequired = effectiveReloadRequired;
    this.cancelUnsentForReloadRequired(faultingIntentId);
    this.notifyChanged();
  }

  private cancelUnsentForReloadRequired(
    faultingIntentId?: number,
    rollbackFaultingPreview = false,
    preserveIntentSequenceAtOrAfter?: number,
  ) {
    const cancellationError = new Error(
      "Canceled because another edit requires a page reload.",
    );
    this.options.history.reset();
    const canceled: Array<readonly [number, QueueIntentRuntime<TResult>]> = [];
    for (const [intentId, runtime] of this.runtimes) {
      const entry = this.journal.get(intentId);
      if (
        intentId === faultingIntentId ||
        (preserveIntentSequenceAtOrAfter !== undefined &&
          intentId >= preserveIntentSequenceAtOrAfter) ||
        entry === undefined ||
        entry.terminal
      ) {
        continue;
      }
      const { submission } = runtime;
      const canceledBeforeCommit =
        submission === undefined ||
        submission.cancelBeforeCommit(cancellationError);
      if (entry.committedEditRequestAttempts.length !== 0) {
        // A prior physical step already committed. Cancel any current step
        // which has not crossed adapter.commit(), but keep the plan and its
        // authority fence unresolved for Reload required.
        runtime.lock?.keepLocked();
        if (canceledBeforeCommit) {
          this.journal.requireReloadFor(intentId, "committed");
        }
        continue;
      }
      if (submission !== undefined && !canceledBeforeCommit) {
        // Transport has started. It must finish classification and is never
        // converted into an artificial cancellation.
        continue;
      }
      canceled.push([intentId, runtime]);
    }
    const canceledIds = new Set(canceled.map(([intentId]) => intentId));
    if (rollbackFaultingPreview && faultingIntentId !== undefined) {
      canceledIds.add(faultingIntentId);
    }
    const rollbackIntents = this.historyOperations.getIntentPreviews(
      [
        ...canceled.map(([intentId]) => intentId),
        ...(rollbackFaultingPreview && faultingIntentId !== undefined
          ? [faultingIntentId]
          : []),
      ]
        .sort((first, second) => first - second)
        .reverse(),
    );
    const replayIntents = this.historyOperations
      .getActiveIntentPreviews()
      .filter(({ intentId }) => !canceledIds.has(intentId));
    if (rollbackIntents.length !== 0) {
      try {
        this.options.preview.rollbackAndReplay({
          rollbackIntents,
          replayIntents,
        });
      } catch (applyError) {
        this.options.onListenerError?.(applyError);
      }
    }

    for (const [intentId, runtime] of canceled) {
      this.removePendingEdit(intentId);
      try {
        this.options.preview.discardPrepared(intentId);
        runtime.previewShown.reject(cancellationError);
        this.journal.resolveUnchanged(
          intentId,
          "not-started",
          cancellationError,
        );
        runtime.outcome.resolve(
          unchangedSpatialSkeletonEditOutcome("not-started", cancellationError),
        );
        runtime.lock?.release();
      } catch (journalError) {
        this.options.onListenerError?.(journalError);
      }
    }
    this.historyOperations.syncRetainedHistoryResources();
  }

  private finishCommitted(
    intentId: number,
    runtime: QueueIntentRuntime<TResult>,
  ) {
    const entry = this.requireJournalEntry(intentId);
    this.options.history.confirm(entry.metadata.historyStep);
    this.journal.resolveCommitted(intentId, "committed");
    this.removePendingEdit(intentId);
    runtime.lock?.release();
    const lastResult = entry.committedEditRequestAttempts.at(-1)?.result;
    runtime.outcome.resolve(committedSpatialSkeletonEditOutcome(lastResult));
    this.historyOperations.compactTerminalState();
  }

  private finishNoOp(intentId: number, runtime: QueueIntentRuntime<TResult>) {
    const entry = this.requireJournalEntry(intentId);
    this.options.history.confirm(entry.metadata.historyStep);
    this.journal.resolveCommitted(intentId, "no-op");
    this.removePendingEdit(intentId);
    runtime.lock?.release();
    runtime.outcome.resolve(unchangedSpatialSkeletonEditOutcome("no-op"));
    this.historyOperations.compactTerminalState();
  }

  private coalesceQueuedOpposite(
    oppositeIntentId: number,
    opposite: QueueIntentRuntime<TResult>,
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
        new Error("The queued opposite is no longer coalescible."),
      );
      return;
    }
    try {
      const rollbackIntents = this.historyOperations.getIntentPreviews([
        targetIntentId,
      ]);
      if (rollbackIntents.length !== 0) {
        this.options.preview.rollbackAndReplay({
          rollbackIntents,
          replayIntents: [],
        });
      }
      // A preparing opposite pair has not published either preview.  It can
      // settle immediately without manufacturing an inverse merely to remove
      // state which was never visible.  The retained forward recipe is enough
      // for a later Redo; that Redo captures its inverse during preparation.
      this.options.preview.discardPrepared(targetIntentId);
      this.options.preview.discardPrepared(oppositeIntentId);
      this.removePendingEdit(targetIntentId);
      this.removePendingEdit(oppositeIntentId);
      this.journal.setPreviewState(oppositeIntentId, "exact");
      this.journal.resolveQueuedCancellationPair(
        targetIntentId,
        oppositeIntentId,
      );
      const oppositeEntry = this.requireJournalEntry(oppositeIntentId);
      this.options.history.confirm(targetEntry.metadata.historyStep);
      this.options.history.confirm(oppositeEntry.metadata.historyStep);
      for (const runtime of [target, opposite]) {
        runtime.previewShown.resolve(true);
        runtime.outcome.resolve(unchangedSpatialSkeletonEditOutcome("no-op"));
      }
      this.historyOperations.compactTerminalState();
      this.notifyChanged();
      this.pumpPreparations();
      this.pump();
    } catch (error) {
      // The target is the root of this net-neutral pair. Rejecting only the
      // later opposite would leave the original queued edit eligible to start.
      this.rejectBeforeAttempt(targetIntentId, error);
    }
  }

  private requirePreparedPlan(entry: {
    readonly metadata: { readonly plan?: TPlan };
  }): TPlan {
    if (entry.metadata.plan === undefined) {
      throw new Error(
        "An unprepared intent cannot start a server edit request.",
      );
    }
    return entry.metadata.plan;
  }

  private removePendingEdit(intentId: number) {
    const runtime = this.runtimes.get(intentId);
    runtime?.inputAbortController?.abort(
      new DOMException("Intent preparation ended.", "AbortError"),
    );
    runtime?.releaseAdmissionInputs?.();
    if (runtime !== undefined) {
      runtime.inputAbortController = undefined;
      runtime.releaseAdmissionInputs = undefined;
    }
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
        // Reporting is best effort after the change is already published.
      }
    }
  }
}
