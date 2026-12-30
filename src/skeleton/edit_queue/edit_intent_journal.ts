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
 * @file Records admitted intents in sequence order, each with its state,
 * the resources it touches and the earlier intents it waits for.
 */

import type {
  SpatialSkeletonAuthorityLabels,
  SpatialSkeletonCommittedEditRequestAttempt,
  SpatialSkeletonEditTypes,
  SpatialSkeletonIntentResource,
} from "#src/skeleton/edit_queue/api.js";
import {
  getSpatialSkeletonLogicalResourceKey,
  spatialSkeletonLogicalNode,
  spatialSkeletonLogicalSegment,
} from "#src/skeleton/edit_queue/logical_id_map.js";
import type { SpatialSkeletonQueueInputPreparation } from "#src/skeleton/edit_queue/queue_input.js";
import type {
  SpatialSkeletonUnchangedReason,
  SpatialSkeletonIntentKind,
  SpatialSkeletonIntentState,
  SpatialSkeletonReconciliationState,
  SpatialSkeletonPreviewState,
} from "#src/skeleton/edit_queue/types.js";
import { createInitialSpatialSkeletonIntentState } from "#src/skeleton/edit_queue/types.js";
import type { SpatialSkeletonUndoHistoryStep } from "#src/skeleton/edit_queue/undo_history.js";

type SpatialSkeletonIntentDependencyKind =
  | "resource"
  | "semantic"
  | "coalescing";

type SpatialSkeletonCommittedAttempt<T extends SpatialSkeletonEditTypes> =
  SpatialSkeletonCommittedEditRequestAttempt<T["editRequest"], T["result"]>;

export interface SpatialSkeletonIntentAdmission<
  T extends SpatialSkeletonEditTypes,
> {
  readonly historyStep: SpatialSkeletonUndoHistoryStep;
  readonly input: T["input"];
  readonly inputPreparation?: SpatialSkeletonQueueInputPreparation;
  readonly operation: string;
  readonly authorityLabels?: SpatialSkeletonAuthorityLabels;
  readonly resources: readonly SpatialSkeletonIntentResource[];
  readonly semanticDependencySequences: readonly number[];
  readonly plan?: T["plan"];
  readonly preview?: T["preview"];
  /** Shares this earlier intent's queue slot. Allowed only when it last wrote the same resources. */
  readonly coalescesSequence?: number;
}

export interface SpatialSkeletonIntentRecord<
  T extends SpatialSkeletonEditTypes,
> {
  readonly sequence: number;
  readonly kind: SpatialSkeletonIntentKind;
  readonly historyStep: SpatialSkeletonUndoHistoryStep;
  readonly input: T["input"];
  readonly inputPreparation?: SpatialSkeletonQueueInputPreparation;
  readonly operation: string;
  readonly commandLabel: string;
  readonly authorityLabels?: SpatialSkeletonAuthorityLabels;
  readonly resources: readonly SpatialSkeletonIntentResource[];
  readonly plan?: T["plan"];
  readonly preview?: T["preview"];
  readonly inversePreview?: T["inversePreview"];
  readonly state: SpatialSkeletonIntentState;
  readonly terminal: boolean;
  /** In commit order. Cleared when the intent finishes. */
  readonly committedEditRequestAttempts: readonly SpatialSkeletonCommittedAttempt<T>[];
  /** Set on a rejected intent, counting the later intents canceled with it. */
  readonly canceledLaterIntentCount?: number;
  readonly rejectionReason: unknown;
}

interface MutableSpatialSkeletonIntentRecord<
  T extends SpatialSkeletonEditTypes,
> extends SpatialSkeletonIntentRecord<T> {
  readonly dependencyKinds: Map<
    number,
    Set<SpatialSkeletonIntentDependencyKind>
  >;
  readonly capacityGroupSequence: number;
  plan: T["plan"] | undefined;
  preview: T["preview"] | undefined;
  inversePreview: T["inversePreview"] | undefined;
  state: SpatialSkeletonIntentState;
  terminal: boolean;
  committedEditRequestAttempts: readonly SpatialSkeletonCommittedAttempt<T>[];
  canceledLaterIntentCount: number | undefined;
  rejectionReason: unknown;
}

interface SpatialSkeletonIntentPreviewRefresh<
  T extends SpatialSkeletonEditTypes,
> {
  readonly intentId: number;
  readonly preview: T["preview"] | undefined;
  readonly inversePreview: T["inversePreview"] | undefined;
  readonly plan?: T["plan"];
}

export interface SpatialSkeletonIntentSequenceReservation {
  readonly sequence: number;
  readonly generation: number;
}

export class SpatialSkeletonIntentInvariantError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SpatialSkeletonIntentInvariantError";
  }
}

const previewSteps: Readonly<
  Record<SpatialSkeletonPreviewState, ReadonlySet<SpatialSkeletonPreviewState>>
> = {
  reserved: new Set(["preparing", "exact", "rolled-back"]),
  preparing: new Set(["exact", "rolled-back"]),
  exact: new Set(["promoted", "rolled-back"]),
  promoted: new Set(),
  "rolled-back": new Set(),
};

function isTerminalState(state: SpatialSkeletonIntentState) {
  return (
    (state.preview === "promoted" || state.preview === "rolled-back") &&
    (state.authority === "committed" || state.authority === "unchanged") &&
    (state.reconciliation === "complete" ||
      state.reconciliation === "not-required") &&
    (state.history === "advanced" || state.history === "rejected")
  );
}

function isRejectedIntent(record: { state: SpatialSkeletonIntentState }) {
  return (
    record.state.authority === "unchanged" &&
    record.state.unchangedReason !== "no-op"
  );
}

function isEffectiveResourceWriter(record: {
  state: SpatialSkeletonIntentState;
}) {
  return record.state.authority !== "unchanged";
}

function setState<T extends SpatialSkeletonEditTypes>(
  record: MutableSpatialSkeletonIntentRecord<T>,
  state: SpatialSkeletonIntentState,
) {
  record.state = state;
  record.terminal = isTerminalState(state);
}

function addDependencyKind(
  dependencyKinds: Map<number, Set<SpatialSkeletonIntentDependencyKind>>,
  dependency: number,
  kind: SpatialSkeletonIntentDependencyKind,
) {
  let kinds = dependencyKinds.get(dependency);
  if (kinds === undefined) {
    kinds = new Set();
    dependencyKinds.set(dependency, kinds);
  }
  kinds.add(kind);
}

function normalizeResources(
  resources: readonly SpatialSkeletonIntentResource[],
) {
  const byKey = new Map<string, SpatialSkeletonIntentResource>();
  for (const resource of resources) {
    const key = getSpatialSkeletonLogicalResourceKey(resource.handle);
    const existing = byKey.get(key);
    if (existing === undefined || resource.access === "write") {
      byKey.set(key, {
        handle:
          resource.handle.kind === "node"
            ? spatialSkeletonLogicalNode(resource.handle.logicalId)
            : spatialSkeletonLogicalSegment(resource.handle.logicalId),
        access: resource.access,
      });
    }
  }
  return [...byKey.values()].sort((a, b) =>
    getSpatialSkeletonLogicalResourceKey(a.handle).localeCompare(
      getSpatialSkeletonLogicalResourceKey(b.handle),
    ),
  );
}

export class SpatialSkeletonIntentJournal<T extends SpatialSkeletonEditTypes> {
  private nextSequence = 1;
  private nextReservationGeneration = 1;
  private sequenceReservation?: SpatialSkeletonIntentSequenceReservation;
  private readonly records = new Map<
    number,
    MutableSpatialSkeletonIntentRecord<T>
  >();
  private readonly historySteps = new Map<number, number>();
  private readonly lastWriterByResource = new Map<string, number>();
  private readonly reverseDependents = new Map<number, Set<number>>();

  constructor(readonly capacity: number) {
    if (!Number.isSafeInteger(capacity) || capacity <= 0) {
      throw new Error(
        "The optimistic intent journal capacity must be positive.",
      );
    }
  }

  get unresolvedWorkCount() {
    const groups = new Set<number>();
    for (const record of this.records.values()) {
      if (!record.terminal) {
        groups.add(record.capacityGroupSequence);
      }
    }
    return groups.size;
  }

  /** Holds the next id while the planner describes the intent, so that a re-entrant admission cannot take it. */
  reserveSequence(): SpatialSkeletonIntentSequenceReservation {
    if (this.sequenceReservation !== undefined) {
      throw new SpatialSkeletonIntentInvariantError(
        `Optimistic intent sequence ${this.sequenceReservation.sequence} is already reserved.`,
      );
    }
    const reservation = Object.freeze({
      sequence: this.nextSequence,
      generation: this.nextReservationGeneration++,
    });
    this.sequenceReservation = reservation;
    return reservation;
  }

  cancelSequenceReservation(
    reservation: SpatialSkeletonIntentSequenceReservation,
  ) {
    if (this.matchesSequenceReservation(reservation)) {
      this.sequenceReservation = undefined;
    }
  }

  canAdmit(coalescesSequence?: number) {
    if (coalescesSequence !== undefined) {
      const target = this.records.get(coalescesSequence);
      return (
        target !== undefined &&
        !target.terminal &&
        target.state.authority === "queued"
      );
    }
    return this.unresolvedWorkCount < this.capacity;
  }

  admit(
    admission: SpatialSkeletonIntentAdmission<T>,
    reservation?: SpatialSkeletonIntentSequenceReservation,
  ): SpatialSkeletonIntentRecord<T> {
    if (this.sequenceReservation !== undefined) {
      if (
        reservation === undefined ||
        !this.matchesSequenceReservation(reservation)
      ) {
        throw new SpatialSkeletonIntentInvariantError(
          `Optimistic intent sequence ${this.sequenceReservation.sequence} is reserved by another admission.`,
        );
      }
    } else if (reservation !== undefined) {
      throw new SpatialSkeletonIntentInvariantError(
        `Optimistic intent sequence reservation ${reservation.sequence} is no longer active.`,
      );
    }
    const { historyStep } = admission;
    if (this.historySteps.has(historyStep.stepId)) {
      throw new SpatialSkeletonIntentInvariantError(
        "A history step may only be admitted once.",
      );
    }

    const sequence = this.nextSequence;
    const resources = normalizeResources(admission.resources);
    const coalescingTarget =
      admission.coalescesSequence === undefined
        ? undefined
        : this.requireRecord(admission.coalescesSequence);
    if (coalescingTarget !== undefined) {
      this.validateCoalescing(resources, coalescingTarget);
    }

    const dependencyKinds = new Map<
      number,
      Set<SpatialSkeletonIntentDependencyKind>
    >();
    for (const resource of resources) {
      const lastWriter = this.lastWriterByResource.get(
        getSpatialSkeletonLogicalResourceKey(resource.handle),
      );
      if (lastWriter !== undefined) {
        addDependencyKind(dependencyKinds, lastWriter, "resource");
      }
    }
    for (const dependency of admission.semanticDependencySequences) {
      this.validateEarlierActiveDependency(sequence, dependency);
      addDependencyKind(dependencyKinds, dependency, "semantic");
    }
    if (coalescingTarget !== undefined) {
      addDependencyKind(
        dependencyKinds,
        coalescingTarget.sequence,
        "coalescing",
      );
    }

    const state = createInitialSpatialSkeletonIntentState();
    const record: MutableSpatialSkeletonIntentRecord<T> = {
      sequence,
      kind: historyStep.kind,
      historyStep,
      input: admission.input,
      inputPreparation: admission.inputPreparation,
      operation: admission.operation,
      commandLabel: admission.input.label,
      authorityLabels: admission.authorityLabels,
      resources,
      dependencyKinds,
      capacityGroupSequence:
        coalescingTarget?.capacityGroupSequence ?? sequence,
      plan: admission.plan,
      preview: admission.preview,
      inversePreview: undefined,
      state,
      terminal: isTerminalState(state),
      committedEditRequestAttempts: [],
      canceledLaterIntentCount: undefined,
      rejectionReason: undefined,
    };

    this.records.set(sequence, record);
    this.historySteps.set(historyStep.stepId, sequence);
    this.sequenceReservation = undefined;
    ++this.nextSequence;
    for (const dependency of dependencyKinds.keys()) {
      let dependents = this.reverseDependents.get(dependency);
      if (dependents === undefined) {
        dependents = new Set();
        this.reverseDependents.set(dependency, dependents);
      }
      dependents.add(sequence);
    }
    for (const resource of resources) {
      if (resource.access === "write") {
        this.lastWriterByResource.set(
          getSpatialSkeletonLogicalResourceKey(resource.handle),
          sequence,
        );
      }
    }
    return record;
  }

  get(sequence: number): SpatialSkeletonIntentRecord<T> | undefined {
    return this.records.get(sequence);
  }

  getByHistoryStep(stepId: number) {
    const sequence = this.historySteps.get(stepId);
    return sequence === undefined ? undefined : this.get(sequence);
  }

  values(): IterableIterator<SpatialSkeletonIntentRecord<T>> {
    return this.records.values();
  }

  getFirstUnresolved(): SpatialSkeletonIntentRecord<T> | undefined {
    for (const record of this.records.values()) {
      if (!record.terminal) return record;
    }
    return undefined;
  }

  getHistoryEntryRecord(
    historyEntryId: number,
    accept: (record: SpatialSkeletonIntentRecord<T>) => boolean = () => true,
  ): SpatialSkeletonIntentRecord<T> | undefined {
    let latest: SpatialSkeletonIntentRecord<T> | undefined;
    for (const record of this.records.values()) {
      if (record.historyStep.entryId !== historyEntryId || !accept(record)) {
        continue;
      }
      if (record.kind === "execute") return record;
      latest = record;
    }
    return latest;
  }

  hasUnresolvedDependency(
    sequence: number,
    accept: (dependency: SpatialSkeletonIntentRecord<T>) => boolean = () =>
      true,
  ) {
    for (const dependencySequence of this.requireRecord(
      sequence,
    ).dependencyKinds.keys()) {
      const dependency = this.requireRecord(dependencySequence);
      if (!dependency.terminal && accept(dependency)) return true;
    }
    return false;
  }

  /** Removes and returns terminal records whose history entries are no longer kept. */
  compactTerminalRecords(
    retainedHistoryEntryIds: ReadonlySet<number>,
  ): readonly SpatialSkeletonIntentRecord<T>[] {
    const removable = new Set<number>();
    for (const record of this.records.values()) {
      if (
        record.terminal &&
        !(
          record.kind === "execute" &&
          retainedHistoryEntryIds.has(record.historyStep.entryId)
        )
      ) {
        removable.add(record.sequence);
      }
    }
    if (removable.size === 0) return [];

    // Keep a capacity group's first record until every coalesced member finishes.
    for (const record of this.records.values()) {
      if (!record.terminal) {
        removable.delete(record.capacityGroupSequence);
      }
    }
    if (removable.size === 0) return [];

    const removed: SpatialSkeletonIntentRecord<T>[] = [];
    for (const sequence of removable) {
      const record = this.records.get(sequence)!;
      removed.push(record);
      this.historySteps.delete(record.historyStep.stepId);
      this.records.delete(sequence);
    }
    for (const record of this.records.values()) {
      for (const sequence of removable) {
        record.dependencyKinds.delete(sequence);
      }
    }
    this.rebuildResourceDependencyIndexes();
    return removed;
  }

  setPreviewState(sequence: number, state: SpatialSkeletonPreviewState) {
    const record = this.requireRecord(sequence);
    const current = record.state.preview;
    if (current === state) return;
    if (!previewSteps[current].has(state)) {
      throw new SpatialSkeletonIntentInvariantError(
        `Invalid preview state change ${current} -> ${state} for intent ${sequence}.`,
      );
    }
    setState(record, { ...record.state, preview: state });
  }

  /** Validates every record before changing any. */
  refreshIntentPreviews(
    intentPreviews: readonly SpatialSkeletonIntentPreviewRefresh<T>[],
  ) {
    const seen = new Set<number>();
    for (const { intentId } of intentPreviews) {
      if (seen.has(intentId)) {
        throw new SpatialSkeletonIntentInvariantError(
          `Intent preview refresh contains duplicate intent ${intentId}.`,
        );
      }
      seen.add(intentId);
      this.requireRefreshable(intentId);
    }
    for (const intentPreview of intentPreviews) {
      const record = this.requireRecord(intentPreview.intentId);
      record.preview = intentPreview.preview;
      record.inversePreview = intentPreview.inversePreview;
      if (intentPreview.plan !== undefined) {
        record.plan = intentPreview.plan;
      }
    }
  }

  resetPreparation(sequence: number) {
    const record = this.requireRefreshable(sequence);
    record.plan = undefined;
    record.preview = undefined;
    record.inversePreview = undefined;
  }

  refreshRetainedRecord(
    sequence: number,
    replacement: {
      readonly preview: T["preview"];
      readonly inversePreview: T["inversePreview"];
      readonly plan: T["plan"] | undefined;
    },
  ) {
    const record = this.requireRecord(sequence);
    if (!record.terminal) {
      throw new SpatialSkeletonIntentInvariantError(
        `Retained intent ${sequence} must be terminal before its recipe is refreshed.`,
      );
    }
    record.preview = replacement.preview;
    record.inversePreview = replacement.inversePreview;
    record.plan = replacement.plan;
  }

  setReconciliationState(
    sequence: number,
    reconciliation: SpatialSkeletonReconciliationState,
  ) {
    const record = this.requireRecord(sequence);
    if (record.state.reconciliation === reconciliation) return;
    setState(record, { ...record.state, reconciliation });
  }

  recordCommittedEditRequestAttempt(
    sequence: number,
    attempt: SpatialSkeletonCommittedAttempt<T>,
  ) {
    const record = this.requireRecord(sequence);
    if (record.state.authority !== "running") {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot record an edit request while authority is ${record.state.authority}.`,
      );
    }
    record.committedEditRequestAttempts = Object.freeze([
      ...record.committedEditRequestAttempts,
      attempt,
    ]);
  }

  markAuthorityCommitted(sequence: number) {
    const record = this.requireRecord(sequence);
    if (
      record.state.authority !== "running" ||
      record.committedEditRequestAttempts.length === 0
    ) {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot commit authority before a running edit request succeeds.`,
      );
    }
    setState(record, {
      ...record.state,
      authority: "committed",
      unchangedReason: undefined,
    });
  }

  /** The intent waits for its lock in authority state `waiting`. */
  claimAuthorityPlan(sequence: number) {
    const record = this.requireRecord(sequence);
    if (record.state.authority !== "queued") return false;
    if (record.state.preview !== "exact") {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot claim authority from preview state ${record.state.preview}.`,
      );
    }
    if (this.hasUnresolvedDependency(sequence)) {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot claim authority while a dependency is unresolved.`,
      );
    }
    setState(record, { ...record.state, authority: "waiting" });
    return true;
  }

  markAuthorityCommitStarted(sequence: number) {
    const record = this.requireRecord(sequence);
    if (record.state.authority === "running") return false;
    if (record.state.authority !== "waiting") {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot start transport while authority is ${record.state.authority}.`,
      );
    }
    setState(record, { ...record.state, authority: "running" });
    return true;
  }

  /** Leaves the history step pushed. */
  requireReloadFor(sequence: number, authority: "committed" | "indeterminate") {
    const record = this.requireRecord(sequence);
    if (record.state.authority === "unchanged") {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot require reload while authority is ${record.state.authority}.`,
      );
    }
    setState(record, {
      ...record.state,
      authority,
      reconciliation: "blocked",
      history: "pushed",
    });
  }

  /** Does not reject later intents. */
  resolveUnchanged(
    sequence: number,
    unchangedReason: Exclude<SpatialSkeletonUnchangedReason, "no-op">,
    error: unknown,
  ) {
    const record = this.requireRecord(sequence);
    if (
      record.state.authority === "committed" ||
      record.state.authority === "indeterminate"
    ) {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot settle unchanged after authority ${record.state.authority}.`,
      );
    }
    setState(record, {
      ...record.state,
      preview: "rolled-back",
      authority: "unchanged",
      unchangedReason,
      reconciliation: "not-required",
      history: "rejected",
    });
    record.rejectionReason = error;
    this.rebuildLastWriterIndex();
  }

  resolveCommitted(sequence: number, outcome: "committed" | "no-op") {
    const record = this.requireRecord(sequence);
    if (this.hasUnresolvedDependency(sequence)) {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot settle while an earlier dependency is unresolved.`,
      );
    }
    if (record.terminal) {
      if (isRejectedIntent(record)) {
        throw new SpatialSkeletonIntentInvariantError(
          `Rejected intent ${sequence} cannot be settled successfully.`,
        );
      }
      return;
    }
    if (outcome === "committed" && record.state.authority !== "committed") {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot confirm while authority is ${record.state.authority}.`,
      );
    }
    if (
      outcome === "no-op" &&
      record.state.authority !== "queued" &&
      record.state.authority !== "waiting"
    ) {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot settle as a no-op while authority is ${record.state.authority}.`,
      );
    }
    if (
      !previewSteps[record.state.preview].has(
        outcome === "no-op" ? "rolled-back" : "promoted",
      )
    ) {
      throw new SpatialSkeletonIntentInvariantError(
        `Invalid successful preview outcome from ${record.state.preview} for ${outcome}.`,
      );
    }
    setState(
      record,
      outcome === "no-op"
        ? {
            ...record.state,
            preview: "rolled-back",
            authority: "unchanged",
            unchangedReason: "no-op",
            reconciliation: "not-required",
            history: "advanced",
          }
        : {
            ...record.state,
            preview: "promoted",
            authority: "committed",
            reconciliation: "complete",
            history: "advanced",
          },
    );
    record.committedEditRequestAttempts = [];
  }

  /** Cancels a queued intent and its coalesced opposite together as a no-op. Rejected once another active intent depends on either. */
  resolveQueuedCancellationPair(
    targetSequence: number,
    oppositeSequence: number,
  ) {
    const target = this.requireRecord(targetSequence);
    const opposite = this.requireRecord(oppositeSequence);
    if (
      target.state.authority !== "queued" ||
      opposite.state.authority !== "queued" ||
      target.terminal ||
      opposite.terminal
    ) {
      throw new SpatialSkeletonIntentInvariantError(
        "Only two unresolved queued intents can be canceled as a no-op pair.",
      );
    }
    if (
      opposite.capacityGroupSequence !== target.capacityGroupSequence ||
      !opposite.dependencyKinds.get(targetSequence)?.has("coalescing")
    ) {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${oppositeSequence} is not the coalesced opposite of intent ${targetSequence}.`,
      );
    }
    if (opposite.state.preview !== "exact") {
      throw new SpatialSkeletonIntentInvariantError(
        `Cancellation intent ${oppositeSequence} must stage its rollback preview before its outcome.`,
      );
    }
    for (const sequence of [targetSequence, oppositeSequence]) {
      for (const dependentSequence of this.reverseDependents.get(sequence) ??
        []) {
        if (
          dependentSequence !== oppositeSequence &&
          !this.requireRecord(dependentSequence).terminal
        ) {
          throw new SpatialSkeletonIntentInvariantError(
            `Intent ${sequence} cannot be canceled after active intent ${dependentSequence} observed it.`,
          );
        }
      }
    }

    for (const record of [target, opposite]) {
      record.dependencyKinds.clear();
      record.rejectionReason = undefined;
    }
    setState(target, {
      preview: "rolled-back",
      authority: "unchanged",
      unchangedReason: "no-op",
      reconciliation: "not-required",
      history: "advanced",
    });
    setState(opposite, {
      preview: "promoted",
      authority: "unchanged",
      unchangedReason: "no-op",
      reconciliation: "not-required",
      history: "advanced",
    });
    this.rebuildResourceDependencyIndexes();
  }

  /** Rejects the intent and every later active intent. History is restored separately. */
  rejectActiveSuffix(
    sequence: number,
    options: {
      readonly rootReason: SpatialSkeletonUnchangedReason;
      readonly rootError: unknown;
      readonly laterError: unknown;
    },
  ) {
    const root = this.requireRecord(sequence);
    if (root.terminal) return;
    const suffix = [...this.records.values()].filter(
      (record) => record.sequence >= sequence && !record.terminal,
    );
    for (const record of suffix) {
      if (
        record.state.authority === "committed" ||
        record.state.authority === "indeterminate" ||
        (record.sequence !== sequence && record.state.authority === "running")
      ) {
        throw new SpatialSkeletonIntentInvariantError(
          `Cannot reset intent suffix ${sequence}: later intent ${record.sequence} has started or committed authority.`,
        );
      }
    }
    for (const record of suffix) {
      const isRoot = record.sequence === sequence;
      setState(record, {
        ...record.state,
        preview: "rolled-back",
        authority: "unchanged",
        unchangedReason: isRoot ? options.rootReason : "not-started",
        reconciliation: "not-required",
        history: "rejected",
      });
      record.rejectionReason = isRoot ? options.rootError : options.laterError;
    }
    root.canceledLaterIntentCount = suffix.length - 1;
    this.rebuildLastWriterIndex();
  }

  private requireRecord(sequence: number) {
    const record = this.records.get(sequence);
    if (record === undefined) {
      throw new SpatialSkeletonIntentInvariantError(
        `Unknown optimistic intent sequence ${sequence}.`,
      );
    }
    return record;
  }

  private requireRefreshable(sequence: number) {
    const record = this.requireRecord(sequence);
    if (
      record.state.preview !== "preparing" &&
      record.state.preview !== "exact"
    ) {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot refresh intent previews from preview state ${record.state.preview}.`,
      );
    }
    if (record.terminal) {
      throw new SpatialSkeletonIntentInvariantError(
        `Terminal intent ${sequence} cannot refresh intent previews.`,
      );
    }
    return record;
  }

  private matchesSequenceReservation(
    reservation: SpatialSkeletonIntentSequenceReservation,
  ) {
    return (
      this.sequenceReservation?.sequence === reservation.sequence &&
      this.sequenceReservation.generation === reservation.generation
    );
  }

  private validateEarlierActiveDependency(
    sequence: number,
    dependencySequence: number,
  ) {
    if (dependencySequence >= sequence) {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} dependency ${dependencySequence} is not earlier.`,
      );
    }
    const dependency = this.requireRecord(dependencySequence);
    if (isRejectedIntent(dependency)) {
      throw new SpatialSkeletonIntentInvariantError(
        `Intent ${sequence} cannot depend on rejected intent ${dependencySequence}.`,
      );
    }
  }

  private validateCoalescing(
    resources: readonly SpatialSkeletonIntentResource[],
    target: MutableSpatialSkeletonIntentRecord<T>,
  ) {
    if (target.terminal) {
      throw new SpatialSkeletonIntentInvariantError(
        `Cannot coalesce into terminal intent ${target.sequence}.`,
      );
    }
    if (target.state.authority !== "queued") {
      throw new SpatialSkeletonIntentInvariantError(
        `Cannot coalesce into intent ${target.sequence} after its plan was claimed.`,
      );
    }
    for (const dependentSequence of this.reverseDependents.get(
      target.sequence,
    ) ?? []) {
      if (!this.requireRecord(dependentSequence).terminal) {
        throw new SpatialSkeletonIntentInvariantError(
          `Cannot coalesce intent ${target.sequence} after active intent ${dependentSequence} observed it.`,
        );
      }
    }
    const writeKeys = resources
      .filter((resource) => resource.access === "write")
      .map((resource) => getSpatialSkeletonLogicalResourceKey(resource.handle));
    const targetWriteKeys = target.resources
      .filter((resource) => resource.access === "write")
      .map((resource) => getSpatialSkeletonLogicalResourceKey(resource.handle));
    if (
      writeKeys.length === 0 ||
      writeKeys.length !== targetWriteKeys.length ||
      writeKeys.some((key, index) => key !== targetWriteKeys[index]) ||
      writeKeys.some(
        (key) => this.lastWriterByResource.get(key) !== target.sequence,
      )
    ) {
      throw new SpatialSkeletonIntentInvariantError(
        "A net-neutral coalescing intent must target the latest writer of exactly the same non-empty write set.",
      );
    }
  }

  private rebuildLastWriterIndex() {
    this.lastWriterByResource.clear();
    for (const record of this.records.values()) {
      if (!isEffectiveResourceWriter(record)) continue;
      for (const resource of record.resources) {
        if (resource.access === "write") {
          this.lastWriterByResource.set(
            getSpatialSkeletonLogicalResourceKey(resource.handle),
            record.sequence,
          );
        }
      }
    }
  }

  private rebuildResourceDependencyIndexes() {
    for (const record of this.records.values()) {
      for (const [dependency, kinds] of record.dependencyKinds) {
        kinds.delete("resource");
        if (kinds.size === 0) record.dependencyKinds.delete(dependency);
      }
    }
    this.lastWriterByResource.clear();
    for (const record of this.records.values()) {
      if (!isEffectiveResourceWriter(record)) continue;
      for (const resource of record.resources) {
        const resourceKey = getSpatialSkeletonLogicalResourceKey(
          resource.handle,
        );
        const dependency = this.lastWriterByResource.get(resourceKey);
        if (dependency !== undefined) {
          addDependencyKind(record.dependencyKinds, dependency, "resource");
        }
        if (resource.access === "write") {
          this.lastWriterByResource.set(resourceKey, record.sequence);
        }
      }
    }
    this.rebuildReverseDependentIndex();
  }

  private rebuildReverseDependentIndex() {
    this.reverseDependents.clear();
    for (const record of this.records.values()) {
      for (const dependency of record.dependencyKinds.keys()) {
        let dependents = this.reverseDependents.get(dependency);
        if (dependents === undefined) {
          dependents = new Set();
          this.reverseDependents.set(dependency, dependents);
        }
        dependents.add(record.sequence);
      }
    }
  }
}
