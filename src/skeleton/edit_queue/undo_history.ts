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
 * @file Keeps the bounded Undo and Redo stacks, both confirmed and previewed,
 * whose staged transitions confirm in the order they were staged.
 */

import type { SpatialSkeletonHistoryPort } from "#src/skeleton/edit_queue/api.js";
import { DEFAULT_SPATIAL_SKELETON_EDIT_QUEUE_CAPACITY } from "#src/skeleton/edit_queue/types.js";
import { WatchableValue } from "#src/trackable_value.js";
import { RefCounted } from "#src/util/disposable.js";

export interface SpatialSkeletonUndoHistoryOptions {
  readonly capacity?: number;
}

export interface SpatialSkeletonUndoHistoryEntry {
  readonly entryId: number;
  readonly label: string;
}

export type SpatialSkeletonUndoHistoryStepKind = "execute" | "undo" | "redo";

/**
 * Stable identity for one previewed LIFO transition.
 *
 * Dependencies never change after staging. Definitive post-admission failure
 * discards the failed transition and its suffix without rewriting tickets.
 */
export interface SpatialSkeletonUndoHistoryStep {
  readonly stepId: number;
  readonly entryId: number;
  readonly label: string;
  readonly kind: SpatialSkeletonUndoHistoryStepKind;
  readonly semanticDependencyStepIds: readonly number[];
}

interface PreviewedEntry {
  readonly entry: SpatialSkeletonUndoHistoryEntry;
  exposedByStepId?: number;
}

interface PreviewedStacks {
  readonly undo: PreviewedEntry[];
  readonly redo: PreviewedEntry[];
}

/**
 * Bounded previewed LIFO history.
 *
 * Authority transitions confirm in intent order. A failure while constructing
 * a not-yet-admitted intent may abandon only the latest staged ticket. Once an
 * intent is admitted, a definitive failure restores the history before it.
 */
export class SpatialSkeletonUndoHistory extends RefCounted {
  readonly canUndo = new WatchableValue(false);
  readonly canRedo = new WatchableValue(false);
  readonly undoLabel = new WatchableValue<string | undefined>(undefined);
  readonly redoLabel = new WatchableValue<string | undefined>(undefined);

  private confirmedUndo: SpatialSkeletonUndoHistoryEntry[] = [];
  private confirmedRedo: SpatialSkeletonUndoHistoryEntry[] = [];
  private previewedUndo: PreviewedEntry[] = [];
  private previewedRedo: PreviewedEntry[] = [];
  private readonly pendingSteps: SpatialSkeletonUndoHistoryStep[] = [];
  private readonly confirmedStepIds = new Set<number>();
  private nextEntryId = 1;
  private nextStepId = 1;
  private source: unknown;
  readonly capacity: number;

  constructor(options: SpatialSkeletonUndoHistoryOptions = {}) {
    super();
    const capacity =
      options.capacity ?? DEFAULT_SPATIAL_SKELETON_EDIT_QUEUE_CAPACITY;
    if (!Number.isSafeInteger(capacity) || capacity <= 0) {
      throw new RangeError(
        "The spatial skeleton command-history capacity must be a positive safe integer.",
      );
    }
    this.capacity = capacity;
  }

  private updateState() {
    const canUndo = this.previewedUndo.length !== 0;
    const canRedo = this.previewedRedo.length !== 0;
    const undoLabel = this.previewedUndo.at(-1)?.entry.label;
    const redoLabel = this.previewedRedo.at(-1)?.entry.label;
    if (this.canUndo.value !== canUndo) this.canUndo.value = canUndo;
    if (this.canRedo.value !== canRedo) this.canRedo.value = canRedo;
    if (this.undoLabel.value !== undoLabel) this.undoLabel.value = undoLabel;
    if (this.redoLabel.value !== redoLabel) this.redoLabel.value = redoLabel;
  }

  private trimPreviewed(stacks: PreviewedStacks) {
    const retained = new Set(
      [...stacks.undo, ...stacks.redo]
        .map(({ entry }) => entry)
        .sort((a, b) => b.entryId - a.entryId)
        .slice(0, this.capacity)
        .map(({ entryId }) => entryId),
    );
    stacks.undo.splice(
      0,
      stacks.undo.length,
      ...stacks.undo.filter(({ entry }) => retained.has(entry.entryId)),
    );
    stacks.redo.splice(
      0,
      stacks.redo.length,
      ...stacks.redo.filter(({ entry }) => retained.has(entry.entryId)),
    );
  }

  private applyStep(
    stacks: PreviewedStacks,
    step: SpatialSkeletonUndoHistoryStep,
  ) {
    if (step.kind === "execute") {
      stacks.redo.length = 0;
      stacks.undo.push({
        entry: { entryId: step.entryId, label: step.label },
        exposedByStepId: step.stepId,
      });
      this.trimPreviewed(stacks);
      return;
    }
    const source = step.kind === "undo" ? stacks.undo : stacks.redo;
    const destination = step.kind === "undo" ? stacks.redo : stacks.undo;
    const top = source.at(-1);
    if (top?.entry.entryId !== step.entryId) {
      throw new Error(
        `Command-history ${step.kind} ${step.stepId} no longer targets the previewed stack top.`,
      );
    }
    source.pop();
    const revealed = source.at(-1);
    if (revealed !== undefined) {
      revealed.exposedByStepId = step.stepId;
    }
    destination.push({
      entry: top.entry,
      exposedByStepId: step.stepId,
    });
    this.trimPreviewed(stacks);
  }

  private rebuildPreview() {
    const stacks: PreviewedStacks = {
      undo: this.confirmedUndo.map((entry) => ({ entry })),
      redo: this.confirmedRedo.map((entry) => ({ entry })),
    };
    for (const step of this.pendingSteps) this.applyStep(stacks, step);
    this.previewedUndo = stacks.undo;
    this.previewedRedo = stacks.redo;
    this.updateState();
  }

  private createStep(
    kind: SpatialSkeletonUndoHistoryStepKind,
    entry: SpatialSkeletonUndoHistoryEntry,
    semanticDependencyStepIds: readonly number[],
  ) {
    const step = Object.freeze({
      stepId: this.nextStepId++,
      entryId: entry.entryId,
      label: entry.label,
      kind,
      semanticDependencyStepIds: Object.freeze([...semanticDependencyStepIds]),
    });
    this.pendingSteps.push(step);
    this.applyStep(
      { undo: this.previewedUndo, redo: this.previewedRedo },
      step,
    );
    this.updateState();
    return step;
  }

  pushExecute(label: string) {
    if (label.length === 0) {
      throw new TypeError("A spatial skeleton history entry requires a label.");
    }
    return this.createStep(
      "execute",
      { entryId: this.nextEntryId++, label },
      [],
    );
  }

  pushUndo() {
    const source = this.previewedUndo.at(-1);
    if (source === undefined) return undefined;
    return this.createStep(
      "undo",
      source.entry,
      source.exposedByStepId === undefined ? [] : [source.exposedByStepId],
    );
  }

  pushRedo() {
    const source = this.previewedRedo.at(-1);
    if (source === undefined) return undefined;
    return this.createStep(
      "redo",
      source.entry,
      source.exposedByStepId === undefined ? [] : [source.exposedByStepId],
    );
  }

  /**
   * Marks a transition confirmed and advances the longest confirmed prefix.
   * This preserves immediate queued-opposite settlement without letting later
   * authority reorder the confirmed LIFO stacks.
   */
  confirm(step: SpatialSkeletonUndoHistoryStep) {
    const index = this.pendingSteps.findIndex(
      ({ stepId: transitionId }) => transitionId === step.stepId,
    );
    if (index === -1) return;
    this.confirmedStepIds.add(step.stepId);
    while (
      this.pendingSteps[0] !== undefined &&
      this.confirmedStepIds.has(this.pendingSteps[0].stepId)
    ) {
      const next = this.pendingSteps.shift()!;
      this.confirmedStepIds.delete(next.stepId);
      const confirmedStacks: PreviewedStacks = {
        undo: this.confirmedUndo.map((entry) => ({ entry })),
        redo: this.confirmedRedo.map((entry) => ({ entry })),
      };
      this.applyStep(confirmedStacks, next);
      this.confirmedUndo = confirmedStacks.undo.map(({ entry }) => entry);
      this.confirmedRedo = confirmedStacks.redo.map(({ entry }) => entry);
    }
    if (this.pendingSteps.length === 0) this.rebuildPreview();
  }

  /** Abandons a synchronous pre-admission transition and restores preview. */
  abandonLatest(step: SpatialSkeletonUndoHistoryStep) {
    const latest = this.pendingSteps.at(-1);
    if (latest === undefined) return;
    if (latest.stepId !== step.stepId) {
      throw new Error(
        `Only the latest staged command-history transition may be abandoned; received ${step.stepId}.`,
      );
    }
    this.rollbackFrom(step);
  }

  /** Restores history before a definitively failed transition, inclusively. */
  rollbackFrom(step: SpatialSkeletonUndoHistoryStep) {
    const index = this.pendingSteps.findIndex(
      ({ stepId: transitionId }) => transitionId === step.stepId,
    );
    if (index === -1) {
      throw new Error(
        `Missing staged command-history rollback boundary ${step.stepId}.`,
      );
    }
    for (const discarded of this.pendingSteps.splice(index)) {
      this.confirmedStepIds.delete(discarded.stepId);
    }
    this.rebuildPreview();
  }

  getPendingSteps(): readonly SpatialSkeletonUndoHistoryStep[] {
    return Object.freeze([...this.pendingSteps]);
  }

  getPreviewedUndoEntry(): SpatialSkeletonUndoHistoryEntry | undefined {
    return this.previewedUndo.at(-1)?.entry;
  }

  getPreviewedRedoEntry(): SpatialSkeletonUndoHistoryEntry | undefined {
    return this.previewedRedo.at(-1)?.entry;
  }

  getRetainedEntryIds(): readonly number[] {
    return Object.freeze([
      ...new Set([
        ...this.confirmedUndo.map(({ entryId }) => entryId),
        ...this.confirmedRedo.map(({ entryId }) => entryId),
        ...this.previewedUndo.map(({ entry }) => entry.entryId),
        ...this.previewedRedo.map(({ entry }) => entry.entryId),
        // An earlier in-flight save can keep a locally confirmed edit/Undo
        // pair staged. Its recipe may return to Redo if a newer edit fails.
        ...this.pendingSteps.map(({ entryId }) => entryId),
      ]),
    ]);
  }

  reset() {
    const changed =
      this.confirmedUndo.length !== 0 ||
      this.confirmedRedo.length !== 0 ||
      this.previewedUndo.length !== 0 ||
      this.previewedRedo.length !== 0 ||
      this.pendingSteps.length !== 0;
    this.confirmedUndo = [];
    this.confirmedRedo = [];
    this.previewedUndo = [];
    this.previewedRedo = [];
    this.pendingSteps.length = 0;
    this.confirmedStepIds.clear();
    this.updateState();
    return changed;
  }

  setSource(source: unknown) {
    if (this.source === source) return false;
    this.source = source;
    this.reset();
    return true;
  }
}

export function createSpatialSkeletonHistoryPort(
  history: SpatialSkeletonUndoHistory,
): SpatialSkeletonHistoryPort<
  { readonly label: string },
  SpatialSkeletonUndoHistoryStep
> {
  return {
    capacity: history.capacity,
    pushExecute: (command) => history.pushExecute(command.label),
    pushUndo: () => history.pushUndo(),
    pushRedo: () => history.pushRedo(),
    getStepId: (step) => step.stepId,
    getEntryId: (step) => step.entryId,
    getSemanticDependencyStepIds: (step) => step.semanticDependencyStepIds,
    confirm: (step) => history.confirm(step),
    abandonLatest: (step) => history.abandonLatest(step),
    rollbackFrom: (step) => history.rollbackFrom(step),
    reset: () => history.reset(),
    canPush: (kind) =>
      kind === "undo" ? history.canUndo.value : history.canRedo.value,
    getPreviewedEntryId: (kind) =>
      (kind === "undo"
        ? history.getPreviewedUndoEntry()
        : history.getPreviewedRedoEntry()
      )?.entryId,
    getRetainedEntryIds: () => history.getRetainedEntryIds(),
  };
}
