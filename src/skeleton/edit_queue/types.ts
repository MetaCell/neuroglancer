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
 * @file Defines the state and outcome of an edit intent, the reload-required
 * state, and the queue and activity rows.
 */

import type { SpatialSkeletonAuthorityLabels } from "#src/skeleton/edit_queue/api.js";

export type SpatialSkeletonIntentKind = "execute" | "undo" | "redo";

export type SpatialSkeletonPreviewState =
  | "reserved"
  | "preparing"
  | "exact"
  | "promoted"
  | "rolled-back";

export type SpatialSkeletonAuthorityState =
  | "queued"
  /** Claimed, but not yet sent to the authority. */
  | "waiting"
  | "running"
  | "committed"
  | "unchanged"
  | "indeterminate";

export type SpatialSkeletonReconciliationState =
  | "waiting"
  | "not-required"
  | "pending"
  | "applying"
  | "complete"
  | "blocked";

export type SpatialSkeletonHistoryState = "pushed" | "advanced" | "rejected";

export type SpatialSkeletonUnchangedReason =
  | "not-started"
  | "rejected"
  | "no-op";

/** The axes change independently: authority may be committed while reconciliation is still applying. */
export interface SpatialSkeletonIntentState {
  readonly preview: SpatialSkeletonPreviewState;
  readonly authority: SpatialSkeletonAuthorityState;
  readonly reconciliation: SpatialSkeletonReconciliationState;
  readonly history: SpatialSkeletonHistoryState;
  readonly unchangedReason?: SpatialSkeletonUnchangedReason;
}

export function createInitialSpatialSkeletonIntentState(): SpatialSkeletonIntentState {
  return {
    preview: "reserved",
    authority: "queued",
    reconciliation: "waiting",
    history: "pushed",
  };
}

export interface SpatialSkeletonCommittedOutcome<TResult> {
  readonly status: "committed";
  readonly result?: TResult;
}

export interface SpatialSkeletonUnchangedOutcome {
  readonly status: "unchanged";
  readonly reason: SpatialSkeletonUnchangedReason;
  readonly error?: unknown;
}

/** The local state may no longer match the authority, so only a reload can recover. */
export interface SpatialSkeletonReloadRequiredOutcome {
  readonly status: "reload-required";
  readonly reloadRequired: SpatialSkeletonReloadRequiredDetails;
}

export type SpatialSkeletonEditOutcome<TResult = unknown> =
  | SpatialSkeletonCommittedOutcome<TResult>
  | SpatialSkeletonUnchangedOutcome
  | SpatialSkeletonReloadRequiredOutcome;

export function committedSpatialSkeletonEditOutcome<TResult = unknown>(
  result?: TResult,
): SpatialSkeletonCommittedOutcome<TResult> {
  return result === undefined
    ? { status: "committed" }
    : { status: "committed", result };
}

export function unchangedSpatialSkeletonEditOutcome(
  reason: SpatialSkeletonUnchangedReason,
  error?: unknown,
): SpatialSkeletonUnchangedOutcome {
  return error === undefined
    ? { status: "unchanged", reason }
    : { status: "unchanged", reason, error };
}

export const SPATIAL_SKELETON_RELOAD_REQUIRED_EDIT_REASON =
  "Reload the page before making more skeleton edits.";

export type SpatialSkeletonReloadRequiredReason =
  | "authority-indeterminate"
  | "committed-preview-apply-failed"
  | "local-preview-reset-failed";

/** Why editing on the layer cannot continue until a reload. */
export interface SpatialSkeletonReloadRequiredDetails {
  readonly reason: SpatialSkeletonReloadRequiredReason;
  readonly intentId?: number;
  readonly cause?: unknown;
}

export function freezeSpatialSkeletonReloadRequiredDetails(
  state: SpatialSkeletonReloadRequiredDetails,
): SpatialSkeletonReloadRequiredDetails {
  return Object.freeze({ ...state });
}

export class SpatialSkeletonReloadRequiredError extends Error {
  constructor(readonly reloadRequired: SpatialSkeletonReloadRequiredDetails) {
    super(SPATIAL_SKELETON_RELOAD_REQUIRED_EDIT_REASON, {
      cause: reloadRequired.cause,
    });
    this.name = "SpatialSkeletonReloadRequiredError";
  }
}

export interface SpatialSkeletonReloadRequiredHook {
  get(): SpatialSkeletonReloadRequiredDetails | undefined;
  mark(state: SpatialSkeletonReloadRequiredDetails): boolean;
}

export interface SpatialSkeletonEditExecution<
  T = boolean,
  TOutcomeResult = unknown,
> extends Promise<T> {
  /** Resolves once the authority outcome is reconciled or requires a reload. */
  readonly outcome: Promise<SpatialSkeletonEditOutcome<TOutcomeResult>>;
}

export interface SpatialSkeletonUndoRedoControls {
  hasUnconfirmedEdits(): boolean;
  canUndoEdit(): boolean;
  undoLatestEdit(): SpatialSkeletonEditExecution;
  canRedoEdit(): boolean;
  redoLatestEdit(): SpatialSkeletonEditExecution;
}

export type SpatialSkeletonEditQueueStatus =
  | "preparing"
  | "queued"
  | "saving"
  | "reconciling"
  | "saved"
  | "not-saved"
  | "reverted"
  | "reload-required";

export interface SpatialSkeletonEditFailure {
  readonly status: "not-saved";
  readonly unchangedReason: Exclude<SpatialSkeletonUnchangedReason, "no-op">;
  readonly reason?: string;
  /** Rejection of the failed root intent. */
  readonly error?: unknown;
  /** Defined on the failed root, including zero. */
  readonly canceledLaterIntentCount?: number;
}

export type SpatialSkeletonEditQueueEntry = {
  /** Distinguishes intent ids reused after the queue is replaced. */
  readonly queueInstanceId?: number;
  readonly intentId?: number;
  readonly kind: SpatialSkeletonIntentKind;
  readonly commandLabel?: string;
  readonly authorityLabels?: SpatialSkeletonAuthorityLabels;
} & (
  | { readonly status: Exclude<SpatialSkeletonEditQueueStatus, "not-saved"> }
  | SpatialSkeletonEditFailure
);

export const DEFAULT_SPATIAL_SKELETON_EDIT_QUEUE_CAPACITY = 64;

/** Above this many nodes in the skeletons kept for Undo, the oldest entries are dropped. */
export const DEFAULT_SPATIAL_SKELETON_HISTORY_NODE_LIMIT = 1_000_000;

export const SPATIAL_SKELETON_EDIT_ACTIVITY_CAPACITY = 64;

export type SpatialSkeletonEditActivityStatus =
  | "saved"
  | "not-saved"
  | "reverted";

/** A finished edit, listed apart from the queue. */
export interface SpatialSkeletonEditActivityEntry {
  readonly intentId?: number;
  readonly status: SpatialSkeletonEditActivityStatus;
  readonly kind: SpatialSkeletonIntentKind;
  readonly commandLabel?: string;
  readonly unchangedReason?: SpatialSkeletonUnchangedReason;
  readonly reason?: string;
  readonly canceledLaterIntentCount?: number;
}
