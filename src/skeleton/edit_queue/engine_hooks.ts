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

/** @file Defines the preview, history and pending-edit hooks of the edit queue. */

import type {
  SpatialSkeletonEditTypes,
  SpatialSkeletonPendingEditDescriptor,
} from "#src/skeleton/edit_queue/api.js";
import type { SpatialSkeletonIntentKind } from "#src/skeleton/edit_queue/types.js";
import type { SpatialSkeletonUndoHistoryStep } from "#src/skeleton/edit_queue/undo_history.js";

export interface SpatialSkeletonPendingEditHook {
  show(
    intentId: number,
    kind: SpatialSkeletonIntentKind,
    descriptor: SpatialSkeletonPendingEditDescriptor,
  ): void;
  remove(intentId: number): void;
}

export interface SpatialSkeletonIntentPreview<
  T extends SpatialSkeletonEditTypes,
> {
  readonly intentId: number;
  readonly preview: T["preview"];
  readonly inversePreview: T["inversePreview"];
}

/** After a roll back and replay, an intent may keep its forward preview but get a new inverse. */
export type SpatialSkeletonIntentPreviewsListener<
  T extends SpatialSkeletonEditTypes,
> = (intentPreviews: readonly SpatialSkeletonIntentPreview<T>[]) => void;

export interface SpatialSkeletonPreparedPreview<
  T extends SpatialSkeletonEditTypes,
> {
  readonly preview: T["preview"];
  readonly inversePreview: T["inversePreview"];
}

export interface SpatialSkeletonPreviewRollbackReplayRequest<
  T extends SpatialSkeletonEditTypes,
> {
  readonly rollbackIntents: readonly SpatialSkeletonIntentPreview<T>[];
  readonly replayIntents: readonly SpatialSkeletonIntentPreview<T>[];
}

export interface SpatialSkeletonAuthoritativeUpdate<
  T extends SpatialSkeletonEditTypes,
> {
  readonly intentId: number;
  readonly reconciliation: T["reconciliation"];
  readonly activePreviews: readonly SpatialSkeletonIntentPreview<T>[];
  /** Rebuilds an active preview over the replayed earlier previews. It must not change history. */
  readonly rebaseActivePreview?: (
    intentId: number,
    precedingPreviews: readonly SpatialSkeletonIntentPreview<T>[],
  ) => T["preview"] | undefined;
}

/** Each method either completes or leaves the preview unchanged. */
export interface SpatialSkeletonPreviewHook<
  T extends SpatialSkeletonEditTypes,
> {
  /** A listener that throws never undoes the change it was told about. */
  subscribeIntentPreviews(
    listener: SpatialSkeletonIntentPreviewsListener<T>,
  ): () => void;
  /** Computes the inverse against the state before the preview is staged. */
  preparePreview(
    intentId: number,
    preview: T["preview"],
  ):
    | SpatialSkeletonPreparedPreview<T>
    | Promise<SpatialSkeletonPreparedPreview<T>>;
  discardPrepared(intentId: number): void;
  /** Shows the preview from `preparePreview`, synchronously. */
  stagePreview(intentId: number): void;
  /** Replays only the intents listed in `replayIntents`. */
  rollbackAndReplay(
    request: SpatialSkeletonPreviewRollbackReplayRequest<T>,
  ): void;
  /** Applies the authority's result, id bindings and active previews together. */
  applyAuthoritative(
    update: SpatialSkeletonAuthoritativeUpdate<T>,
  ): SpatialSkeletonIntentPreview<T>;
  setRetainedHistoryPreviews(previews: readonly T["preview"][]): void;
  /** Nodes in the skeletons that `previews` and the active intents would keep. */
  countRetainedHistoryNodes(previews: readonly T["preview"][]): number;
  /** True when a read of the segment must be merged with active and history previews. */
  ownsAuthoritativeReadSegment(segmentId: bigint): boolean;
  getProtectedSegmentIds(): readonly bigint[];
}

export interface SpatialSkeletonHistoryHook {
  readonly capacity: number;
  pushExecute(label: string): SpatialSkeletonUndoHistoryStep;
  pushUndo(): SpatialSkeletonUndoHistoryStep | undefined;
  pushRedo(): SpatialSkeletonUndoHistoryStep | undefined;
  /** Does nothing for a discarded step. */
  confirm(step: SpatialSkeletonUndoHistoryStep): void;
  /** Only for the latest step, when admission fails synchronously. */
  abandonLatest(step: SpatialSkeletonUndoHistoryStep): void;
  /** Also discards every later step. */
  rollbackFrom(step: SpatialSkeletonUndoHistoryStep): void;
  reset(): void;
  canPush(kind: Exclude<SpatialSkeletonIntentKind, "execute">): boolean;
  getPreviewedEntryId(
    kind: Exclude<SpatialSkeletonIntentKind, "execute">,
  ): number | undefined;
  /** Ids of confirmed, previewed and staged entries. */
  getRetainedEntryIds(): readonly number[];
  /** Ids that `dropOldestEntries` takes from, in the order it takes them. Never a Redo entry. */
  getDroppableEntryIds(): readonly number[];
  /** Returns how many it dropped. */
  dropOldestEntries(count: number): number;
}
