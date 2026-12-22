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
 * @file Describes the complete skeletons that an execute or redo intent needs
 * before it is planned, with the hook that acquires and pins them.
 */

import type { CompleteSkeleton } from "#src/skeleton/edit_queue/complete_skeleton.js";
import type { SpatialSkeletonIntentKind } from "#src/skeleton/edit_queue/types.js";

/** Physical ids. The complete skeleton must contain `nodeId` when it is given. */
export interface SpatialSkeletonQueueInputRequirement {
  readonly segmentId: bigint;
  readonly nodeId?: bigint;
}

export interface SpatialSkeletonQueueInputRequirements {
  /** Must already be loaded. */
  readonly required: readonly SpatialSkeletonQueueInputRequirement[];
  /** May be fetched while the intent prepares. */
  readonly loadable?: readonly SpatialSkeletonQueueInputRequirement[];
}

/** `generation` is the expected generation of the cached skeleton. */
export interface SpatialSkeletonQueueSegmentInput {
  readonly segmentId: bigint;
  readonly skeleton: CompleteSkeleton;
  readonly generation: number;
}

/** Segments are deduplicated and ordered as the command's requirements. */
export interface SpatialSkeletonQueueInput {
  readonly segments: readonly SpatialSkeletonQueueSegmentInput[];
}

/** Held until the intent preview is staged. */
export interface SpatialSkeletonPreparedQueueInput {
  readonly input: SpatialSkeletonQueueInput;
  assertCurrent(): void;
  release(): void;
}

/** Kept with the original intent so that redo can prepare its inputs again. */
export interface SpatialSkeletonQueueInputPreparation {
  /** Physical ids kept in the cache while the intent is live. */
  getProtectedSegmentIds(): readonly bigint[];

  /** Throws when inspection is required, otherwise holds the inputs until the returned release is called. */
  validate(kind: Exclude<SpatialSkeletonIntentKind, "undo">): () => void;
  acquire(
    signal: AbortSignal,
    kind: Exclude<SpatialSkeletonIntentKind, "undo">,
  ):
    | SpatialSkeletonPreparedQueueInput
    | Promise<SpatialSkeletonPreparedQueueInput>;
}
