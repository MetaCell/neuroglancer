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
 * @file Defines the edit errors for a conflict, a required inspection, a full
 * queue and a preview that cannot be shown. It also runs on the chunk worker,
 * so imports no main-thread code.
 */

import type { SpatialSkeletonQueueInputRequirement } from "#src/skeleton/edit_queue/queue_input.js";

type SpatialSkeletonInspectionRequiredReason =
  | "skeleton-not-loaded"
  | "node-not-found"
  | "skeleton-changed"
  | "requirements-changed";

/** The edit needs a node or skeleton that is not in a current, complete snapshot. */
export class SpatialSkeletonInspectionRequiredError extends Error {
  readonly requirement: SpatialSkeletonQueueInputRequirement;
  readonly segmentId: bigint;
  readonly nodeId: bigint | undefined;

  constructor(
    requirement: SpatialSkeletonQueueInputRequirement,
    readonly reason: SpatialSkeletonInspectionRequiredReason = "skeleton-not-loaded",
    actionDescription = "editing it",
  ) {
    let detail: string;
    if (reason === "node-not-found" && requirement.nodeId !== undefined) {
      detail = `Node ${requirement.nodeId} is not present in inspected skeleton ${requirement.segmentId}. Re-inspect skeleton ${requirement.segmentId} before ${actionDescription}.`;
    } else if (reason === "skeleton-changed") {
      detail = `Inspected skeleton ${requirement.segmentId} changed before ${actionDescription}. Re-inspect it and try again.`;
    } else if (reason === "requirements-changed") {
      detail = `The skeleton edit endpoints changed before ${actionDescription}. Re-inspect the affected skeletons and try again.`;
    } else {
      detail = `Inspect skeleton ${requirement.segmentId} before ${actionDescription}.`;
    }
    super(detail);
    this.name = "SpatialSkeletonInspectionRequiredError";
    this.requirement = Object.freeze({ ...requirement });
    this.segmentId = requirement.segmentId;
    this.nodeId = requirement.nodeId;
  }
}

export class SpatialSkeletonEditConflictError extends Error {
  constructor(detail?: string) {
    super(
      detail ??
        "The skeleton edit could not be applied because the source state is out of date.",
    );
    this.name = "SpatialSkeletonEditConflictError";
  }
}

export class SpatialSkeletonEditQueueCapacityError extends Error {
  constructor(limit: number) {
    super(
      `Optimistic edit queue has reached its ${limit}-edit safety limit. Wait for the skeleton source to confirm some edits.`,
    );
    this.name = "SpatialSkeletonEditQueueCapacityError";
  }
}

export class SpatialSkeletonEditPreviewError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SpatialSkeletonEditPreviewError";
  }
}
