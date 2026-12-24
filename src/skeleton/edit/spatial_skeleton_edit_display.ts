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
 * @file Holds one layer's queued-edit markers, physical aliases, provisional
 * ids and removed skeletons.
 */

import type { SpatialSkeletonPendingEditDescriptor } from "#src/skeleton/edit_queue/api.js";
import type { SpatialSkeletonDisplayPhysicalAlias } from "#src/skeleton/edit_queue/preview.js";
import type { SpatialSkeletonIntentKind } from "#src/skeleton/edit_queue/types.js";
import { WatchableValue } from "#src/trackable_value.js";
import { Uint64Set } from "#src/uint64_set.js";
import { bigintCompare } from "#src/util/bigint.js";
import { RefCounted } from "#src/util/disposable.js";

/** A queued structural edit whose result is not shown yet. */
export interface SpatialSkeletonPendingEdit {
  readonly intentId: number;
  readonly kind: SpatialSkeletonIntentKind;
  readonly descriptor: SpatialSkeletonPendingEditDescriptor;
}

/** A structural intent appears only in `pendingEdits` until its result is shown. */
export interface SpatialSkeletonDisplaySnapshot {
  readonly generation: number;
  /** Includes pending deletions and retired segment ids. */
  readonly removedSegmentIds: readonly bigint[];
  /** Sorted by segment id. */
  readonly physicalAliases: readonly SpatialSkeletonDisplayPhysicalAlias[];
  /** Node ids that exist only in the preview. */
  readonly provisionalNodeIds: readonly bigint[];
  readonly pendingEdits: readonly SpatialSkeletonPendingEdit[];
}

function physicalAliasesEqual(
  first: readonly SpatialSkeletonDisplayPhysicalAlias[],
  second: readonly SpatialSkeletonDisplayPhysicalAlias[],
) {
  return (
    first.length === second.length &&
    first.every((alias, index) => {
      const other = second[index];
      return (
        alias.segmentId === other.segmentId &&
        alias.segment.logicalId === other.segment.logicalId &&
        alias.authoritative === other.authoritative
      );
    })
  );
}

interface SpatialSkeletonDisplayChangeRequest {
  /** `undefined` marks a skeleton removed. */
  readonly skeletons: ReadonlyMap<bigint, unknown>;
  readonly physicalAliases: readonly SpatialSkeletonDisplayPhysicalAlias[];
  readonly provisionalNodeIds: Iterable<bigint>;
  readonly removedPendingEditIntentId: number | undefined;
  readonly notifyNodeData: boolean;
}

/** The display state that applying a staged preview installs. */
export interface SpatialSkeletonStagedDisplay {
  readonly expectedSnapshot: SpatialSkeletonDisplaySnapshot;
  readonly physicalAliases: readonly SpatialSkeletonDisplayPhysicalAlias[];
  readonly provisionalNodeIds: Set<bigint>;
  readonly removedSegmentIds: Set<bigint>;
  readonly pendingEditsById: Map<number, SpatialSkeletonPendingEdit>;
  readonly notifyNodeData: boolean;
  readonly snapshot?: SpatialSkeletonDisplaySnapshot;
}

export class SpatialSkeletonEditDisplay extends RefCounted {
  readonly provisionalSegmentIds = this.registerDisposer(new Uint64Set());
  /** Never pairs an applied skeleton with an older marker or alias. */
  readonly snapshot = new WatchableValue<SpatialSkeletonDisplaySnapshot>(
    Object.freeze({
      generation: 0,
      removedSegmentIds: Object.freeze([]),
      physicalAliases: Object.freeze([]),
      provisionalNodeIds: Object.freeze([]),
      pendingEdits: Object.freeze([]),
    }),
  );
  private pendingEditsById = new Map<number, SpatialSkeletonPendingEdit>();
  private physicalAliases: readonly SpatialSkeletonDisplayPhysicalAlias[] =
    Object.freeze([]);
  private provisionalNodeIds = new Set<bigint>();
  private removedSegmentIds = new Set<bigint>();
  private transactionDepth = 0;
  private snapshotPending = false;
  private stagedSnapshot: SpatialSkeletonDisplaySnapshot | undefined;
  private nodeDataNotificationPending = false;
  private readonly notificationErrorReporters = new Set<
    (error: unknown) => void
  >();

  constructor(private readonly notifyNodeData: () => void) {
    super();
  }

  /** Shows its changes once, display before node data, when the outermost transaction ends. */
  runTransaction<T>(
    callback: () => T,
    reportNotificationError?: (error: unknown) => void,
  ): T {
    if (reportNotificationError !== undefined) {
      this.notificationErrorReporters.add(reportNotificationError);
    }
    ++this.transactionDepth;
    try {
      return callback();
    } finally {
      if (--this.transactionDepth === 0) {
        try {
          const stagedSnapshot = this.stagedSnapshot;
          this.stagedSnapshot = undefined;
          if (stagedSnapshot !== undefined) {
            this.showSnapshot(stagedSnapshot);
          } else if (this.snapshotPending) {
            this.showCurrentState();
          }
          if (this.nodeDataNotificationPending) {
            this.nodeDataNotificationPending = false;
            this.notifyWithReporters(this.notifyNodeData);
          }
        } finally {
          this.notificationErrorReporters.clear();
        }
      }
    }
  }

  /** Shows again the given skeletons that a preview had removed. */
  markSegmentsShown(segmentIds: Iterable<bigint>) {
    let changed = false;
    for (const segmentId of segmentIds) {
      changed = this.removedSegmentIds.delete(segmentId) || changed;
    }
    if (changed) this.requestSnapshot();
    return changed;
  }

  /** Adds or replaces the marker of a queued intent. */
  setPendingEdit(pendingEdit: SpatialSkeletonPendingEdit) {
    this.pendingEditsById.set(pendingEdit.intentId, pendingEdit);
    this.requestSnapshot();
  }

  removePendingEdit(intentId: number) {
    if (!this.pendingEditsById.delete(intentId)) return false;
    this.requestSnapshot();
    return true;
  }

  /** Forgets every marker, alias and removal. */
  clear() {
    const changed =
      this.pendingEditsById.size !== 0 ||
      this.physicalAliases.length !== 0 ||
      this.provisionalNodeIds.size !== 0 ||
      this.removedSegmentIds.size !== 0;
    if (changed) {
      this.pendingEditsById.clear();
      this.physicalAliases = Object.freeze([]);
      this.provisionalNodeIds.clear();
      this.removedSegmentIds.clear();
      this.requestSnapshot();
    }
    return changed;
  }

  stage(
    request: SpatialSkeletonDisplayChangeRequest,
  ): SpatialSkeletonStagedDisplay {
    const removedSegmentIds = new Set(this.removedSegmentIds);
    for (const [segmentId, skeleton] of request.skeletons) {
      if (skeleton === undefined) removedSegmentIds.add(segmentId);
      else removedSegmentIds.delete(segmentId);
    }
    const removalsChanged =
      removedSegmentIds.size !== this.removedSegmentIds.size ||
      [...removedSegmentIds].some((id) => !this.removedSegmentIds.has(id));
    const provisionalNodeIds = new Set<bigint>();
    for (const nodeId of request.provisionalNodeIds) {
      if (nodeId === 0n) {
        throw new RangeError(
          `Invalid spatial skeleton provisional node id: ${nodeId}`,
        );
      }
      provisionalNodeIds.add(nodeId);
    }
    const identitiesChanged =
      !physicalAliasesEqual(request.physicalAliases, this.physicalAliases) ||
      provisionalNodeIds.size !== this.provisionalNodeIds.size ||
      [...provisionalNodeIds].some(
        (nodeId) => !this.provisionalNodeIds.has(nodeId),
      );
    const pendingEditsById = new Map(this.pendingEditsById);
    const pendingEditsChanged =
      request.removedPendingEditIntentId !== undefined &&
      pendingEditsById.delete(request.removedPendingEditIntentId);
    const staged = {
      expectedSnapshot: this.snapshot.value,
      physicalAliases: request.physicalAliases,
      provisionalNodeIds,
      removedSegmentIds,
      pendingEditsById,
      notifyNodeData: request.notifyNodeData,
    };
    const showSnapshot =
      removalsChanged ||
      identitiesChanged ||
      pendingEditsChanged ||
      request.notifyNodeData;
    return Object.freeze(
      showSnapshot
        ? {
            ...staged,
            snapshot: this.buildSnapshot(
              staged,
              this.snapshot.value.generation + 1,
            ),
          }
        : staged,
    );
  }

  canApply(staged: SpatialSkeletonStagedDisplay) {
    return this.snapshot.value === staged.expectedSnapshot;
  }

  /** Installs a staged display. Call it inside `runTransaction`. */
  apply(staged: SpatialSkeletonStagedDisplay) {
    this.physicalAliases = staged.physicalAliases;
    this.provisionalNodeIds = staged.provisionalNodeIds;
    this.removedSegmentIds = staged.removedSegmentIds;
    this.pendingEditsById = staged.pendingEditsById;
    if (staged.notifyNodeData) this.nodeDataNotificationPending = true;
    if (staged.snapshot !== undefined) {
      this.snapshotPending = false;
      this.stagedSnapshot = staged.snapshot;
    }
  }

  private buildSnapshot(
    state: {
      readonly physicalAliases: readonly SpatialSkeletonDisplayPhysicalAlias[];
      readonly provisionalNodeIds: ReadonlySet<bigint>;
      readonly removedSegmentIds: ReadonlySet<bigint>;
      readonly pendingEditsById: ReadonlyMap<
        number,
        SpatialSkeletonPendingEdit
      >;
    },
    generation: number,
  ): SpatialSkeletonDisplaySnapshot {
    return Object.freeze({
      generation,
      removedSegmentIds: Object.freeze(
        [...state.removedSegmentIds].sort(bigintCompare),
      ),
      physicalAliases: state.physicalAliases,
      provisionalNodeIds: Object.freeze(
        [...state.provisionalNodeIds].sort(bigintCompare),
      ),
      pendingEdits: Object.freeze(
        [...state.pendingEditsById.values()].sort(
          (first, second) => first.intentId - second.intentId,
        ),
      ),
    });
  }

  private reportObserverError(error: unknown) {
    for (const reportError of this.notificationErrorReporters) {
      try {
        reportError(error);
      } catch {
        // Reporting cannot make an already-applied model fail.
      }
    }
  }

  private notifyWithReporters(notify: () => void) {
    if (this.notificationErrorReporters.size === 0) {
      notify();
      return;
    }
    try {
      notify();
    } catch (error) {
      this.reportObserverError(error);
    }
  }

  private updateProvisionalSegmentIds(
    snapshot: SpatialSkeletonDisplaySnapshot,
  ) {
    const nextIds = snapshot.physicalAliases
      .filter(({ authoritative }) => !authoritative)
      .map(({ segmentId }) => segmentId);
    const { provisionalSegmentIds } = this;
    if (
      nextIds.length === provisionalSegmentIds.size &&
      nextIds.every((segmentId) => provisionalSegmentIds.has(segmentId))
    ) {
      return;
    }
    provisionalSegmentIds.clear();
    if (nextIds.length !== 0) provisionalSegmentIds.add(nextIds);
  }

  private showSnapshot(snapshot: SpatialSkeletonDisplaySnapshot) {
    this.updateProvisionalSegmentIds(snapshot);
    this.notifyWithReporters(() => {
      this.snapshot.value = snapshot;
    });
  }

  private showCurrentState() {
    this.snapshotPending = false;
    this.showSnapshot(
      this.buildSnapshot(
        {
          physicalAliases: this.physicalAliases,
          provisionalNodeIds: this.provisionalNodeIds,
          removedSegmentIds: this.removedSegmentIds,
          pendingEditsById: this.pendingEditsById,
        },
        this.snapshot.value.generation + 1,
      ),
    );
  }

  private requestSnapshot() {
    this.stagedSnapshot = undefined;
    if (this.transactionDepth !== 0) {
      this.snapshotPending = true;
      return;
    }
    this.showCurrentState();
  }
}
