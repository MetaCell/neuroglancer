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
 * @file Holds one layer's edit queue, Undo history, Reload-required state and
 * edit display.
 */

import type { SkeletonNode } from "#src/skeleton/api.js";
import { SpatialSkeletonEditToolState } from "#src/skeleton/edit/edit_tool_state.js";
import {
  SpatialSkeletonEditDisplay,
  type SpatialSkeletonStagedDisplay,
} from "#src/skeleton/edit/spatial_skeleton_edit_display.js";
import type {
  EditableSkeletonSource,
  SpatialSkeletonEditPlanner,
  SpatialSkeletonEditPlannerProvider,
  SpatialSkeletonEditPlannerRegistration,
  SpatialSkeletonProvisionalPhysicalIdPolicy,
} from "#src/skeleton/edit_queue/api.js";
import {
  assertSpatialSkeletonEditPlannerRegistration,
  isSpatialSkeletonEditPlannerProvider,
  SpatialSkeletonDatasourceContractError,
} from "#src/skeleton/edit_queue/api.js";
import { createCompleteSkeleton } from "#src/skeleton/edit_queue/complete_skeleton.js";
import type {
  SpatialSkeletonAction,
  SpatialSkeletonEditCommand,
  SpatialSkeletonEditCommandFactory,
} from "#src/skeleton/edit_queue/edit_commands.js";
import { SpatialSkeletonActions } from "#src/skeleton/edit_queue/edit_commands.js";
import {
  createSpatialSkeletonNoOpExecution,
  SpatialSkeletonEditQueue,
} from "#src/skeleton/edit_queue/edit_queue.js";
import type {
  SpatialSkeletonPreviewChangeRequest,
  SpatialSkeletonPreviewTarget,
  SpatialSkeletonStagedPreview,
} from "#src/skeleton/edit_queue/preview.js";
import { SpatialSkeletonEditPreview } from "#src/skeleton/edit_queue/preview.js";
import type { SpatialSkeletonPreviewUiHintHook } from "#src/skeleton/edit_queue/preview_ui_hints.js";
import type {
  SpatialSkeletonQueueInput,
  SpatialSkeletonQueueInputPreparation,
} from "#src/skeleton/edit_queue/queue_input.js";
import { SpatialSkeletonRequestScheduler } from "#src/skeleton/edit_queue/request_scheduler.js";
import type {
  SpatialSkeletonEditActivityEntry,
  SpatialSkeletonEditExecution,
  SpatialSkeletonEditQueueEntry,
  SpatialSkeletonReloadRequiredDetails,
  SpatialSkeletonUndoRedoControls,
} from "#src/skeleton/edit_queue/types.js";
import {
  freezeSpatialSkeletonReloadRequiredDetails,
  SpatialSkeletonReloadRequiredError,
  unchangedSpatialSkeletonEditOutcome,
} from "#src/skeleton/edit_queue/types.js";
import {
  createSpatialSkeletonHistoryHook,
  SpatialSkeletonUndoHistory,
} from "#src/skeleton/edit_queue/undo_history.js";
import type {
  CompleteSkeletonStagedChanges,
  CompleteSkeletonStore,
} from "#src/skeleton/spatial/complete_skeleton_store.js";
import { WatchableValue } from "#src/trackable_value.js";
import { RefCounted } from "#src/util/disposable.js";

export function getSpatialSkeletonEditPlannerProvider(
  source: EditableSkeletonSource,
): SpatialSkeletonEditPlannerProvider | undefined {
  const candidate = source.editPlannerProvider;
  return isSpatialSkeletonEditPlannerProvider(candidate)
    ? candidate
    : undefined;
}

const spatialSkeletonCommandFactoryProperties = {
  [SpatialSkeletonActions.addNodes]: "addNodesCommand",
  [SpatialSkeletonActions.insertNodes]: "insertNodesCommand",
  [SpatialSkeletonActions.moveNodes]: "moveNodesCommand",
  [SpatialSkeletonActions.deleteNodes]: "deleteNodesCommand",
  [SpatialSkeletonActions.rerootSkeletons]: "rerootSkeletonsCommand",
  [SpatialSkeletonActions.editNodeDescription]: "editNodeDescriptionCommand",
  [SpatialSkeletonActions.editNodeTrueEnd]: "editNodeTrueEndCommand",
  [SpatialSkeletonActions.editNodeRadius]: "editNodeRadiusCommand",
  [SpatialSkeletonActions.editNodeConfidence]: "editNodeConfidenceCommand",
  [SpatialSkeletonActions.mergeSkeletons]: "mergeSkeletonsCommand",
  [SpatialSkeletonActions.splitSkeletons]: "splitSkeletonsCommand",
} as const satisfies Record<
  SpatialSkeletonAction,
  keyof EditableSkeletonSource
>;

/** `undefined` if the source does not support `action`. */
export function getSpatialSkeletonEditCommandFactory(
  source: EditableSkeletonSource,
  action: SpatialSkeletonAction,
): SpatialSkeletonEditCommandFactory | undefined {
  return source[spatialSkeletonCommandFactoryProperties[action]];
}

/** The layer that owns a session, and its optional selection and visibility. */
export interface SpatialSkeletonLayerContext {
  readonly spatialSkeletonEditSession: SpatialSkeletonEditSession;
  readonly previewHintTarget?: SpatialSkeletonPreviewUiHintHook;
}

export function ensureSpatialSkeletonEditQueue(
  layer: SpatialSkeletonLayerContext,
  source: EditableSkeletonSource,
) {
  const provider = getSpatialSkeletonEditPlannerProvider(source);
  if (provider === undefined) {
    throw new SpatialSkeletonDatasourceContractError(
      "Writable spatial skeleton datasource is missing editPlannerProvider.createPlanner().",
    );
  }
  return layer.spatialSkeletonEditSession.ensureEditQueue(
    layer,
    source,
    provider,
  );
}

export function createRejectedSpatialSkeletonEditExecution<T>(
  error: unknown,
): SpatialSkeletonEditExecution<T> {
  const execution = Promise.reject<T>(error);
  // A caller may await only `outcome`.
  void execution.catch(() => undefined);
  Object.defineProperty(execution, "outcome", {
    configurable: true,
    value: Promise.resolve(
      unchangedSpatialSkeletonEditOutcome("not-started", error),
    ),
  });
  return execution as SpatialSkeletonEditExecution<T>;
}

class SessionProvisionalPhysicalIdPolicy implements SpatialSkeletonProvisionalPhysicalIdPolicy {
  private policy?: SpatialSkeletonProvisionalPhysicalIdPolicy;

  configure(policy: SpatialSkeletonProvisionalPhysicalIdPolicy | undefined) {
    this.policy = policy;
  }

  allocateNodeId(intentId: number) {
    return this.allocate("node", intentId);
  }

  allocateSegmentId(intentId: number) {
    return this.allocate("segment", intentId);
  }

  private allocate(kind: "node" | "segment", intentId: number) {
    const { policy } = this;
    if (policy === undefined) {
      throw new SpatialSkeletonDatasourceContractError(
        `This spatial skeleton datasource did not register a provisional physical-ID policy for ${kind} creation.`,
      );
    }
    const id =
      kind === "node"
        ? policy.allocateNodeId(intentId)
        : policy.allocateSegmentId(intentId);
    if (id === 0n) {
      throw new SpatialSkeletonDatasourceContractError(
        `The datasource provisional ${kind} ID policy returned invalid ID ${id}.`,
      );
    }
    return id;
  }
}

type SessionEditTypes =
  SpatialSkeletonEditPlannerRegistration["planner"] extends SpatialSkeletonEditPlanner<
    infer T
  >
    ? T
    : never;

type SessionEditQueue = SpatialSkeletonEditQueue<SessionEditTypes>;

interface SessionStagedPreview {
  readonly target: SpatialSkeletonSessionPreviewTarget;
  readonly store: CompleteSkeletonStagedChanges;
  readonly display: SpatialSkeletonStagedDisplay;
}

/** Shows a preview in one session's store and display. */
export class SpatialSkeletonSessionPreviewTarget implements SpatialSkeletonPreviewTarget {
  constructor(
    private readonly store: CompleteSkeletonStore,
    private readonly display: SpatialSkeletonEditDisplay,
  ) {}

  getSnapshot(segmentId: bigint) {
    return this.store.getSnapshot(segmentId);
  }

  getSegmentGeneration(segmentId: bigint) {
    return this.store.getSegmentGeneration(segmentId);
  }

  runDisplayTransaction<T>(
    callback: () => T,
    reportNotificationError?: (error: unknown) => void,
  ): T {
    return this.display.runTransaction(callback, reportNotificationError);
  }

  stage(
    request: SpatialSkeletonPreviewChangeRequest,
  ): SpatialSkeletonStagedPreview | undefined {
    for (const segmentId of request.snapshots.keys()) {
      if (segmentId === 0n) {
        throw new RangeError(
          `Invalid spatial skeleton segment id: ${segmentId}`,
        );
      }
    }
    for (const segmentId of request.retiredSegmentIds) {
      if (
        !request.snapshots.has(segmentId) ||
        request.snapshots.get(segmentId) !== undefined
      ) {
        throw new Error(
          `Retired spatial skeleton segment ${segmentId} must be removed from the complete-snapshot cache.`,
        );
      }
    }
    const store = this.store.stageChanges(
      request.snapshots,
      request.retiredSegmentIds,
      request.expectedGenerations,
    );
    if (store === undefined) return undefined;
    const display = this.display.stage({
      skeletons: request.snapshots,
      physicalAliases: request.physicalAliases,
      provisionalNodeIds: request.provisionalNodeIds,
      removedPendingEditIntentId: request.removedPendingEditIntentId,
      notifyNodeData: store.changedSkeletons.size !== 0,
    });
    const staged: SessionStagedPreview = { target: this, store, display };
    return Object.freeze(staged);
  }

  apply(staged: SpatialSkeletonStagedPreview): boolean {
    const { store, display } = this.requireOwnStagedPreview(staged);
    if (!this.store.canApply(store) || !this.display.canApply(display)) {
      return false;
    }
    this.store.apply(store);
    this.display.apply(display);
    return true;
  }

  /** Aborts the downloads that an applied preview replaced. */
  finishApply(staged: SpatialSkeletonStagedPreview) {
    this.store.finishApply(this.requireOwnStagedPreview(staged).store);
  }

  private requireOwnStagedPreview(staged: SpatialSkeletonStagedPreview) {
    const sessionStaged = staged as SessionStagedPreview;
    if (sessionStaged.target !== this) {
      throw new TypeError(
        "Staged spatial skeleton preview belongs to another edit session.",
      );
    }
    return sessionStaged;
  }
}

export class SpatialSkeletonEditSession
  extends RefCounted
  implements SpatialSkeletonUndoRedoControls
{
  readonly commandHistory: SpatialSkeletonUndoHistory;
  readonly editQueueVersion = new WatchableValue(0);
  readonly display: SpatialSkeletonEditDisplay;
  readonly editTool = new SpatialSkeletonEditToolState();
  private readonly previewTarget: SpatialSkeletonSessionPreviewTarget;
  /** Replacing the queue or the datasource does not clear it. */
  private reloadRequired: SpatialSkeletonReloadRequiredDetails | undefined;
  private editQueue?: SessionEditQueue;
  private editSource?: EditableSkeletonSource;
  private editPreview?: SpatialSkeletonEditPreview<SessionEditTypes>;
  private queueSubscriptionCleanup?: () => void;
  private datasourceCleanup?: () => void;

  constructor(readonly store: CompleteSkeletonStore) {
    super();
    this.commandHistory = this.registerDisposer(
      new SpatialSkeletonUndoHistory(),
    );
    this.display = this.registerDisposer(
      new SpatialSkeletonEditDisplay(() => store.changed.dispatch()),
    );
    this.previewTarget = new SpatialSkeletonSessionPreviewTarget(
      store,
      this.display,
    );
    store.setEditHook({
      showDownload: (segmentId, nodes, expectedGeneration) =>
        this.showDownload(segmentId, nodes, expectedGeneration),
      retainedSegmentIds: () =>
        this.editQueue?.getProtectedPreviewSegmentIds() ?? [],
    });
  }

  /** Builds the layer's one queue for `source`, or returns the current one. */
  ensureEditQueue(
    layer: SpatialSkeletonLayerContext,
    source: EditableSkeletonSource,
    provider: SpatialSkeletonEditPlannerProvider,
  ) {
    if (this.editSource === source && this.editQueue !== undefined) {
      return this.editQueue;
    }

    const preview = new SpatialSkeletonEditPreview<SessionEditTypes>(
      this.previewTarget,
      {
        uiHints: layer.previewHintTarget,
        onAuxiliaryError: (error) => console.error(error),
      },
    );
    const provisionalIds = new SessionProvisionalPhysicalIdPolicy();
    const registration = provider.createPlanner({
      source,
      identities: preview,
      provisionalIds,
    });
    assertSpatialSkeletonEditPlannerRegistration(registration);
    provisionalIds.configure(registration.provisionalPhysicalIdPolicy);
    const queue: SessionEditQueue =
      new SpatialSkeletonEditQueue<SessionEditTypes>({
        planner: registration.planner,
        preview,
        history: createSpatialSkeletonHistoryHook(this.commandHistory),
        attempts: new SpatialSkeletonRequestScheduler({
          adapter: registration.editRequestAdapter,
        }),
        pendingEdit: {
          show: (intentId, kind, descriptor) => {
            this.display.setPendingEdit({ intentId, kind, descriptor });
          },
          remove: (intentId) => {
            this.display.removePendingEdit(intentId);
          },
        },
        reloadRequired: {
          get: () => this.reloadRequired,
          mark: (reloadRequired) =>
            this.markReloadRequired(reloadRequired, { origin: queue }),
        },
        onListenerError: (error) => console.error(error),
      });

    // Keep the old queue usable if building the new one throws.
    this.releaseEditQueue();
    this.commandHistory.setSource(source);
    this.editSource = source;
    this.editPreview = preview;
    this.editQueue = queue;
    this.datasourceCleanup = registration.cleanup;
    this.queueSubscriptionCleanup = queue.subscribe(() =>
      this.notifyEditQueueChanged(),
    );
    if (this.reloadRequired === undefined) {
      this.notifyEditQueueChanged();
    } else {
      queue.stopForReloadRequired();
    }
    return queue;
  }

  private releaseEditQueue() {
    const queue = this.editQueue;
    const datasourceCleanup = this.datasourceCleanup;
    const hadRuntime =
      queue !== undefined ||
      this.editPreview !== undefined ||
      datasourceCleanup !== undefined;
    this.queueSubscriptionCleanup?.();
    this.queueSubscriptionCleanup = undefined;
    // Cleared first so that a synchronous callback cannot run the cleanup twice.
    this.datasourceCleanup = undefined;
    this.editQueue = undefined;
    this.editSource = undefined;
    this.editPreview = undefined;
    const disposal = queue?.dispose();
    if (datasourceCleanup !== undefined) {
      const runDatasourceCleanup = () => {
        try {
          datasourceCleanup();
        } catch (error) {
          console.error(error);
        }
      };
      if (disposal === undefined) {
        runDatasourceCleanup();
      } else {
        // A request already sent is classified by the old queue first.
        void disposal.then(runDatasourceCleanup, runDatasourceCleanup);
      }
    }
    if (hadRuntime) this.notifyEditQueueChanged();
    return hadRuntime;
  }

  executeEdit(
    command: SpatialSkeletonEditCommand,
    queueInput:
      | SpatialSkeletonQueueInput
      | SpatialSkeletonQueueInputPreparation,
  ) {
    if (this.reloadRequired !== undefined) {
      return createRejectedSpatialSkeletonEditExecution<void>(
        new SpatialSkeletonReloadRequiredError(this.reloadRequired),
      );
    }
    const queue = this.editQueue;
    if (queue === undefined) {
      return createRejectedSpatialSkeletonEditExecution<void>(
        new SpatialSkeletonDatasourceContractError(
          "Editable spatial skeleton datasource has no installed queue planner.",
        ),
      );
    }
    const submitted = queue.submitExecute(command, queueInput);
    const execution = submitted.then(() => undefined);
    Object.defineProperty(execution, "outcome", {
      configurable: true,
      value: submitted.outcome,
    });
    return execution as SpatialSkeletonEditExecution<void>;
  }

  /** Resolves logical and physical ids. */
  getEditingIdentityService() {
    const identities = this.editPreview;
    if (identities === undefined) {
      throw new SpatialSkeletonDatasourceContractError(
        "Editable spatial skeleton datasource has no installed queue identity service.",
      );
    }
    return identities;
  }

  private notifyEditQueueChanged() {
    this.editQueueVersion.value = this.editQueueVersion.value + 1;
  }

  getReloadRequired() {
    return this.reloadRequired;
  }

  /** Marks Reload required once. `origin` stops itself. */
  markReloadRequired(
    state: SpatialSkeletonReloadRequiredDetails,
    options: { readonly origin: SessionEditQueue | undefined },
  ): boolean {
    if (this.reloadRequired !== undefined) return false;
    this.reloadRequired = freezeSpatialSkeletonReloadRequiredDetails(state);
    this.editTool.clear();
    const activeQueue = this.editQueue;
    if (activeQueue === undefined) {
      this.notifyEditQueueChanged();
    } else if (activeQueue !== options.origin) {
      activeQueue.stopForReloadRequired();
    }
    return true;
  }

  assertEditingAllowed() {
    const { reloadRequired } = this;
    if (reloadRequired !== undefined) {
      throw new SpatialSkeletonReloadRequiredError(reloadRequired);
    }
  }

  hasUnconfirmedEdits() {
    return (
      this.reloadRequired !== undefined ||
      (this.editQueue?.hasUnconfirmedActions() ?? false)
    );
  }

  getEditQueueRows(): readonly SpatialSkeletonEditQueueEntry[] {
    return this.editQueue?.getSnapshot() ?? [];
  }

  getEditQueueRecentActivity(): readonly SpatialSkeletonEditActivityEntry[] {
    return this.editQueue?.getRecentActivity() ?? [];
  }

  canUndoEdit() {
    return this.editQueue?.canUndo() ?? false;
  }

  undoLatestEdit() {
    if (this.reloadRequired !== undefined) {
      return createRejectedSpatialSkeletonEditExecution<boolean>(
        new SpatialSkeletonReloadRequiredError(this.reloadRequired),
      );
    }
    return this.editQueue?.canUndo()
      ? this.editQueue.submitUndo()
      : createSpatialSkeletonNoOpExecution(false);
  }

  canRedoEdit() {
    return this.editQueue?.canRedo() ?? false;
  }

  redoLatestEdit() {
    if (this.reloadRequired !== undefined) {
      return createRejectedSpatialSkeletonEditExecution<boolean>(
        new SpatialSkeletonReloadRequiredError(this.reloadRequired),
      );
    }
    return this.editQueue?.canRedo()
      ? this.editQueue.submitRedo()
      : createSpatialSkeletonNoOpExecution(false);
  }

  /** Returns whether anything changed. Reload required stays. */
  clearRuntimeState() {
    const sessionChanged = this.display.runTransaction(() => {
      const queueChanged = this.releaseEditQueue();
      const displayChanged = this.display.clear();
      const historyChanged = this.commandHistory.reset();
      this.editTool.clear();
      return queueChanged || displayChanged || historyChanged;
    });
    const storeChanged = this.store.clear();
    return sessionChanged || storeChanged;
  }

  /** A skeleton that a queued edit owns goes through the preview to keep the edit shown. */
  private showDownload(
    segmentId: bigint,
    nodes: readonly SkeletonNode[],
    expectedGeneration: number,
  ) {
    const preview = this.editPreview;
    if (
      preview === undefined ||
      this.editQueue?.ownsAuthoritativeReadSegment(segmentId) !== true
    ) {
      const changed = this.store.replaceSegmentNodes([[segmentId, nodes]], {
        expectedGenerations: new Map([[segmentId, expectedGeneration]]),
      });
      if (changed) this.display.markSegmentsShown([segmentId]);
      return;
    }
    preview.applyAuthoritativeRead(
      [{ segmentId, snapshot: createCompleteSkeleton(nodes) }],
      { expectedGenerations: new Map([[segmentId, expectedGeneration]]) },
    );
  }

  disposed() {
    this.releaseEditQueue();
    this.store.setEditHook(undefined);
    super.disposed();
  }
}
