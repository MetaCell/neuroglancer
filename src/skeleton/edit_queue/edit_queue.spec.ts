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

import { describe, expect, it, vi } from "vitest";
import type {
  SpatialSkeletonEditPlanner,
  SpatialSkeletonEditRequestContext,
  SpatialSkeletonEditRequestFailureDisposition,
  SpatialSkeletonEditRequestAdapter,
} from "#src/skeleton/edit_queue/api.js";
import type { SpatialSkeletonAction } from "#src/skeleton/edit_queue/edit_commands.js";
import { SpatialSkeletonInspectionRequiredError } from "#src/skeleton/edit_queue/edit_errors.js";
import { SpatialSkeletonEditQueue } from "#src/skeleton/edit_queue/edit_queue.js";
import type {
  SpatialSkeletonPreviewHook,
  SpatialSkeletonIntentPreviewsListener,
  SpatialSkeletonIntentPreview,
} from "#src/skeleton/edit_queue/engine_hooks.js";
import { spatialSkeletonLogicalSegment } from "#src/skeleton/edit_queue/logical_id_map.js";
import type {
  SpatialSkeletonQueueInput,
  SpatialSkeletonQueueInputPreparation,
} from "#src/skeleton/edit_queue/queue_input.js";
import {
  SpatialSkeletonRequestScheduler,
  SpatialSkeletonEditRequestLockTable,
} from "#src/skeleton/edit_queue/request_scheduler.js";
import type {
  SpatialSkeletonReloadRequiredDetails,
  SpatialSkeletonReloadRequiredHook,
} from "#src/skeleton/edit_queue/types.js";
import {
  SpatialSkeletonUndoHistory,
  createSpatialSkeletonHistoryHook,
} from "#src/skeleton/edit_queue/undo_history.js";
import { HttpError } from "#src/util/http_request.js";

interface Input {
  readonly action: SpatialSkeletonAction;
  readonly label: string;
  readonly segment: number;
  readonly steps?: number;
  readonly prepare?: Promise<void>;
}

interface Plan {
  readonly input: Input;
}

interface EditRequest {
  readonly name: string;
}

interface Result {
  readonly value: string;
}

interface EditTypes {
  readonly input: Input;
  readonly plan: Plan;
  readonly preview: string;
  readonly inversePreview: string;
  readonly editRequest: EditRequest;
  readonly result: Result;
  readonly reconciliation: string;
}

interface Commit {
  readonly editRequest: EditRequest;
  readonly context: SpatialSkeletonEditRequestContext;
  resolve(value: Result): void;
  reject(error: unknown): void;
}

const queueInput: SpatialSkeletonQueueInput = Object.freeze({
  segments: Object.freeze([]),
});

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function flush() {
  return new Promise<void>((resolve) => setTimeout(resolve, 0));
}

function makeHarness(
  options: {
    failAuthoritativeApply?: boolean;
    failRollback?: boolean;
    failPreparationFor?: string;
    delayPreparationFor?: string;
    capacity?: number;
    previewPreparation?: Promise<void>;
    coordinator?: SpatialSkeletonEditRequestLockTable;
    editRequestScope?: object;
    onListenerError?: (error: unknown) => void;
    reloadRequired?: SpatialSkeletonReloadRequiredHook;
    historyNodeLimit?: number;
    countRetainedHistoryNodes?: (previews: readonly string[]) => number;
  } = {},
) {
  const events: string[] = [];
  const commits: Commit[] = [];
  let failAuthoritativeApply = options.failAuthoritativeApply ?? false;
  let failRollback = options.failRollback ?? false;
  let reloadRequired: SpatialSkeletonReloadRequiredDetails | undefined;
  const commandHistory = new SpatialSkeletonUndoHistory({
    capacity: options.capacity,
  });

  const adapter: SpatialSkeletonEditRequestAdapter<EditRequest, Result> = {
    editRequestScope: options.editRequestScope ?? {},
    commit: (editRequest, context) => {
      const pending = deferred<Result>();
      commits.push({ editRequest, context, ...pending });
      events.push(`commit:${editRequest.name}`);
      return pending.promise;
    },
    classifyFailure: (error) =>
      (error as { disposition?: SpatialSkeletonEditRequestFailureDisposition })
        .disposition ?? "indeterminate",
  };

  const active = new Map<number, SpatialSkeletonIntentPreview<EditTypes>>();
  const prepared = new Map<number, string>();
  const listeners = new Set<SpatialSkeletonIntentPreviewsListener<EditTypes>>();
  const emit = () => {
    const intentPreviews = [...active.values()];
    for (const listener of listeners) listener(intentPreviews);
  };
  const preview: SpatialSkeletonPreviewHook<EditTypes> = {
    subscribeIntentPreviews: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    preparePreview: async (intentId, value) => {
      if (
        value === `preview:${options.failPreparationFor}` ||
        value === `preview:${options.delayPreparationFor}`
      ) {
        await options.previewPreparation;
      }
      if (value === `preview:${options.failPreparationFor}`) {
        throw new Error("preview preparation failed");
      }
      events.push(`prepare:${intentId}`);
      prepared.set(intentId, value);
      return { preview: value, inversePreview: `inverse:${value}` };
    },
    discardPrepared: (intentId) => events.push(`discard:${intentId}`),
    stagePreview: (intentId) => {
      const value = prepared.get(intentId)!;
      active.set(intentId, {
        intentId,
        preview: value,
        inversePreview: `inverse:${value}`,
      });
      events.push(`preview:${intentId}`);
      emit();
    },
    rollbackAndReplay: ({ rollbackIntents, replayIntents }) => {
      if (failRollback) {
        failRollback = false;
        throw new Error("rollback failed");
      }
      events.push(
        `rollback:${rollbackIntents.map(({ intentId }) => intentId).join(",")}`,
      );
      for (const { intentId } of rollbackIntents) active.delete(intentId);
      for (const intentPreview of replayIntents)
        active.set(intentPreview.intentId, intentPreview);
      emit();
    },
    applyAuthoritative: ({ intentId, reconciliation }) => {
      if (failAuthoritativeApply) {
        failAuthoritativeApply = false;
        throw new Error("authoritative apply failed");
      }
      const intentPreview = active.get(intentId)!;
      active.delete(intentId);
      events.push(`authority:${intentId}:${reconciliation}`);
      emit();
      return intentPreview;
    },
    setRetainedHistoryPreviews: () => undefined,
    countRetainedHistoryNodes: options.countRetainedHistoryNodes ?? (() => 0),
    ownsAuthoritativeReadSegment: () => false,
    getProtectedSegmentIds: () => [],
  };

  const planner: SpatialSkeletonEditPlanner<EditTypes> = {
    describeIntent: () => ({}),
    planIntent: (input, context) => ({
      logicalResources: [
        {
          handle: spatialSkeletonLogicalSegment(input.segment),
          access: "write",
        },
      ],
      preview:
        context.kind === "undo"
          ? context.recipe.inversePreview!
          : context.kind === "redo"
            ? context.recipe.preview
            : `preview:${input.label}`,
      plan: { input },
    }),
    nextAttempt: async (plan, context) => {
      await plan.input.prepare;
      const cursor = context.committedAttempts.length;
      if (cursor >= (plan.input.steps ?? 1)) return undefined;
      return {
        materializeEditRequest: () => ({
          name: `${plan.input.label}:${cursor}`,
        }),
      };
    },
    createReconciliation: (plan) => `saved:${plan.input.label}`,
  };

  const engine = new SpatialSkeletonEditQueue({
    planner,
    preview,
    history: createSpatialSkeletonHistoryHook(commandHistory),
    onListenerError: options.onListenerError,
    historyNodeLimit: options.historyNodeLimit,
    attempts: new SpatialSkeletonRequestScheduler({
      adapter,
      coordinator:
        options.coordinator ?? new SpatialSkeletonEditRequestLockTable(),
    }),
    reloadRequired: options.reloadRequired ?? {
      get: () => reloadRequired,
      mark: (candidate) => {
        if (reloadRequired !== undefined) return false;
        reloadRequired = candidate;
        return true;
      },
    },
  });

  return {
    engine,
    preview,
    commits,
    events,
    commandHistory,
    getReloadRequired: () => reloadRequired,
  };
}

function makeInputPreparation(
  options: {
    protectedSegmentIds?: readonly bigint[];
    assertCurrent?: () => void;
  } = {},
) {
  const read = deferred<void>();
  const released = vi.fn();
  const signals: AbortSignal[] = [];
  const preparation: SpatialSkeletonQueueInputPreparation = {
    getProtectedSegmentIds: () => options.protectedSegmentIds ?? [],
    validate: vi.fn(() => released),
    acquire: vi.fn(async (signal) => {
      signals.push(signal);
      await read.promise;
      return {
        input: queueInput,
        assertCurrent: options.assertCurrent ?? (() => signal.throwIfAborted()),
        release: vi.fn(),
      };
    }),
  };
  return { read, preparation, signals, released };
}

function makeRejection(error: Error = new Error("rejected")) {
  return Object.assign(error, { disposition: "rejected" as const });
}

function makeHttpRejection(explanation: string) {
  const error = new HttpError(
    "https://catmaid.example.test/1/treenode/delete?private=secret",
    409,
    "Conflict",
  );
  error.message += ` ${explanation}`;
  return makeRejection(error);
}

async function saveEdit(
  harness: ReturnType<typeof makeHarness>,
  label: string,
) {
  const execution = harness.engine.submitExecute(
    { action: "moveNodes", label, segment: 1 },
    queueInput,
  );
  await execution;
  await flush();
  harness.commits.at(-1)!.resolve({ value: `${label} saved` });
  await execution.outcome;
}

async function saveUndo(harness: ReturnType<typeof makeHarness>) {
  const undo = harness.engine.submitUndo();
  await undo;
  await flush();
  harness.commits.at(-1)!.resolve({ value: "undone" });
  await undo.outcome;
  await flush();
}

describe("SpatialSkeletonEditQueue", () => {
  it("Undo restores the value the server saved, even if it arrives while Undo is being built", async () => {
    const { engine, preview, commits, events, getReloadRequired } =
      makeHarness();
    const execute = engine.submitExecute(
      { action: "moveNodes", label: "merge", segment: 1 },
      queueInput,
    );
    await execute;
    await flush();
    const gate = deferred<void>();
    const prepare = preview.preparePreview.bind(preview);
    const prepareSpy = vi.spyOn(preview, "preparePreview");
    prepareSpy.mockImplementationOnce(async (...args) => {
      const result = await prepare(...args);
      await gate.promise;
      return result;
    });
    const applyAuthoritative = preview.applyAuthoritative.bind(preview);
    vi.spyOn(preview, "applyAuthoritative").mockImplementationOnce(
      (reconciliation) => ({
        ...applyAuthoritative(reconciliation),
        inversePreview: "corrected inverse",
      }),
    );
    const stagePreview = vi.spyOn(preview, "stagePreview");
    const undo = engine.submitUndo();
    await flush();
    commits[0].resolve({ value: "merged" });
    await execute.outcome;
    expect(stagePreview).not.toHaveBeenCalled();
    gate.resolve();
    await undo;
    await flush();
    expect(events).toContain("discard:2");
    expect(prepareSpy).toHaveBeenLastCalledWith(2, "corrected inverse");
    expect(stagePreview).toHaveBeenCalledExactlyOnceWith(2);
    commits[1].resolve({ value: "undone" });
    await undo.outcome;
    expect(getReloadRequired()).toBeUndefined();
  });

  it.each([false, true])(
    "keeps saving and reports the error when a queue observer throws (reporter throws: %s)",
    async (reporterThrows) => {
      const observerError = new Error("observer failed");
      const onListenerError = vi.fn(() => {
        if (reporterThrows) throw new Error("error reporter failed");
      });
      const harness = makeHarness({ onListenerError });
      const { engine, commandHistory } = harness;
      engine.subscribe(() => {
        throw observerError;
      });

      await saveEdit(harness, "first");
      expect(onListenerError).toHaveBeenCalledWith(observerError);
      expect(commandHistory.undoLabel.value).toBe("first");

      await saveEdit(harness, "second");
      expect(commandHistory.undoLabel.value).toBe("second");
      await engine.dispose();
    },
  );

  it("reports unconfirmed edits from submission until the save finishes", async () => {
    const { engine, commits } = makeHarness();
    const execution = engine.submitExecute(
      { action: "moveNodes", label: "move", segment: 1 },
      queueInput,
    );
    expect(engine.hasUnconfirmedActions()).toBe(true);
    await execution;
    await flush();
    expect(engine.hasUnconfirmedActions()).toBe(true);
    commits[0]!.resolve({ value: "saved" });
    await execution.outcome;
    expect(engine.hasUnconfirmedActions()).toBe(false);
  });

  it("protects the skeleton of a pending edit from eviction until the edit is saved", async () => {
    const { engine, commits } = makeHarness();
    const inputs = makeInputPreparation({ protectedSegmentIds: [7n] });
    const execution = engine.submitExecute(
      { action: "moveNodes", label: "move", segment: 1 },
      inputs.preparation,
    );
    expect(engine.getProtectedPreviewSegmentIds()).toEqual([7n]);
    inputs.read.resolve();
    await execution;
    await flush();
    expect(engine.getProtectedPreviewSegmentIds()).toEqual([7n]);
    commits[0]!.resolve({ value: "saved" });
    await execution.outcome;
    expect(engine.getProtectedPreviewSegmentIds()).toEqual([]);
  });

  it("Redo comes back and saves after a new edit is rejected", async () => {
    const harness = makeHarness();
    const { engine, commits, commandHistory } = harness;
    await saveEdit(harness, "original");
    const undo = engine.submitUndo();
    await undo;
    await flush();
    commits.at(-1)!.resolve({ value: "undone" });
    await undo.outcome;

    const failed = engine.submitExecute(
      { action: "moveNodes", label: "failed", segment: 1 },
      queueInput,
    );
    const later = engine.submitExecute(
      { action: "moveNodes", label: "later", segment: 2 },
      queueInput,
    );
    await Promise.all([failed, later]);
    await flush();
    commits.at(-1)!.reject(makeRejection());
    await Promise.all([failed.outcome, later.outcome]);
    expect(commandHistory.undoLabel.value).toBeUndefined();
    expect(commandHistory.redoLabel.value).toBe("original");
    const redo = engine.submitRedo();
    await redo;
    await flush();
    expect(commits.at(-1)!.editRequest.name).toBe("original:0");
    commits.at(-1)!.resolve({ value: "redone" });
    await redo.outcome;
    expect(commandHistory.undoLabel.value).toBe("original");
    expect(commandHistory.canRedo.value).toBe(false);
  });

  it.each(["undo", "redo"] as const)(
    "can explicitly retry a definitively rejected %s",
    async (kind) => {
      const harness = makeHarness();
      const { engine, commits, commandHistory } = harness;
      await saveEdit(harness, "original");
      if (kind === "redo") {
        const undo = engine.submitUndo();
        await undo;
        await flush();
        commits.at(-1)!.resolve({ value: "undone" });
        await undo.outcome;
      }
      const failed =
        kind === "undo" ? engine.submitUndo() : engine.submitRedo();
      await failed;
      await flush();
      commits.at(-1)!.reject(makeRejection());
      await failed.outcome;
      expect(commandHistory.canUndo.value).toBe(kind === "undo");
      expect(commandHistory.canRedo.value).toBe(kind === "redo");
      const retry = kind === "undo" ? engine.submitUndo() : engine.submitRedo();
      await retry;
      await flush();
      expect(commits.at(-1)!.editRequest.name).toBe("original:0");
      commits.at(-1)!.resolve({ value: "retry saved" });
      await retry.outcome;
      expect(commandHistory.canUndo.value).toBe(kind === "redo");
      expect(commandHistory.canRedo.value).toBe(kind === "undo");
    },
  );

  it.each(["committed", "rejected"] as const)(
    "an edit still saving is kept when a later edit fails to start, until it is %s",
    async (outcome) => {
      const harness = makeHarness({ failPreparationFor: "bad preview" });
      const { engine, commits, commandHistory } = harness;
      await saveEdit(harness, "saved before both");
      const earlier = engine.submitExecute(
        { action: "moveNodes", label: "earlier", segment: 1 },
        queueInput,
      );
      await earlier;
      await flush();
      const failed = engine.submitExecute(
        { action: "moveNodes", label: "bad preview", segment: 2 },
        queueInput,
      );
      await expect(failed).rejects.toThrow("preview preparation failed");
      await failed.outcome;
      expect(commandHistory.undoLabel.value).toBe("earlier");
      if (outcome === "committed")
        commits.at(-1)!.resolve({ value: "saved earlier" });
      else commits.at(-1)!.reject(makeRejection());
      await earlier.outcome;
      expect(commandHistory.getPendingSteps()).toEqual([]);
      expect(commandHistory.undoLabel.value).toBe(
        outcome === "committed" ? "earlier" : "saved before both",
      );
      const undo = engine.submitUndo();
      await undo;
      await flush();
      commits.at(-1)!.resolve({ value: "undone" });
      await expect(undo.outcome).resolves.toMatchObject({
        status: "committed",
      });
    },
  );

  it("Redo still works after later edits and their Undos pass the Undo depth", async () => {
    const pendingEdit = deferred<void>();
    const { engine, commits, commandHistory } = makeHarness({
      capacity: 3,
      failPreparationFor: "bad preview",
      previewPreparation: pendingEdit.promise,
    });
    const earlier = engine.submitExecute(
      { action: "moveNodes", label: "saving", segment: 1 },
      queueInput,
    );
    await earlier;
    await flush();
    const reverted = engine.submitExecute(
      { action: "moveNodes", label: "restore to Redo", segment: 2 },
      queueInput,
    );
    await reverted;
    await engine.submitUndo().outcome;
    const failed = engine.submitExecute(
      { action: "moveNodes", label: "bad preview", segment: 3 },
      queueInput,
    );
    const failedPreview = expect(failed).rejects.toThrow(
      "preview preparation failed",
    );
    for (let index = 0; index < 4; ++index) {
      const later = engine.submitExecute(
        { action: "moveNodes", label: `later pair ${index}`, segment: 4 },
        queueInput,
      );
      await later;
      await engine.submitUndo().outcome;
    }
    pendingEdit.resolve();
    await failedPreview;
    await failed.outcome;
    expect(commandHistory.redoLabel.value).toBe("restore to Redo");

    const redo = engine.submitRedo();
    await redo;
    commits[0]!.resolve({ value: "first saved" });
    await earlier.outcome;
    await flush();
    expect(commits.at(-1)!.editRequest.name).toBe("restore to Redo:0");
    commits.at(-1)!.resolve({ value: "redone" });
    await redo.outcome;
    expect(commandHistory.undoLabel.value).toBe("restore to Redo");
    expect(commandHistory.canRedo.value).toBe(false);
  });

  it.each([false, true])(
    "an edit canceled while it is built is never shown or saved (throws: %s)",
    async (throws) => {
      const pendingEdit = deferred<void>();
      const harness = makeHarness({
        delayPreparationFor: "later",
        failPreparationFor: throws ? "later" : undefined,
        previewPreparation: pendingEdit.promise,
      });
      const { engine, commits, commandHistory, events, getReloadRequired } =
        harness;
      await saveEdit(harness, "saved");
      const failed = engine.submitExecute(
        { action: "moveNodes", label: "failed", segment: 1 },
        queueInput,
      );
      await failed;
      await flush();
      const later = engine.submitExecute(
        { action: "moveNodes", label: "later", segment: 2 },
        queueInput,
      );
      const canceled = expect(later).rejects.toThrow(
        "Canceled because an earlier edit was not saved",
      );
      await flush();
      commits.at(-1)!.reject(makeRejection());
      await Promise.all([failed.outcome, later.outcome, canceled]);
      pendingEdit.resolve();
      await flush();
      expect(getReloadRequired()).toBeUndefined();
      expect(commandHistory.undoLabel.value).toBe("saved");
      expect(commandHistory.canRedo.value).toBe(false);
      expect(events).not.toContain("preview:3");
      expect(commits).toHaveLength(2);
      await saveEdit(harness, "fresh");
      expect(commandHistory.undoLabel.value).toBe("fresh");
    },
  );

  it("after edits on several large skeletons, Undo keeps the newest edits within the node limit and says older edits were dropped", async () => {
    const nodeCountBySkeleton: Record<string, number> = { A: 600, B: 600 };
    const harness = makeHarness({
      historyNodeLimit: 1000,
      countRetainedHistoryNodes: (previews) =>
        Object.entries(nodeCountBySkeleton)
          .filter(([skeleton]) =>
            previews.some((preview) =>
              preview.startsWith(`preview:${skeleton}`),
            ),
          )
          .reduce((total, [, nodeCount]) => total + nodeCount, 0),
    });
    await saveEdit(harness, "A move");
    await saveEdit(harness, "B move");
    await flush();

    expect(harness.commandHistory.undoLabel.value).toBe("B move");
    await saveUndo(harness);
    expect(harness.commandHistory.canUndo.value).toBe(false);
    expect(harness.commandHistory.olderEditsDropped.value).toBe(true);
  });

  it("the node limit never drops the next Redo", async () => {
    const nodeCountBySkeleton: Record<string, number> = {
      A: 400,
      B: 400,
      C: 400,
    };
    const harness = makeHarness({
      historyNodeLimit: 1000,
      countRetainedHistoryNodes: (previews) =>
        Object.entries(nodeCountBySkeleton)
          .filter(([skeleton]) =>
            previews.some((preview) =>
              preview.startsWith(`preview:${skeleton}`),
            ),
          )
          .reduce((total, [, nodeCount]) => total + nodeCount, 0),
    });
    const { engine, commits, commandHistory } = harness;
    await saveEdit(harness, "A move");
    await saveEdit(harness, "B move");
    await saveUndo(harness);
    const undoA = engine.submitUndo();
    await undoA;
    await flush();
    const executeC = engine.submitExecute(
      { action: "moveNodes", label: "C move", segment: 1 },
      queueInput,
    );
    await executeC;
    await flush();
    commits.at(-1)!.resolve({ value: "undone" });
    await undoA.outcome;
    await flush();
    commits.at(-1)!.reject(makeRejection());
    await executeC.outcome.catch(() => {});
    await flush();

    expect(commandHistory.redoLabel.value).toBe("A move");
  });

  it("many edits on one large skeleton keep their whole Undo history", async () => {
    const harness = makeHarness({
      historyNodeLimit: 500,
      countRetainedHistoryNodes: (previews) =>
        previews.length === 0 ? 0 : 600,
    });
    for (const label of ["A move 1", "A move 2", "A move 3"]) {
      await saveEdit(harness, label);
    }
    await flush();

    for (const label of ["A move 3", "A move 2", "A move 1"]) {
      expect(harness.commandHistory.undoLabel.value).toBe(label);
      await saveUndo(harness);
    }
    expect(harness.commandHistory.canUndo.value).toBe(false);
    expect(harness.commandHistory.olderEditsDropped.value).toBe(false);
  });

  it("requires a reload when Undo history cannot be restored after a rejection", async () => {
    const harness = makeHarness();
    const { engine, commits, commandHistory, getReloadRequired } = harness;
    await saveEdit(harness, "saved");
    const failed = engine.submitExecute(
      { action: "moveNodes", label: "failed", segment: 1 },
      queueInput,
    );
    await failed;
    await flush();
    vi.spyOn(commandHistory, "rollbackFrom").mockImplementationOnce(() => {
      throw new Error("history restoration failed");
    });
    commits.at(-1)!.reject(makeRejection());
    await failed.outcome;
    expect(getReloadRequired()).toMatchObject({
      reason: "local-preview-reset-failed",
    });
    expect(engine.canUndo()).toBe(false);
    expect(engine.canRedo()).toBe(false);
    expect(() =>
      engine.submitExecute(
        { action: "moveNodes", label: "blocked", segment: 1 },
        queueInput,
      ),
    ).toThrow();
  });

  it("recent activity lists more saved edits than the Undo depth", async () => {
    const harness = makeHarness({ capacity: 3 });
    for (let index = 0; index < 5; ++index)
      await saveEdit(harness, `edit ${index}`);
    expect(harness.engine.getRecentActivity()).toHaveLength(5);
  });

  it("recent activity keeps only the latest 64 edits", async () => {
    const harness = makeHarness();
    for (let index = 0; index < 65; ++index)
      await saveEdit(harness, `edit ${index}`);
    const activity = harness.engine.getRecentActivity();
    expect(activity).toHaveLength(64);
    expect(activity[0]!.commandLabel).toBe("edit 64");
  });

  it("shows why the server rejected an edit, in the queue and in recent activity, without the request URL", async () => {
    const { engine, commits } = makeHarness();
    const execution = engine.submitExecute(
      { action: "moveNodes", label: "Delete node", segment: 1 },
      queueInput,
    );
    await execution;
    await flush();
    commits[0]!.reject(
      makeHttpRejection(
        "Skeleton cannot be deleted because it is associated with a task.",
      ),
    );
    await execution.outcome;
    const reason =
      "Request failed with HTTP 409 (Conflict). Skeleton cannot be deleted because it is associated with a task.";
    expect(engine.getSnapshot()).toMatchObject([
      { status: "not-saved", reason },
    ]);
    expect(engine.getRecentActivity()).toMatchObject([
      { status: "not-saved", reason },
    ]);
  });

  it("shortens a long server explanation of a rejected edit to 240 characters", async () => {
    const { engine, commits } = makeHarness();
    const execution = engine.submitExecute(
      { action: "moveNodes", label: "Delete node", segment: 1 },
      queueInput,
    );
    await execution;
    await flush();
    commits[0]!.reject(
      makeHttpRejection("A very long provider explanation. ".repeat(30)),
    );
    await execution.outcome;
    const reason = engine.getRecentActivity()[0]!.reason!;
    expect(reason).toMatch(
      /^Request failed with HTTP 409 \(Conflict\)\. A very long provider explanation\./,
    );
    expect(reason).toHaveLength(240);
    expect(reason.endsWith("…")).toBe(true);
  });

  it("the Queue tab shows an edit as preparing, then saving, then saved", async () => {
    const { engine, commits } = makeHarness();
    const execution = engine.submitExecute(
      { action: "moveNodes", label: "edit", segment: 1 },
      queueInput,
    );
    expect(engine.getSnapshot()).toMatchObject([{ status: "preparing" }]);
    await execution;
    await flush();
    expect(engine.getSnapshot()).toMatchObject([{ status: "saving" }]);
    commits[0].resolve({ value: "saved" });
    await execution.outcome;
    expect(engine.getSnapshot()).toMatchObject([{ status: "saved" }]);
  });

  it("shows each edit as soon as it is ready, but saves them in the order they were made", async () => {
    const firstPreparation = deferred<void>();
    const { engine, commits, events } = makeHarness();
    const first = engine.submitExecute(
      {
        action: "moveNodes",
        label: "first",
        segment: 1,
        prepare: firstPreparation.promise,
      },
      queueInput,
    );
    const second = engine.submitExecute(
      { action: "moveNodes", label: "second", segment: 2 },
      queueInput,
    );

    await expect(second).resolves.toBe(true);
    await flush();
    expect(events).toContain("preview:2");
    expect(commits).toHaveLength(0);

    firstPreparation.resolve();
    await expect(first).resolves.toBe(true);
    await flush();
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "first:0",
    ]);
    commits[0]!.resolve({ value: "first saved" });
    await expect(first.outcome).resolves.toMatchObject({
      status: "committed",
    });
    await flush();
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "first:0",
      "second:0",
    ]);
    commits[1]!.resolve({ value: "second saved" });
    await expect(second.outcome).resolves.toMatchObject({
      status: "committed",
    });
  });

  it.each(["rejected", "indeterminate"] as const)(
    "asks for a reload and cancels later edits when a later step of a multi-step edit is %s",
    async (disposition) => {
      const { engine, commits, events, getReloadRequired } = makeHarness();
      const compound = engine.submitExecute(
        { action: "moveNodes", label: "compound", segment: 1, steps: 2 },
        queueInput,
      );
      const later = engine.submitExecute(
        { action: "moveNodes", label: "later", segment: 2 },
        queueInput,
      );
      await Promise.all([compound, later]);
      await flush();

      commits[0]!.resolve({ value: "first step saved" });
      await flush();
      expect(commits[1]!.editRequest.name).toBe("compound:1");
      commits[1]!.reject(
        Object.assign(new Error("second step failed"), { disposition }),
      );
      await flush();

      expect(getReloadRequired()).toMatchObject({
        reason: "committed-preview-apply-failed",
      });
      await expect(compound.outcome).resolves.toMatchObject({
        status: "reload-required",
        reloadRequired: { reason: "committed-preview-apply-failed" },
      });
      expect(events).not.toContain("authority:1:saved:compound");
      await expect(later.outcome).resolves.toMatchObject({
        status: "unchanged",
        reason: "not-started",
      });
      expect(engine.getRecentActivity()).toMatchObject([
        {
          commandLabel: "later",
          status: "not-saved",
          reason: "Canceled because another edit requires a page reload.",
        },
      ]);
      expect(engine.canUndo()).toBe(false);
      expect(engine.canRedo()).toBe(false);
      expect(commits).toHaveLength(2);
    },
  );

  it("a multi-step edit that fails part-way keeps other queues on the same source from sending", async () => {
    const options = {
      coordinator: new SpatialSkeletonEditRequestLockTable(),
      editRequestScope: {},
    };
    const { engine, commits } = makeHarness(options);
    const peer = makeHarness(options);
    const compound = engine.submitExecute(
      { action: "moveNodes", label: "compound", segment: 1, steps: 2 },
      queueInput,
    );
    await compound;
    await flush();
    await peer.engine.submitExecute(
      { action: "moveNodes", label: "peer", segment: 3 },
      queueInput,
    );

    commits[0]!.resolve({ value: "first step saved" });
    await flush();
    commits[1]!.reject(makeRejection(new Error("second step failed")));
    await compound.outcome;
    await flush();

    expect(peer.commits).toHaveLength(0);
    await Promise.all([engine.dispose(), peer.engine.dispose()]);
  });

  it("a rejected edit is undone on screen and cancels every later edit", async () => {
    const { engine, commits } = makeHarness();
    const failed = engine.submitExecute(
      { action: "moveNodes", label: "failed", segment: 1 },
      queueInput,
    );
    const later = engine.submitExecute(
      { action: "moveNodes", label: "later", segment: 2 },
      queueInput,
    );
    await Promise.all([failed, later]);
    await flush();
    const rejection = makeRejection();
    commits[0]!.reject(rejection);

    await expect(failed.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "rejected",
      error: rejection,
    });
    await expect(later.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "not-started",
      error: expect.objectContaining({
        message: "Canceled because an earlier edit was not saved.",
      }),
    });
    expect(engine.getSnapshot()[0]).toMatchObject({
      canceledLaterIntentCount: 1,
    });
    expect(engine.canUndo()).toBe(false);
    expect(engine.canRedo()).toBe(false);
    expect(commits).toHaveLength(1);
  });

  it("a rejected edit and the later edits it cancels still finish when the Undo history cannot be updated", async () => {
    const { engine, commits, preview, getReloadRequired } = makeHarness();
    const failed = engine.submitExecute(
      { action: "moveNodes", label: "failed", segment: 1 },
      queueInput,
    );
    const later = engine.submitExecute(
      { action: "moveNodes", label: "later", segment: 2 },
      queueInput,
    );
    await Promise.all([failed, later]);
    await flush();
    const updateRetainedHistory = preview.setRetainedHistoryPreviews;
    preview.setRetainedHistoryPreviews = () => {
      preview.setRetainedHistoryPreviews = updateRetainedHistory;
      throw new Error("history update failed");
    };
    commits[0]!.reject(makeRejection());

    await expect(failed.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "rejected",
    });
    await expect(later.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "not-started",
    });
    expect(getReloadRequired()).toMatchObject({
      reason: "local-preview-reset-failed",
    });
  });

  it("asks for a reload when a rejected edit cannot be removed from the screen", async () => {
    const { engine, commits, getReloadRequired } = makeHarness({
      failRollback: true,
    });
    const failed = engine.submitExecute(
      { action: "moveNodes", label: "failed", segment: 1 },
      queueInput,
    );
    const later = engine.submitExecute(
      { action: "moveNodes", label: "later", segment: 2 },
      queueInput,
    );
    await Promise.all([failed, later]);
    await flush();
    commits[0]!.reject(makeRejection());

    await expect(failed.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "rejected",
    });
    await expect(later.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "not-started",
    });
    expect(getReloadRequired()).toMatchObject({
      reason: "local-preview-reset-failed",
    });
    expect(engine.getSnapshot()[0]).toMatchObject({
      canceledLaterIntentCount: 1,
    });
    expect(engine.canUndo()).toBe(false);
    expect(engine.canRedo()).toBe(false);
    expect(commits).toHaveLength(1);
  });

  it("an edit and its Undo both fail when the screen cannot drop them", async () => {
    const earlierPreparation = deferred<void>();
    const { engine, commits } = makeHarness({ failRollback: true });
    const earlier = engine.submitExecute(
      {
        action: "moveNodes",
        label: "earlier",
        segment: 1,
        prepare: earlierPreparation.promise,
      },
      queueInput,
    );
    const move = engine.submitExecute(
      { action: "moveNodes", label: "move", segment: 2 },
      queueInput,
    );
    await expect(move).resolves.toBe(true);

    const undo = engine.submitUndo();
    await expect(undo).rejects.toThrow(
      "Canceled because an earlier edit was not saved",
    );
    await expect(move.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "not-started",
      error: expect.objectContaining({
        message: "rollback failed",
      }),
    });
    await expect(undo.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "not-started",
    });
    expect(commits).toHaveLength(0);

    await expect(earlier).resolves.toBe(true);
    const disposal = engine.dispose();
    earlierPreparation.resolve();
    await disposal;
  });

  it("Undo of an edit waiting to be sent cancels it without sending a request", async () => {
    const { engine, commits } = makeHarness();
    const sending = engine.submitExecute(
      { action: "moveNodes", label: "sending", segment: 1 },
      queueInput,
    );
    const waiting = engine.submitExecute(
      { action: "moveNodes", label: "waiting", segment: 2 },
      queueInput,
    );
    await Promise.all([sending, waiting]);
    await flush();

    const undo = engine.submitUndo();
    await expect(undo.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "no-op",
    });
    await expect(waiting.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "no-op",
    });
    commits[0]!.resolve({ value: "saved" });
    await sending.outcome;
    await flush();
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "sending:0",
    ]);
  });

  it("accepts an Undo when the queue is full", async () => {
    const pendingPreview = deferred<void>();
    const { engine, commits } = makeHarness({
      capacity: 1,
      delayPreparationFor: "unsent",
      previewPreparation: pendingPreview.promise,
    });
    const unsent = engine.submitExecute(
      { action: "moveNodes", label: "unsent", segment: 1 },
      queueInput,
    );
    expect(() =>
      engine.submitExecute(
        { action: "moveNodes", label: "refused", segment: 2 },
        queueInput,
      ),
    ).toThrow("safety limit");

    const undo = engine.submitUndo();
    await expect(undo.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "no-op",
    });
    await expect(unsent.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "no-op",
    });
    pendingPreview.resolve();
    await flush();
    expect(commits).toHaveLength(0);
  });

  it("asks for a reload and sends no waiting edit when the screen cannot be reset", async () => {
    const coordinator = new SpatialSkeletonEditRequestLockTable();
    const editRequestScope = {};
    const externalLock = await coordinator.acquire({ editRequestScope });
    const { engine, commits, getReloadRequired } = makeHarness({
      coordinator,
      editRequestScope,
      failPreparationFor: "bad preview",
      failRollback: true,
    });
    const first = engine.submitExecute(
      { action: "moveNodes", label: "waiting", segment: 1 },
      queueInput,
    );
    const failed = engine.submitExecute(
      { action: "moveNodes", label: "bad preview", segment: 2 },
      queueInput,
    );
    await expect(first).resolves.toBe(true);
    await expect(failed).rejects.toThrow("preview preparation failed");
    await expect(first.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "not-started",
    });
    expect(getReloadRequired()).toMatchObject({
      reason: "local-preview-reset-failed",
    });

    externalLock.release();
    await flush();
    expect(commits).toHaveLength(0);
  });

  it("closing the layer drops unsent edits without sending an Undo", async () => {
    const pendingEdit = deferred<void>();
    const { engine, commits, commandHistory } = makeHarness();
    const execution = engine.submitExecute(
      {
        action: "moveNodes",
        label: "unsent",
        segment: 1,
        prepare: pendingEdit.promise,
      },
      queueInput,
    );
    const disposal = engine.dispose();
    pendingEdit.resolve();
    await expect(disposal).resolves.toBeUndefined();
    await expect(execution).rejects.toThrow(/disposed/);
    await expect(execution.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "not-started",
    });
    expect(commandHistory.canUndo.value).toBe(false);
    expect(commits).toHaveLength(0);
  });

  it("a save rejected after the layer closes is reported as not saved", async () => {
    const { engine, commits } = makeHarness();
    const execution = engine.submitExecute(
      { action: "moveNodes", label: "started", segment: 1 },
      queueInput,
    );
    await execution;
    await flush();
    const disposal = engine.dispose();
    commits[0]!.reject(makeRejection());
    await expect(disposal).resolves.toBeUndefined();
    await expect(execution.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "rejected",
    });
    expect(commits).toHaveLength(1);
  });

  it("asks for a reload when closing cannot remove a shown edit", async () => {
    const { engine, commits, getReloadRequired } = makeHarness({
      failRollback: true,
    });
    const execution = engine.submitExecute(
      { action: "moveNodes", label: "started", segment: 1 },
      queueInput,
    );
    await execution;
    await flush();

    const disposal = engine.dispose();
    expect(getReloadRequired()).toMatchObject({
      reason: "local-preview-reset-failed",
    });
    commits[0]!.reject(makeRejection());
    await expect(disposal).resolves.toBeUndefined();
    await expect(execution.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "rejected",
    });
    expect(commits).toHaveLength(1);
  });

  it("asks for a reload when an edit saves after the layer closes", async () => {
    const { engine, commits, getReloadRequired } = makeHarness();
    const execution = engine.submitExecute(
      { action: "moveNodes", label: "started", segment: 1 },
      queueInput,
    );
    await execution;
    await flush();
    const disposal = engine.dispose();
    commits[0]!.resolve({ value: "saved" });
    await expect(disposal).resolves.toBeUndefined();
    expect(getReloadRequired()).toMatchObject({
      reason: "committed-preview-apply-failed",
    });
    await expect(execution.outcome).resolves.toMatchObject({
      status: "reload-required",
    });
    expect(commits).toHaveLength(1);
  });

  it("an edit waiting in another queue of the layer is canceled when the layer requires a reload", async () => {
    let layerReloadRequired: SpatialSkeletonReloadRequiredDetails | undefined;
    const reloadRequired: SpatialSkeletonReloadRequiredHook = {
      get: () => layerReloadRequired,
      mark: (candidate) => {
        if (layerReloadRequired !== undefined) return false;
        layerReloadRequired = candidate;
        return true;
      },
    };
    const first = makeHarness({ reloadRequired });
    const second = makeHarness({ reloadRequired });
    const inputs = makeInputPreparation();
    const waiting = second.engine.submitExecute(
      { action: "moveNodes", label: "waiting", segment: 2 },
      inputs.preparation,
    );
    const unknown = first.engine.submitExecute(
      { action: "moveNodes", label: "unknown", segment: 1 },
      queueInput,
    );
    await unknown;
    await flush();
    first.commits[0]!.reject(new Error("network lost"));
    await flush();
    second.engine.stopForReloadRequired();
    inputs.read.resolve();
    await expect(waiting.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "not-started",
    });
    expect(second.commits).toHaveLength(0);
  });

  it("after a save with an unknown outcome, asks for a reload and sends nothing more", async () => {
    const { engine, commits, getReloadRequired } = makeHarness();
    const first = engine.submitExecute(
      { action: "moveNodes", label: "unknown", segment: 1 },
      queueInput,
    );
    const later = engine.submitExecute(
      { action: "moveNodes", label: "later", segment: 2 },
      queueInput,
    );
    await Promise.all([first, later]);
    await flush();
    commits[0]!.reject(new Error("network lost"));
    await flush();
    expect(getReloadRequired()).toMatchObject({
      reason: "authority-indeterminate",
    });
    await expect(first.outcome).resolves.toMatchObject({
      status: "reload-required",
      reloadRequired: { reason: "authority-indeterminate" },
    });
    expect(
      engine.getSnapshot().find((entry) => entry.commandLabel === "unknown"),
    ).toMatchObject({ status: "reload-required" });
    expect(engine.getRecentActivity()).toMatchObject([
      {
        commandLabel: "later",
        status: "not-saved",
        reason: "Canceled because another edit requires a page reload.",
      },
    ]);
    expect(
      engine.getSnapshot().find((entry) => entry.commandLabel === "later"),
    ).toMatchObject({
      status: "not-saved",
      reason: "Canceled because another edit requires a page reload.",
    });
    expect(commits).toHaveLength(1);
  });

  it("sends Undo and Redo of a saved edit as undo and redo requests", async () => {
    const { engine, commits } = makeHarness();
    const execute = engine.submitExecute(
      { action: "moveNodes", label: "move", segment: 1 },
      queueInput,
    );
    await execute;
    await flush();
    commits[0]!.resolve({ value: "saved" });
    await execute.outcome;

    const undo = engine.submitUndo();
    await undo;
    await flush();
    expect(commits[1]!.context.kind).toBe("undo");
    commits[1]!.resolve({ value: "undone" });
    await undo.outcome;

    const redo = engine.submitRedo();
    await redo;
    await flush();
    expect(commits[2]!.context.kind).toBe("redo");
    commits[2]!.resolve({ value: "redone" });
    await expect(redo.outcome).resolves.toMatchObject({ status: "committed" });
  });

  it("saves an edit once its skeleton has loaded", async () => {
    const { engine, commits } = makeHarness();
    const inputs = makeInputPreparation();
    const execution = engine.submitExecute(
      { action: "moveNodes", label: "move", segment: 1 },
      inputs.preparation,
    );
    await flush();
    expect(commits).toHaveLength(0);
    inputs.read.resolve();
    await execution;
    await flush();
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "move:0",
    ]);
    commits[0]!.resolve({ value: "saved" });
    await expect(execution.outcome).resolves.toMatchObject({
      status: "committed",
    });
  });

  it("prepares an edit again when its skeleton changes during preparation, then saves it", async () => {
    const { engine, commits } = makeHarness();
    let checks = 0;
    const inputs = makeInputPreparation({
      assertCurrent: () => {
        if (++checks === 1) {
          throw new SpatialSkeletonInspectionRequiredError(
            { segmentId: 2n },
            "skeleton-changed",
          );
        }
      },
    });
    const earlier = engine.submitExecute(
      { action: "moveNodes", label: "earlier", segment: 1 },
      queueInput,
    );
    const changed = engine.submitExecute(
      { action: "moveNodes", label: "changed", segment: 2 },
      inputs.preparation,
    );
    await earlier;
    await flush();
    expect(inputs.preparation.acquire).toHaveBeenCalledOnce();
    commits[0]!.resolve({ value: "earlier saved" });
    await earlier.outcome;

    inputs.read.resolve();
    await changed;
    await flush();
    expect(inputs.preparation.acquire).toHaveBeenCalledTimes(2);
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "earlier:0",
      "changed:0",
    ]);
    commits[1]!.resolve({ value: "changed saved" });
    await expect(changed.outcome).resolves.toMatchObject({
      status: "committed",
    });
  });

  it("an edit waiting for its skeleton to load keeps its place ahead of later edits", async () => {
    const { engine, events, commits } = makeHarness();
    const cold = makeInputPreparation();
    const warm = makeInputPreparation();
    warm.read.resolve();
    const first = engine.submitExecute(
      { action: "moveNodes", label: "cold", segment: 1 },
      cold.preparation,
    );
    const second = engine.submitExecute(
      { action: "moveNodes", label: "warm", segment: 2 },
      warm.preparation,
    );
    expect(engine.getSnapshot().map(({ intentId }) => intentId)).toEqual([
      1, 2,
    ]);
    expect(engine.canUndo()).toBe(true);
    await flush();
    expect(cold.preparation.acquire).toHaveBeenCalledOnce();
    expect(warm.preparation.acquire).not.toHaveBeenCalled();
    expect(events.filter((event) => event.startsWith("preview:"))).toEqual([]);
    expect(commits).toHaveLength(0);
    cold.read.resolve();
    await Promise.all([first, second]);
    await flush();
    expect(events.filter((event) => event.startsWith("preview:"))).toEqual([
      "preview:1",
      "preview:2",
    ]);
    expect(commits[0].editRequest.name).toBe("cold:0");
    commits[0].resolve({ value: "saved" });
    await first.outcome;
    await flush();
    expect(commits[1].editRequest.name).toBe("warm:0");
    commits[1].resolve({ value: "saved" });
    await second.outcome;
    expect(cold.released).toHaveBeenCalledOnce();
    expect(warm.released).toHaveBeenCalledOnce();
  });

  it.each([false, true])(
    "Undo of an edit still loading cancels it, and Redo starts it again (read started: %s)",
    async (started) => {
      const { engine, events, commits } = makeHarness();
      const cold = makeInputPreparation();
      const first = engine.submitExecute(
        { action: "moveNodes", label: "cold", segment: 1 },
        cold.preparation,
      );
      if (started) await flush();
      const undo = engine.submitUndo();
      await Promise.all([first, undo]);
      expect(commits).toHaveLength(0);
      expect(engine.canRedo()).toBe(true);
      expect(events.filter((event) => event.startsWith("preview:"))).toEqual(
        [],
      );
      expect(cold.released).toHaveBeenCalledOnce();
      if (started) expect(cold.signals[0].aborted).toBe(true);
      const redo = engine.submitRedo();
      cold.read.resolve();
      await redo;
      await flush();
      expect(commits).toHaveLength(1);
      expect(commits[0].context.kind).toBe("redo");
      commits[0].resolve({ value: "redone" });
      await redo.outcome;
      expect(engine.canUndo()).toBe(true);
    },
  );

  it("a skeleton that fails to load cancels its edit and every later edit before anything is sent", async () => {
    const { engine, commits, commandHistory } = makeHarness();
    const cold = makeInputPreparation();
    const warm = makeInputPreparation();
    warm.read.resolve();
    const first = engine.submitExecute(
      { action: "moveNodes", label: "cold", segment: 1 },
      cold.preparation,
    );
    const second = engine.submitExecute(
      { action: "moveNodes", label: "warm", segment: 2 },
      warm.preparation,
    );
    const results = Promise.allSettled([first, second]);
    await flush();
    cold.read.reject(new Error("read failed"));
    const result = await results;
    expect(result.every(({ status }) => status === "rejected")).toBe(true);
    await Promise.all([first.outcome, second.outcome]);
    expect(warm.preparation.acquire).not.toHaveBeenCalled();
    expect(commits).toHaveLength(0);
    expect(commandHistory.canUndo.value).toBe(false);
    expect(engine.getSnapshot()).toMatchObject([
      {
        status: "not-saved",
        unchangedReason: "not-started",
        canceledLaterIntentCount: 1,
      },
      { status: "not-saved", unchangedReason: "not-started" },
    ]);
    expect(cold.released).toHaveBeenCalledOnce();
    expect(warm.released).toHaveBeenCalledOnce();
  });

  it("an edit still loading counts toward the pending-edit limit", async () => {
    const { engine } = makeHarness({ capacity: 1 });
    const cold = makeInputPreparation();
    const refused = makeInputPreparation();
    const first = engine.submitExecute(
      { action: "moveNodes", label: "cold", segment: 1 },
      cold.preparation,
    );
    expect(() =>
      engine.submitExecute(
        { action: "moveNodes", label: "later", segment: 2 },
        refused.preparation,
      ),
    ).toThrow("safety limit");
    expect(refused.preparation.validate).not.toHaveBeenCalled();
    expect(refused.preparation.acquire).not.toHaveBeenCalled();
    await engine.dispose();
    await expect(first).rejects.toThrow("disposed");
    expect(cold.released).toHaveBeenCalledOnce();
  });

  it("closing the layer while a skeleton loads stops the edit from being shown or saved", async () => {
    const { engine, events, commits } = makeHarness();
    const cold = makeInputPreparation();
    const first = engine.submitExecute(
      { action: "moveNodes", label: "cold", segment: 1 },
      cold.preparation,
    );
    await flush();
    await engine.dispose();
    await expect(first).rejects.toThrow("disposed");
    expect(cold.signals[0].aborted).toBe(true);
    cold.read.resolve();
    await flush();
    expect(commits).toHaveLength(0);
    expect(events.filter((event) => event.startsWith("preview:"))).toEqual([]);
    expect(cold.released).toHaveBeenCalledOnce();
  });
});
