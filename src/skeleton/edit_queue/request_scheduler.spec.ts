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
  SpatialSkeletonEditRequestContext,
  SpatialSkeletonEditRequestFailureDisposition,
  SpatialSkeletonEditRequestAdapter,
} from "#src/skeleton/edit_queue/api.js";
import type { SpatialSkeletonEditRequestLock } from "#src/skeleton/edit_queue/request_scheduler.js";
import {
  SpatialSkeletonEditRequestLockTable,
  SpatialSkeletonRequestScheduler,
  SpatialSkeletonRequestSchedulerDisposedError,
} from "#src/skeleton/edit_queue/request_scheduler.js";

interface EditRequest {
  readonly name: string;
}

interface Result {
  readonly authority: string;
}

interface CommitCall {
  readonly editRequest: EditRequest;
  readonly context: SpatialSkeletonEditRequestContext;
  resolve(result: Result): void;
  reject(error: unknown): void;
}

interface ClassifiedError extends Error {
  disposition: SpatialSkeletonEditRequestFailureDisposition;
}

function classifiedError(
  disposition: SpatialSkeletonEditRequestFailureDisposition,
) {
  return Object.assign(new Error(disposition), {
    disposition,
  }) as ClassifiedError;
}

function makeAdapter(editRequestScope: object = {}) {
  const commits: CommitCall[] = [];
  const getEditRequestScope = vi.fn(() => editRequestScope);
  const adapter: SpatialSkeletonEditRequestAdapter<EditRequest, Result> = {
    get editRequestScope() {
      return getEditRequestScope();
    },
    commit: vi.fn(
      (editRequest: EditRequest, context: SpatialSkeletonEditRequestContext) =>
        new Promise<Result>((resolve, reject) => {
          commits.push({ editRequest, context, resolve, reject });
        }),
    ),
    classifyFailure: (error) =>
      (error as ClassifiedError).disposition ?? "indeterminate",
  };
  return { adapter, commits, getEditRequestScope };
}

function attemptRequest(editRequest: EditRequest) {
  return {
    materializeEditRequest: () => editRequest,
  };
}

async function flush() {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

async function isPending(promise: Promise<unknown>) {
  const marker = {};
  return (await Promise.race([promise, Promise.resolve(marker)])) === marker;
}

describe("SpatialSkeletonEditRequestLock", () => {
  it("a retained lease keeps later edits to the same source waiting until it is released", async () => {
    const lock = new SpatialSkeletonEditRequestLockTable();
    const editRequestScope = {};
    const lease = await lock.acquire({ editRequestScope });
    expect(lease.keepLocked()).toBe(true);
    expect(lease.state).toBe("kept");

    const waiting = lock.acquire({ editRequestScope });
    expect(await isPending(waiting)).toBe(true);
    expect(lease.keepLocked()).toBe(false);

    expect(lease.release()).toBe(true);
    const next = await waiting;
    expect(next.state).toBe("held");
    expect(lease.release()).toBe(false);
    next.release();
  });

  it("refuses an acquisition that was already cancelled", async () => {
    const lock = new SpatialSkeletonEditRequestLockTable();
    const controller = new AbortController();
    controller.abort("stopped");
    await expect(
      lock.acquire({ editRequestScope: {}, signal: controller.signal }),
    ).rejects.toBe("stopped");
  });
});

describe("SpatialSkeletonRequestScheduler", () => {
  it("sends an edit and keeps the source locked until the queue releases it", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    const attempt = scheduler.schedule(
      "redo",
      attemptRequest({ name: "move" }),
    );
    await flush();

    expect(attempt.phase).toBe("committing");
    expect(attempt.cancelBeforeCommit("too late")).toBe(false);
    expect(commits[0]!.context).toEqual(
      expect.objectContaining({
        operationId: attempt.operationId,
        kind: "redo",
      }),
    );
    commits[0]!.resolve({ authority: "accepted" });

    const settlement = await attempt.attemptOutcome;
    expect(settlement.outcome).toEqual({
      status: "committed",
      result: { authority: "accepted" },
    });
    expect(settlement.lock?.state).toBe("held");
    expect(attempt.phase).toBe("settled");
    settlement.lock?.release();
  });

  it("sends edits to one source one at a time, in the order they were made", async () => {
    const editRequestScope = {};
    const coordinator = new SpatialSkeletonEditRequestLockTable();
    const { adapter, commits } = makeAdapter(editRequestScope);
    const firstScheduler = new SpatialSkeletonRequestScheduler({
      adapter,
      coordinator,
    });
    const secondScheduler = new SpatialSkeletonRequestScheduler({
      adapter,
      coordinator,
    });
    const first = firstScheduler.schedule(
      "execute",
      attemptRequest({ name: "first" }),
    );
    const second = secondScheduler.schedule(
      "execute",
      attemptRequest({ name: "second" }),
    );
    const thirdScheduler = new SpatialSkeletonRequestScheduler({
      adapter,
      coordinator,
    });
    const third = thirdScheduler.schedule(
      "execute",
      attemptRequest({ name: "third" }),
    );
    await flush();

    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "first",
    ]);
    commits[0]!.resolve({ authority: "first" });
    const firstSettlement = await first.attemptOutcome;
    await flush();
    expect(commits).toHaveLength(1);

    firstSettlement.lock?.release();
    await flush();
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "first",
      "second",
    ]);
    commits[1]!.resolve({ authority: "second" });
    const secondSettlement = await second.attemptOutcome;
    await flush();
    expect(commits).toHaveLength(2);

    secondSettlement.lock?.release();
    await flush();
    expect(commits[2]!.editRequest.name).toBe("third");
    commits[2]!.resolve({ authority: "third" });
    (await third.attemptOutcome).lock?.release();
  });

  it("saves edits to different sources at the same time", async () => {
    const coordinator = new SpatialSkeletonEditRequestLockTable();
    const firstAdapter = makeAdapter();
    const secondAdapter = makeAdapter();
    const firstScheduler = new SpatialSkeletonRequestScheduler({
      adapter: firstAdapter.adapter,
      coordinator,
    });
    const secondScheduler = new SpatialSkeletonRequestScheduler({
      adapter: secondAdapter.adapter,
      coordinator,
    });

    const first = firstScheduler.schedule(
      "execute",
      attemptRequest({ name: "first" }),
    );
    const second = secondScheduler.schedule(
      "execute",
      attemptRequest({ name: "second" }),
    );
    await flush();
    expect(firstAdapter.commits).toHaveLength(1);
    expect(secondAdapter.commits).toHaveLength(1);

    firstAdapter.commits[0]!.resolve({ authority: "first" });
    secondAdapter.commits[0]!.resolve({ authority: "second" });
    (await first.attemptOutcome).lock?.release();
    (await second.attemptOutcome).lock?.release();
  });

  it("holds back later edits after a save whose outcome is unknown", async () => {
    const coordinator = new SpatialSkeletonEditRequestLockTable();
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({
      adapter,
      coordinator,
    });
    const unknown = scheduler.schedule(
      "execute",
      attemptRequest({ name: "unknown" }),
    );
    await flush();
    commits[0]!.reject(classifiedError("indeterminate"));
    const settlement = await unknown.attemptOutcome;

    expect(settlement.lock?.state).toBe("held");
    expect(settlement.lock?.keepLocked()).toBe(true);
    const blocked = scheduler.schedule(
      "execute",
      attemptRequest({ name: "blocked" }),
    );
    await flush();
    expect(commits).toHaveLength(1);

    settlement.lock?.release();
    await flush();
    expect(commits[1]!.editRequest.name).toBe("blocked");
    commits[1]!.resolve({ authority: "saved" });
    (await blocked.attemptOutcome).lock?.release();
  });

  it("sends every step of a multi-step edit before the next edit", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    const first = scheduler.schedule(
      "execute",
      attemptRequest({ name: "split" }),
    );
    await flush();
    commits[0]!.resolve({ authority: "split" });
    const firstSettlement = await first.attemptOutcome;

    const queuedIntent = scheduler.schedule(
      "execute",
      attemptRequest({ name: "later-intent" }),
    );
    const compound = scheduler.runWithLock(
      firstSettlement.lock!,
      "execute",
      attemptRequest({ name: "reroot" }),
    );
    await flush();
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "split",
      "reroot",
    ]);

    commits[1]!.resolve({ authority: "reroot" });
    const compoundSettlement = await compound.attemptOutcome;
    expect(compoundSettlement.lock).toBe(firstSettlement.lock);
    compoundSettlement.lock?.release();
    await flush();
    expect(commits[2]!.editRequest.name).toBe("later-intent");
    commits[2]!.resolve({ authority: "later" });
    (await queuedIntent.attemptOutcome).lock?.release();
  });

  it("a canceled waiting edit is never sent", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    const running = scheduler.schedule(
      "execute",
      attemptRequest({ name: "running" }),
    );
    const materializeQueued = vi.fn(() => ({ name: "queued" }));
    const queued = scheduler.schedule("execute", {
      materializeEditRequest: materializeQueued,
    });
    const later = scheduler.schedule(
      "execute",
      attemptRequest({ name: "later" }),
    );
    const abortedController = new AbortController();
    abortedController.abort("stopped");
    const alreadyAborted = scheduler.schedule("execute", {
      ...attemptRequest({ name: "already-aborted" }),
      signal: abortedController.signal,
    });
    await flush();

    expect(queued.phase).toBe("waiting-for-lease");
    expect(queued.cancelBeforeCommit("reload required")).toBe(true);
    expect(queued.cancelBeforeCommit("already cancelled")).toBe(false);
    await expect(queued.attemptOutcome).resolves.toEqual(
      expect.objectContaining({
        outcome: expect.objectContaining({ status: "not-started" }),
      }),
    );
    await expect(alreadyAborted.attemptOutcome).resolves.toEqual(
      expect.objectContaining({
        outcome: expect.objectContaining({ status: "not-started" }),
      }),
    );
    expect(materializeQueued).not.toHaveBeenCalled();
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "running",
    ]);
    commits[0]!.resolve({ authority: "running" });
    (await running.attemptOutcome).lock?.release();
    await flush();
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "running",
      "later",
    ]);
    commits[1]!.resolve({ authority: "later" });
    (await later.attemptOutcome).lock?.release();
  });

  it("an edit canceled as its turn arrives is not sent", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    const running = scheduler.schedule(
      "execute",
      attemptRequest({ name: "running" }),
    );
    const queued = scheduler.schedule(
      "execute",
      attemptRequest({ name: "queued" }),
    );
    await flush();
    commits[0]!.resolve({ authority: "running" });
    const runningSettlement = await running.attemptOutcome;

    runningSettlement.lock?.release();
    expect(queued.cancelBeforeCommit("Reload-required latch")).toBe(true);
    await expect(queued.attemptOutcome).resolves.toEqual(
      expect.objectContaining({
        outcome: expect.objectContaining({ status: "not-started" }),
      }),
    );
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "running",
    ]);
  });

  it("a waiting edit is sent with the server IDs known when its turn comes", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    const running = scheduler.schedule(
      "execute",
      attemptRequest({ name: "running" }),
    );
    let authoritativeId = 11;
    const materializeEditRequest = vi.fn(() => ({
      name: `waiting:${authoritativeId}`,
    }));
    const waiting = scheduler.schedule("execute", { materializeEditRequest });
    await flush();
    expect(materializeEditRequest).not.toHaveBeenCalled();

    authoritativeId = 29;
    commits[0]!.resolve({ authority: "running" });
    (await running.attemptOutcome).lock?.release();
    await flush();
    expect(materializeEditRequest).toHaveBeenCalledTimes(1);
    expect(commits[1]!.editRequest.name).toBe("waiting:29");
    commits[1]!.resolve({ authority: "waiting" });
    (await waiting.attemptOutcome).lock?.release();
  });

  it("an edit that cannot be built keeps later edits waiting until the queue releases the source", async () => {
    const editRequestScope = {};
    const { adapter, commits } = makeAdapter(editRequestScope);
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    const error = new Error("identity is no longer resolvable");
    let acquiredLease: SpatialSkeletonEditRequestLock | undefined;
    const attempt = scheduler.schedule("execute", {
      onLockAcquired: (lease) => {
        acquiredLease = lease;
      },
      materializeEditRequest: () => {
        throw error;
      },
    });

    const settlement = await attempt.attemptOutcome;
    expect(settlement.outcome.status).toBe("not-started");
    expect(settlement.lock).toBe(acquiredLease);
    expect(acquiredLease?.state).toBe("held");
    expect(commits).toEqual([]);

    const blocked = scheduler.schedule(
      "execute",
      attemptRequest({ name: "blocked" }),
    );
    await flush();
    expect(commits).toEqual([]);
    acquiredLease?.release();
    await flush();
    commits[0]!.resolve({ authority: "saved" });
    (await blocked.attemptOutcome).lock?.release();
  });

  it("an edit canceled just before sending is not sent and keeps the source locked", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    let acquiredLease: SpatialSkeletonEditRequestLock | undefined;
    const attempt = scheduler.schedule("execute", {
      onLockAcquired: (lease) => {
        acquiredLease = lease;
      },
      materializeEditRequest: () => ({ name: "re-entrant" }),
      onCommitStarting: () => {
        expect(attempt.phase).toBe("waiting-for-lease");
        expect(attempt.cancelBeforeCommit("Reload-required observer")).toBe(
          true,
        );
      },
    });

    const settlement = await attempt.attemptOutcome;
    expect(settlement.outcome.status).toBe("not-started");
    expect(settlement.lock).toBe(acquiredLease);
    expect(acquiredLease?.state).toBe("held");
    expect(commits).toEqual([]);
    acquiredLease?.release();
  });

  it("closing stops edits that have not been sent and refuses new ones", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    let acquiredLease: SpatialSkeletonEditRequestLock | undefined;
    let resolveMaterialization!: (editRequest: EditRequest) => void;
    const materialization = new Promise<EditRequest>((resolve) => {
      resolveMaterialization = resolve;
    });
    const attempt = scheduler.schedule("execute", {
      onLockAcquired: (lease) => {
        acquiredLease = lease;
      },
      materializeEditRequest: () => materialization,
    });
    await flush();

    expect(scheduler.dispose()).toBe(true);
    expect(scheduler.dispose()).toBe(false);
    resolveMaterialization({ name: "too-late" });
    const settlement = await attempt.attemptOutcome;
    expect(settlement.outcome.status).toBe("not-started");
    expect(settlement.lock).toBe(acquiredLease);
    expect(acquiredLease?.state).toBe("held");
    expect(commits).toEqual([]);
    expect(() =>
      scheduler.schedule("execute", attemptRequest({ name: "late" })),
    ).toThrow(SpatialSkeletonRequestSchedulerDisposedError);
    expect(() =>
      scheduler.runWithLock(
        acquiredLease!,
        "execute",
        attemptRequest({ name: "late-compound" }),
      ),
    ).toThrow(SpatialSkeletonRequestSchedulerDisposedError);
    acquiredLease?.release();
  });

  it("does not abort transport that already started when disposed", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    const running = scheduler.schedule(
      "execute",
      attemptRequest({ name: "running" }),
    );
    await flush();
    expect(running.phase).toBe("committing");

    scheduler.dispose();
    commits[0]!.resolve({ authority: "late" });
    const settlement = await running.attemptOutcome;
    expect(settlement.outcome.status).toBe("committed");
    expect(settlement.lock?.state).toBe("held");
    settlement.lock?.release();
  });

  it("refuses a follow-up step on another source's lock or on a held lock", async () => {
    const coordinator = new SpatialSkeletonEditRequestLockTable();
    const editRequestScope = {};
    const { adapter, commits, getEditRequestScope } =
      makeAdapter(editRequestScope);
    const scheduler = new SpatialSkeletonRequestScheduler({
      adapter,
      coordinator,
    });
    expect(getEditRequestScope).toHaveBeenCalledTimes(1);

    const foreignLease = await coordinator.acquire({ editRequestScope: {} });
    expect(() =>
      scheduler.runWithLock(
        foreignLease,
        "execute",
        attemptRequest({ name: "foreign" }),
      ),
    ).toThrow("another edit request scope");
    foreignLease.release();

    const first = scheduler.schedule(
      "execute",
      attemptRequest({ name: "first" }),
    );
    await flush();
    commits[0]!.resolve({ authority: "first" });
    const lease = (await first.attemptOutcome).lock!;
    lease.keepLocked();
    expect(() =>
      scheduler.runWithLock(
        lease,
        "execute",
        attemptRequest({ name: "retained" }),
      ),
    ).toThrow("active plan lease");
    lease.release();
    expect(getEditRequestScope).toHaveBeenCalledTimes(1);
  });
});
