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

function makeAdapter(
  options: {
    editRequestScope?: object;
    classifyFailure?: SpatialSkeletonEditRequestAdapter<
      EditRequest,
      Result
    >["classifyFailure"];
  } = {},
) {
  const commits: CommitCall[] = [];
  const adapter: SpatialSkeletonEditRequestAdapter<EditRequest, Result> = {
    editRequestScope: options.editRequestScope ?? {},
    commit: (editRequest, context) =>
      new Promise<Result>((resolve, reject) => {
        commits.push({ editRequest, context, resolve, reject });
      }),
    classifyFailure:
      options.classifyFailure ??
      ((error) => (error as ClassifiedError).disposition ?? "indeterminate"),
  };
  return { adapter, commits };
}

function attemptRequest(editRequest: EditRequest) {
  return {
    materializeEditRequest: () => editRequest,
    onLockAcquired: () => undefined,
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
  it("grants waiting locks on one source in the order they were requested, once the kept lock is released", async () => {
    const lock = new SpatialSkeletonEditRequestLockTable();
    const editRequestScope = {};
    const kept = await lock.acquire({ editRequestScope });
    kept.keepLocked();

    const first = lock.acquire({ editRequestScope });
    const second = lock.acquire({ editRequestScope });
    expect(await isPending(first)).toBe(true);

    kept.release();
    const firstLock = await first;
    expect(await isPending(second)).toBe(true);
    firstLock.release();
    (await second).release();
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

    expect(attempt.cancelBeforeCommit("too late")).toBe("too-late");
    expect(commits[0]!.context).toEqual(
      expect.objectContaining({
        kind: "redo",
      }),
    );
    commits[0]!.resolve({ authority: "accepted" });

    const attemptOutcome = await attempt.attemptOutcome;
    expect(attemptOutcome.outcome).toEqual({
      status: "committed",
      editRequest: { name: "move" },
      result: { authority: "accepted" },
    });
    expect(attemptOutcome.lock?.state).toBe("held");
    attemptOutcome.lock?.release();
  });

  it("sends edits to one source one at a time, in the order they were made", async () => {
    const editRequestScope = {};
    const coordinator = new SpatialSkeletonEditRequestLockTable();
    const { adapter, commits } = makeAdapter({ editRequestScope });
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
    const firstOutcome = await first.attemptOutcome;
    await flush();
    expect(commits).toHaveLength(1);

    firstOutcome.lock?.release();
    await flush();
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "first",
      "second",
    ]);
    commits[1]!.resolve({ authority: "second" });
    const secondOutcome = await second.attemptOutcome;
    await flush();
    expect(commits).toHaveLength(2);

    secondOutcome.lock?.release();
    await flush();
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "first",
      "second",
      "third",
    ]);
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

  it("keeps the source locked after a save whose outcome is unknown", async () => {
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
    const attemptOutcome = await unknown.attemptOutcome;

    expect(attemptOutcome.outcome.status).toBe("indeterminate");
    expect(unknown.cancelBeforeCommit("reload required")).toBe("too-late");
    const blocked = scheduler.schedule(
      "execute",
      attemptRequest({ name: "blocked" }),
    );
    await flush();
    expect(commits).toHaveLength(1);

    attemptOutcome.lock?.release();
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
    const firstOutcome = await first.attemptOutcome;

    const queuedIntent = scheduler.schedule(
      "execute",
      attemptRequest({ name: "later-intent" }),
    );
    const compound = scheduler.runWithLock(
      firstOutcome.lock!,
      "execute",
      attemptRequest({ name: "reroot" }),
    );
    await flush();
    expect(commits.map(({ editRequest }) => editRequest.name)).toEqual([
      "split",
      "reroot",
    ]);

    commits[1]!.resolve({ authority: "reroot" });
    const compoundOutcome = await compound.attemptOutcome;
    expect(compoundOutcome.lock).toBe(firstOutcome.lock);
    compoundOutcome.lock?.release();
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
      onLockAcquired: () => undefined,
    });
    const later = scheduler.schedule(
      "execute",
      attemptRequest({ name: "later" }),
    );
    await flush();

    expect(queued.cancelBeforeCommit("reload required")).toBe("canceled");
    await expect(queued.attemptOutcome).resolves.toEqual(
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
    const runningOutcome = await running.attemptOutcome;

    runningOutcome.lock?.release();
    expect(queued.cancelBeforeCommit("reload required")).toBe("canceled");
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
    const waiting = scheduler.schedule("execute", {
      materializeEditRequest,
      onLockAcquired: () => undefined,
    });
    await flush();
    expect(materializeEditRequest).not.toHaveBeenCalled();

    authoritativeId = 29;
    commits[0]!.resolve({ authority: "running" });
    (await running.attemptOutcome).lock?.release();
    await flush();
    expect(commits[1]!.editRequest.name).toBe("waiting:29");
    commits[1]!.resolve({ authority: "waiting" });
    (await waiting.attemptOutcome).lock?.release();
  });

  it("an edit that cannot be built keeps later edits waiting until the queue releases the source", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    const error = new Error("identity is no longer resolvable");
    let acquiredLock: SpatialSkeletonEditRequestLock | undefined;
    const attempt = scheduler.schedule("execute", {
      onLockAcquired: (lock) => {
        acquiredLock = lock;
      },
      materializeEditRequest: () => {
        throw error;
      },
    });

    const attemptOutcome = await attempt.attemptOutcome;
    expect(attemptOutcome.outcome.status).toBe("not-started");
    expect(attemptOutcome.lock).toBe(acquiredLock);
    expect(acquiredLock?.state).toBe("held");

    const blocked = scheduler.schedule(
      "execute",
      attemptRequest({ name: "blocked" }),
    );
    await flush();
    expect(commits).toEqual([]);
    acquiredLock?.release();
    await flush();
    expect(commits[0]!.editRequest.name).toBe("blocked");
    commits[0]!.resolve({ authority: "saved" });
    (await blocked.attemptOutcome).lock?.release();
  });

  it("an edit canceled just before sending is not sent and keeps the source locked", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    let acquiredLock: SpatialSkeletonEditRequestLock | undefined;
    const attempt = scheduler.schedule("execute", {
      onLockAcquired: (lock) => {
        acquiredLock = lock;
      },
      materializeEditRequest: () => ({ name: "re-entrant" }),
      onCommitStarting: () => {
        expect(attempt.cancelBeforeCommit("Reload-required observer")).toBe(
          "canceled",
        );
      },
    });

    const attemptOutcome = await attempt.attemptOutcome;
    expect(attemptOutcome.outcome.status).toBe("not-started");
    expect(attemptOutcome.lock).toBe(acquiredLock);
    expect(acquiredLock?.state).toBe("held");
    expect(commits).toEqual([]);
    acquiredLock?.release();
  });

  it("closing stops edits that have not been sent and refuses new ones", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    let acquiredLock: SpatialSkeletonEditRequestLock | undefined;
    let resolveMaterialization!: (editRequest: EditRequest) => void;
    const materialization = new Promise<EditRequest>((resolve) => {
      resolveMaterialization = resolve;
    });
    const attempt = scheduler.schedule("execute", {
      onLockAcquired: (lock) => {
        acquiredLock = lock;
      },
      materializeEditRequest: () => materialization,
    });
    await flush();

    scheduler.dispose();
    resolveMaterialization({ name: "too-late" });
    const attemptOutcome = await attempt.attemptOutcome;
    expect(attemptOutcome.outcome.status).toBe("not-started");
    expect(attemptOutcome.lock).toBe(acquiredLock);
    expect(acquiredLock?.state).toBe("held");
    expect(commits).toEqual([]);
    expect(() =>
      scheduler.schedule("execute", attemptRequest({ name: "late" })),
    ).toThrow(SpatialSkeletonRequestSchedulerDisposedError);
    acquiredLock?.release();
  });

  it("closing does not interrupt a save that was already sent", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    const running = scheduler.schedule(
      "execute",
      attemptRequest({ name: "running" }),
    );
    await flush();
    expect(commits).toHaveLength(1);

    scheduler.dispose();
    commits[0]!.resolve({ authority: "late" });
    const attemptOutcome = await running.attemptOutcome;
    expect(attemptOutcome.outcome.status).toBe("committed");
    expect(attemptOutcome.lock?.state).toBe("held");
    attemptOutcome.lock?.release();
  });

  it("refuses a follow-up step on another source's lock", async () => {
    const coordinator = new SpatialSkeletonEditRequestLockTable();
    const { adapter } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({
      adapter,
      coordinator,
    });

    const foreignLock = await coordinator.acquire({ editRequestScope: {} });
    expect(() =>
      scheduler.runWithLock(
        foreignLock,
        "execute",
        attemptRequest({ name: "foreign" }),
      ),
    ).toThrow("another edit request scope");
    foreignLock.release();
  });

  it("refuses a follow-up step once its lock is kept", async () => {
    const { adapter, commits } = makeAdapter();
    const scheduler = new SpatialSkeletonRequestScheduler({
      adapter,
      coordinator: new SpatialSkeletonEditRequestLockTable(),
    });

    const first = scheduler.schedule(
      "execute",
      attemptRequest({ name: "first" }),
    );
    await flush();
    commits[0]!.resolve({ authority: "first" });
    const lock = (await first.attemptOutcome).lock!;
    lock.keepLocked();
    expect(() =>
      scheduler.runWithLock(
        lock,
        "execute",
        attemptRequest({ name: "retained" }),
      ),
    ).toThrow("held plan lock");
    lock.release();
  });

  it("treats a save whose failure cannot be classified as possibly saved", async () => {
    const saveError = new Error("edit request failed");
    const classificationError = new Error("classifier failed");
    const { adapter, commits } = makeAdapter({
      classifyFailure: () => {
        throw classificationError;
      },
    });
    const scheduler = new SpatialSkeletonRequestScheduler({ adapter });
    const attempt = scheduler.schedule(
      "execute",
      attemptRequest({ name: "move" }),
    );
    await flush();
    commits[0]!.reject(saveError);
    const attemptOutcome = await attempt.attemptOutcome;
    expect(attemptOutcome.outcome).toEqual({
      status: "indeterminate",
      error: saveError,
      classificationError,
    });
    attemptOutcome.lock?.release();
  });
});
