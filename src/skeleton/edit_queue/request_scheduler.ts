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
 * @file Sends each edit request attempt to its adapter under a lock on its
 * edit request scope. Each scope grants its lock to one intent at a time, in
 * FIFO order.
 */

import type {
  SpatialSkeletonCommittedEditRequestAttempt,
  SpatialSkeletonEditRequestAdapter,
  SpatialSkeletonEditRequestAttempt,
  SpatialSkeletonEditRequestContext,
  SpatialSkeletonEditRequestFailureDisposition,
} from "#src/skeleton/edit_queue/api.js";
import type { SpatialSkeletonIntentKind } from "#src/skeleton/edit_queue/types.js";

interface SpatialSkeletonFailedEditRequestOutcome {
  readonly status: SpatialSkeletonEditRequestFailureDisposition;
  readonly error: unknown;
  /** Present when the adapter itself failed to classify the edit request. */
  readonly classificationError?: unknown;
}

/** A rejected request left the authority unchanged. An indeterminate one may have changed it. */
export type SpatialSkeletonEditRequestOutcome<
  TResult,
  TEditRequest = unknown,
> =
  | ({
      readonly status: "committed";
    } & SpatialSkeletonCommittedEditRequestAttempt<TEditRequest, TResult>)
  | SpatialSkeletonFailedEditRequestOutcome;

/** A failure that the adapter cannot classify counts as indeterminate. */
export async function commitSpatialSkeletonEditRequest<TEditRequest, TResult>(
  adapter: SpatialSkeletonEditRequestAdapter<TEditRequest, TResult>,
  editRequest: TEditRequest,
  context: SpatialSkeletonEditRequestContext,
): Promise<SpatialSkeletonEditRequestOutcome<TResult, TEditRequest>> {
  try {
    return {
      status: "committed",
      editRequest,
      result: await adapter.commit(editRequest, context),
    };
  } catch (error) {
    try {
      return {
        status: adapter.classifyFailure(error, editRequest, context),
        error,
      };
    } catch (classificationError) {
      return {
        status: "indeterminate",
        error,
        classificationError,
      };
    }
  }
}

type SpatialSkeletonEditRequestLockState = "held" | "kept" | "released";

export interface SpatialSkeletonEditRequestLock {
  readonly editRequestScope: object;
  readonly state: SpatialSkeletonEditRequestLockState;
  /** Keeps the scope locked after the intent finishes, until `release` is called. */
  keepLocked(): boolean;
  release(): boolean;
}

interface SpatialSkeletonEditRequestLockRequest {
  readonly editRequestScope: object;
  readonly signal?: AbortSignal;
}

interface ScopeState {
  current?: SpatialSkeletonEditRequestLockImpl;
  readonly pending: PendingAcquisition[];
}

interface PendingAcquisition {
  readonly scopeState: ScopeState;
  readonly editRequestScope: object;
  readonly signal?: AbortSignal;
  resolve(lock: SpatialSkeletonEditRequestLockImpl): void;
  reject(error: unknown): void;
  removeAbortListener?: () => void;
}

function abortReason(signal: AbortSignal) {
  return (
    signal.reason ??
    new DOMException("The operation was aborted.", "AbortError")
  );
}

class SpatialSkeletonEditRequestLockImpl implements SpatialSkeletonEditRequestLock {
  private currentState: SpatialSkeletonEditRequestLockState = "held";

  constructor(
    private readonly coordinator: SpatialSkeletonEditRequestLockTable,
    readonly scopeState: ScopeState,
    readonly editRequestScope: object,
  ) {}

  get state() {
    return this.currentState;
  }

  keepLocked() {
    if (this.currentState !== "held") return false;
    this.currentState = "kept";
    return true;
  }

  release() {
    if (this.currentState === "released") return false;
    this.currentState = "released";
    this.coordinator.onLockReleased(this);
    return true;
  }
}

/** Later attempts of the same plan reuse its lock without waiting. */
export class SpatialSkeletonEditRequestLockTable {
  private readonly scopes = new WeakMap<object, ScopeState>();

  acquire(
    request: SpatialSkeletonEditRequestLockRequest,
  ): Promise<SpatialSkeletonEditRequestLock> {
    if (request.signal?.aborted) {
      return Promise.reject(abortReason(request.signal));
    }
    const scopeState = this.getScopeState(request.editRequestScope);
    return new Promise<SpatialSkeletonEditRequestLock>((resolve, reject) => {
      const pending: PendingAcquisition = {
        scopeState,
        editRequestScope: request.editRequestScope,
        signal: request.signal,
        resolve,
        reject,
      };
      this.installAbortListener(pending);
      scopeState.pending.push(pending);
      this.pump(scopeState);
    });
  }

  onLockReleased(lock: SpatialSkeletonEditRequestLockImpl) {
    if (lock.scopeState.current !== lock) return;
    lock.scopeState.current = undefined;
    this.pump(lock.scopeState);
  }

  private getScopeState(scope: object) {
    let state = this.scopes.get(scope);
    if (state === undefined) {
      state = { pending: [] };
      this.scopes.set(scope, state);
    }
    return state;
  }

  private installAbortListener(pending: PendingAcquisition) {
    const { signal } = pending;
    if (signal === undefined) return;
    const onAbort = () => {
      const index = pending.scopeState.pending.indexOf(pending);
      if (index === -1) return;
      pending.scopeState.pending.splice(index, 1);
      pending.reject(abortReason(signal));
      this.pump(pending.scopeState);
    };
    signal.addEventListener("abort", onAbort, { once: true });
    pending.removeAbortListener = () =>
      signal.removeEventListener("abort", onAbort);
  }

  private pump(scopeState: ScopeState) {
    if (scopeState.current !== undefined) return;
    while (scopeState.pending.length !== 0) {
      const pending = scopeState.pending.shift()!;
      pending.removeAbortListener?.();
      if (pending.signal?.aborted) {
        pending.reject(abortReason(pending.signal));
        continue;
      }
      const lock = new SpatialSkeletonEditRequestLockImpl(
        this,
        scopeState,
        pending.editRequestScope,
      );
      scopeState.current = lock;
      pending.resolve(lock);
      return;
    }
  }
}

const globalSpatialSkeletonEditRequestLockTable =
  new SpatialSkeletonEditRequestLockTable();

interface SpatialSkeletonScheduledRequest<
  TEditRequest,
> extends SpatialSkeletonEditRequestAttempt<TEditRequest> {
  readonly onLockAcquired: (lock: SpatialSkeletonEditRequestLock) => void;
  /** Runs just before `adapter.commit`. */
  readonly onCommitStarting?: () => void;
}

export type SpatialSkeletonEditRequestAttemptOutcome<
  TResult,
  TEditRequest = unknown,
> =
  | {
      readonly outcome: SpatialSkeletonEditRequestOutcome<
        TResult,
        TEditRequest
      >;
      /** Must be released once preview and history are done. */
      readonly lock: SpatialSkeletonEditRequestLock;
    }
  | {
      readonly outcome: SpatialSkeletonFailedEditRequestOutcome;
      readonly lock?: undefined;
    };

type SpatialSkeletonCancelBeforeCommitResult =
  | "canceled"
  | "already-canceled"
  | "too-late";

export interface SpatialSkeletonEditRequestAttemptSubmission<
  TResult,
  TEditRequest = unknown,
> {
  readonly attemptOutcome: Promise<
    SpatialSkeletonEditRequestAttemptOutcome<TResult, TEditRequest>
  >;
  /** Has no effect once the request is sent. */
  cancelBeforeCommit(reason: unknown): SpatialSkeletonCancelBeforeCommitResult;
}

interface SpatialSkeletonRequestSchedulerOptions<TEditRequest, TResult> {
  readonly adapter: SpatialSkeletonEditRequestAdapter<TEditRequest, TResult>;
  readonly coordinator?: SpatialSkeletonEditRequestLockTable;
}

export class SpatialSkeletonRequestSchedulerDisposedError extends Error {
  constructor() {
    super("The spatial skeleton edit request attempt scheduler is disposed.");
    this.name = "SpatialSkeletonRequestSchedulerDisposedError";
  }
}

class SpatialSkeletonEditRequestAttemptNotStartedError extends Error {
  constructor(readonly reason: unknown) {
    super("The spatial skeleton edit request attempt did not start.");
    this.name = "SpatialSkeletonEditRequestAttemptNotStartedError";
  }
}

class SpatialSkeletonEditRequestAttemptMaterializationError extends Error {
  constructor(readonly reason: unknown) {
    super(
      "The spatial skeleton edit request could not be materialized under its lock.",
      {
        cause: reason,
      },
    );
    this.name = "SpatialSkeletonEditRequestAttemptMaterializationError";
  }
}

function notStarted(reason: unknown): SpatialSkeletonFailedEditRequestOutcome {
  return {
    status: "not-started",
    error: new SpatialSkeletonEditRequestAttemptNotStartedError(reason),
  };
}

interface AttemptRecord {
  readonly controller: AbortController;
  phase: "waiting-for-lock" | "committing" | "settled";
}

export class SpatialSkeletonRequestScheduler<TEditRequest, TResult> {
  private readonly adapter: SpatialSkeletonEditRequestAdapter<
    TEditRequest,
    TResult
  >;
  private readonly coordinator: SpatialSkeletonEditRequestLockTable;
  private readonly editRequestScope: object;
  private readonly attempts = new Set<AttemptRecord>();
  private disposed = false;

  constructor(
    options: SpatialSkeletonRequestSchedulerOptions<TEditRequest, TResult>,
  ) {
    this.adapter = options.adapter;
    // Read once, so that every attempt of this scheduler shares one scope.
    this.editRequestScope = options.adapter.editRequestScope;
    this.coordinator =
      options.coordinator ?? globalSpatialSkeletonEditRequestLockTable;
  }

  schedule(
    kind: SpatialSkeletonIntentKind,
    request: SpatialSkeletonScheduledRequest<TEditRequest>,
  ): SpatialSkeletonEditRequestAttemptSubmission<TResult, TEditRequest> {
    return this.startAttempt(kind, request, undefined);
  }

  runWithLock(
    lock: SpatialSkeletonEditRequestLock,
    kind: SpatialSkeletonIntentKind,
    request: SpatialSkeletonScheduledRequest<TEditRequest>,
  ): SpatialSkeletonEditRequestAttemptSubmission<TResult, TEditRequest> {
    if (lock.editRequestScope !== this.editRequestScope) {
      throw new Error(
        "An edit request attempt cannot reuse a lock from another edit request scope.",
      );
    }
    if (lock.state !== "held") {
      throw new Error(
        "A compound edit request attempt requires its held plan lock.",
      );
    }
    return this.startAttempt(kind, request, lock);
  }

  dispose() {
    if (this.disposed) return false;
    this.disposed = true;
    const error = new SpatialSkeletonRequestSchedulerDisposedError();
    for (const attempt of this.attempts) {
      // A request that was sent must report the authority's result, not an abort.
      if (attempt.phase === "waiting-for-lock") {
        attempt.controller.abort(error);
      }
    }
    return true;
  }

  private startAttempt(
    kind: SpatialSkeletonIntentKind,
    request: SpatialSkeletonScheduledRequest<TEditRequest>,
    heldLock: SpatialSkeletonEditRequestLock | undefined,
  ): SpatialSkeletonEditRequestAttemptSubmission<TResult, TEditRequest> {
    if (this.disposed) {
      throw new SpatialSkeletonRequestSchedulerDisposedError();
    }
    const record: AttemptRecord = {
      controller: new AbortController(),
      phase: "waiting-for-lock",
    };
    this.attempts.add(record);
    const attemptOutcome = this.runAttempt(record, kind, request, heldLock);
    const cleanup = () => {
      record.phase = "settled";
      this.attempts.delete(record);
    };
    void attemptOutcome.then(cleanup, cleanup);
    return Object.freeze({
      attemptOutcome,
      cancelBeforeCommit: (reason: unknown) => {
        if (record.controller.signal.aborted) return "already-canceled";
        if (record.phase !== "waiting-for-lock") return "too-late";
        record.controller.abort(reason);
        return "canceled";
      },
    });
  }

  private async runAttempt(
    record: AttemptRecord,
    kind: SpatialSkeletonIntentKind,
    request: SpatialSkeletonScheduledRequest<TEditRequest>,
    heldLock: SpatialSkeletonEditRequestLock | undefined,
  ): Promise<SpatialSkeletonEditRequestAttemptOutcome<TResult, TEditRequest>> {
    const { signal } = record.controller;
    let lock: SpatialSkeletonEditRequestLock;
    try {
      lock = await (heldLock ??
        this.coordinator.acquire({
          editRequestScope: this.editRequestScope,
          signal,
        }));
    } catch (error) {
      return { outcome: notStarted(error) };
    }

    // Cancellation can arrive between the lock grant and this continuation.
    if (signal.aborted) {
      if (heldLock === undefined) {
        lock.release();
        return { outcome: notStarted(signal.reason) };
      }
      return { outcome: notStarted(signal.reason), lock };
    }

    request.onLockAcquired(lock);

    const context: SpatialSkeletonEditRequestContext = { kind };
    let editRequest: TEditRequest;
    try {
      editRequest = await request.materializeEditRequest(context);
    } catch (error) {
      return {
        outcome: {
          status: "not-started",
          error: new SpatialSkeletonEditRequestAttemptMaterializationError(
            error,
          ),
        },
        lock,
      };
    }

    // The materializer may be asynchronous, so check cancellation again.
    if (signal.aborted) {
      return { outcome: notStarted(signal.reason), lock };
    }
    try {
      request.onCommitStarting?.();
    } catch (error) {
      return { outcome: notStarted(error), lock };
    }
    // `onCommitStarting` may cancel the attempt synchronously.
    if (signal.aborted) {
      return { outcome: notStarted(signal.reason), lock };
    }
    record.phase = "committing";

    // The scheduler never changes the lock once the request is sent.
    return {
      outcome: await commitSpatialSkeletonEditRequest(
        this.adapter,
        editRequest,
        context,
      ),
      lock,
    };
  }
}
