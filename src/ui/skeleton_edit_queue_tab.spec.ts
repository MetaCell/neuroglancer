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

import { afterEach, describe, expect, it, vi } from "vitest";

import { CredentialsProvider } from "#src/credentials_provider/index.js";
import {
  CatmaidClient,
  type CatmaidToken,
} from "#src/datasource/catmaid/api.js";
import { CatmaidSpatialSkeletonEditCommands } from "#src/datasource/catmaid/spatial_skeleton_edit/command_factories.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import {
  ensureSpatialSkeletonEditQueue,
  SpatialSkeletonEditSession,
} from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type { EditableSkeletonSource } from "#src/skeleton/edit_queue/api.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import { StatusMessage } from "#src/status.js";
import {
  SpatialSkeletonAuthorityNotificationController,
  SpatialSkeletonEditQueueTab,
} from "#src/ui/skeleton_edit_queue_tab.js";

let lastProjectId = 0;

function makeCatmaidSession() {
  const session = new SpatialSkeletonEditSession(new CompleteSkeletonStore());
  const credentialsProvider =
    new (class extends CredentialsProvider<CatmaidToken> {
      get = async () => ({
        generation: 1,
        credentials: { token: "token", kind: "personal" as const },
      });
    })();
  // CATMAID sends the edits of one project one at a time, so each session gets its own project.
  const client = new CatmaidClient(
    "https://catmaid.example",
    ++lastProjectId,
    credentialsProvider,
  );
  const commands = new CatmaidSpatialSkeletonEditCommands({
    getClient: () => client,
  });
  const source = {
    editPlannerProvider: commands.editPlannerProvider,
  } as unknown as EditableSkeletonSource;
  ensureSpatialSkeletonEditQueue(
    { spatialSkeletonEditSession: session },
    source,
  );
  return { session, commands };
}

function makeCatmaidFetch(
  respond: (form: URLSearchParams) => unknown | Promise<unknown>,
) {
  vi.stubGlobal("fetch", async (_input: string, init: RequestInit) => {
    const answer = await respond(init.body as URLSearchParams);
    return answer instanceof Response ? answer : Response.json(answer);
  });
}

function makeConflict(providerMessage: string) {
  return new Response(JSON.stringify({ error: providerMessage }), {
    status: 409,
    statusText: "Conflict",
    headers: { "Content-Type": "application/json" },
  });
}

function makeNode(nodeId: bigint, position: number[]): SkeletonNode {
  return { nodeId, segmentId: 23n, position };
}

function moveNode(
  catmaid: ReturnType<typeof makeCatmaidSession>,
  node: SkeletonNode,
  nextPositionInModelSpace: number[],
) {
  const { session, commands } = catmaid;
  return session.executeEdit(
    commands.moveNodesCommand.createCommand({ node, nextPositionInModelSpace }),
    {
      segments: [
        {
          segmentId: 23n,
          skeleton: session.store.getSnapshot(23n)!,
          generation: session.store.getSegmentGeneration(23n),
        },
      ],
    },
  );
}

function mockErrorMessages() {
  return vi
    .spyOn(StatusMessage, "showErrorMessage")
    .mockReturnValue({ dispose: vi.fn() } as unknown as StatusMessage);
}

async function flushMicrotasks() {
  for (let index = 0; index < 20; ++index) await Promise.resolve();
}

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("skeleton edit Queue tab", () => {
  it("says the queue is up to date when no edit is pending", () => {
    const { session } = makeCatmaidSession();
    const tab = new SpatialSkeletonEditQueueTab(session);
    expect(tab.element.textContent).toContain("Up to date");
    expect(tab.element.textContent).toContain(
      "There are no pending skeleton edits.",
    );
    tab.dispose();
    session.dispose();
  });

  it("asks for a reload, with a Reload page button, once the connection drops while an edit saves", async () => {
    mockErrorMessages();
    makeCatmaidFetch(() => {
      throw new TypeError("Failed to fetch");
    });
    const catmaid = makeCatmaidSession();
    const { session } = catmaid;
    const node = makeNode(1n, [1, 2, 3]);
    session.store.replaceSegmentNodes([[23n, [node]]]);
    const tab = new SpatialSkeletonEditQueueTab(session);

    await moveNode(catmaid, node, [4, 5, 6]).outcome;

    const alert = tab.element.querySelector<HTMLElement>('[role="alert"]')!;
    expect(alert.hidden).toBe(false);
    expect(alert.textContent).toContain(
      "Reload the page before making more skeleton edits.",
    );
    expect(alert.querySelector("button")!.textContent).toBe("Reload page");
    expect(tab.element.textContent).toContain("Reload required");
    tab.dispose();
    session.dispose();
  });

  it("an Undo row reads 'Undo <edit>' with its status", async () => {
    let requests = 0;
    makeCatmaidFetch(() => (++requests === 1 ? {} : new Promise(() => {})));
    const catmaid = makeCatmaidSession();
    const { session } = catmaid;
    const node = makeNode(1n, [1, 2, 3]);
    session.store.replaceSegmentNodes([[23n, [node]]]);
    const tab = new SpatialSkeletonEditQueueTab(session);
    await moveNode(catmaid, node, [4, 5, 6]).outcome;

    await session.undoLatestEdit();
    await flushMicrotasks();

    expect(tab.element.textContent).toContain("1 edit pending");
    expect(tab.element.textContent).toContain("Undo move node");
    expect(tab.element.textContent).toContain("Saving");
    tab.dispose();
    session.dispose();
  });

  it("an edit waiting for an earlier save shows Queued and never warns that saving is slow", async () => {
    vi.useFakeTimers();
    const showErrorMessage = mockErrorMessages();
    makeCatmaidFetch(() => new Promise(() => {}));
    const catmaid = makeCatmaidSession();
    const { session } = catmaid;
    const first = makeNode(2n, [2, 2, 2]);
    const second = makeNode(3n, [3, 3, 3]);
    session.store.replaceSegmentNodes([[23n, [first, second]]]);
    const notifications = new SpatialSkeletonAuthorityNotificationController(
      session,
    );
    const tab = new SpatialSkeletonEditQueueTab(session);

    await moveNode(catmaid, first, [20, 20, 20]);
    await moveNode(catmaid, second, [30, 30, 30]);
    await flushMicrotasks();
    vi.advanceTimersByTime(60_000);

    expect(tab.element.textContent).toContain("Queued");
    expect(showErrorMessage).toHaveBeenCalledOnce();
    tab.dispose();
    notifications.dispose();
    session.dispose();
  });
});

describe("skeleton edit notifications with the CATMAID planner", () => {
  it("warns after 30 seconds that the server has not answered, but keeps the edit and its preview", async () => {
    vi.useFakeTimers();
    const showErrorMessage = mockErrorMessages();
    makeCatmaidFetch(() => new Promise(() => {}));
    const catmaid = makeCatmaidSession();
    const { session } = catmaid;
    const node = makeNode(1n, [1, 2, 3]);
    session.store.replaceSegmentNodes([[23n, [node]]]);
    const notifications = new SpatialSkeletonAuthorityNotificationController(
      session,
    );

    await moveNode(catmaid, node, [4, 5, 6]);
    await flushMicrotasks();
    vi.advanceTimersByTime(29_000);
    expect(showErrorMessage).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1_000);

    expect(showErrorMessage).toHaveBeenCalledWith(
      "CATMAID has not confirmed the optimistic skeleton edit yet. The server edit request lane is stalled, but you may continue previewing independent edits while the request remains in order.",
    );
    expect(session.hasUnconfirmedEdits()).toBe(true);
    expect(session.store.getNode(1n)?.position).toEqual([4, 5, 6]);
    notifications.dispose();
    session.dispose();
  });

  it("recent activity lists a rejected edit and every later edit it canceled", async () => {
    const showErrorMessage = mockErrorMessages();
    const firstAnswer = Promise.withResolvers<Response>();
    makeCatmaidFetch((form) =>
      form.get("t[0][0]") === "2" ? firstAnswer.promise : {},
    );
    const catmaid = makeCatmaidSession();
    const { session } = catmaid;
    const first = makeNode(2n, [2, 2, 2]);
    const second = makeNode(3n, [3, 3, 3]);
    session.store.replaceSegmentNodes([[23n, [first, second]]]);
    const notifications = new SpatialSkeletonAuthorityNotificationController(
      session,
    );
    const tab = new SpatialSkeletonEditQueueTab(session);

    await moveNode(catmaid, first, [20, 20, 20]);
    const secondMove = moveNode(catmaid, second, [30, 30, 30]);
    await secondMove;
    firstAnswer.resolve(makeConflict("Node is locked."));
    await secondMove.outcome;
    await flushMicrotasks();

    const activityRows = Array.from(
      tab.element.querySelectorAll(".neuroglancer-skeleton-queue-activity-row"),
      (row) => row.textContent,
    );
    expect(activityRows).toEqual([
      expect.stringMatching(/^Move node.*earlier edit.*Not saved$/),
      "Move nodeRequest failed with HTTP 409 (Conflict). Node is locked. 1 later queued edit was also canceled.Not saved",
    ]);
    expect(showErrorMessage).toHaveBeenCalledOnce();
    expect(showErrorMessage).toHaveBeenCalledWith(
      "CATMAID rejected node movement. The optimistic preview was removed. Request failed with HTTP 409 (Conflict). Node is locked. 1 later queued edit was also canceled.",
    );
    tab.dispose();
    notifications.dispose();
    session.dispose();
  });

  it("restores the node and shows the provider's instructions when a queued move is rejected", async () => {
    const showErrorMessage = mockErrorMessages();
    const answer = Promise.withResolvers<Response>();
    makeCatmaidFetch(() => answer.promise);
    const catmaid = makeCatmaidSession();
    const { session } = catmaid;
    const node = makeNode(1n, [1, 2, 3]);
    session.store.replaceSegmentNodes([[23n, [node]]]);
    const notifications = new SpatialSkeletonAuthorityNotificationController(
      session,
    );
    const instructions =
      "This skeleton is linked to a task. Relink the task before editing.";

    const move = moveNode(catmaid, node, [4, 5, 6]);
    await move;
    expect(session.store.getNode(1n)?.position).toEqual([4, 5, 6]);
    answer.resolve(makeConflict(instructions));
    await move.outcome;
    await flushMicrotasks();

    expect(session.store.getNode(1n)?.position).toEqual([1, 2, 3]);
    expect(session.canUndoEdit()).toBe(false);
    expect(showErrorMessage).toHaveBeenCalledWith(
      expect.stringContaining(instructions),
    );
    notifications.dispose();
    session.dispose();
  });
});
