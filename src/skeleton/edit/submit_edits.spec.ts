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
import { SkeletonEdgeDirection } from "#src/skeleton/api.js";
import { SpatialSkeletonEditSession } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import {
  executeSpatialSkeletonAddNode,
  executeSpatialSkeletonDeleteNode,
  executeSpatialSkeletonMerge,
  executeSpatialSkeletonMoveNode,
  executeSpatialSkeletonReroot,
  executeSpatialSkeletonSplit,
  showSpatialSkeletonActionError,
} from "#src/skeleton/edit/submit_edits.js";
import { SpatialSkeletonActions } from "#src/skeleton/edit_queue/edit_commands.js";
import { SpatialSkeletonEditConflictError } from "#src/skeleton/edit_queue/edit_errors.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import { StatusMessage } from "#src/status.js";

let lastProjectId = 0;

// CATMAID sends the edits of one project one at a time, so each source gets its own project.
function makeEditableSkeletonSource() {
  const credentialsProvider =
    new (class extends CredentialsProvider<CatmaidToken> {
      get = async () => ({
        generation: 1,
        credentials: { token: "token", kind: "personal" as const },
      });
    })();
  const client = new CatmaidClient(
    "https://catmaid.example",
    ++lastProjectId,
    credentialsProvider,
  );
  const commands = new CatmaidSpatialSkeletonEditCommands({
    getClient: () => client,
  });
  return {
    editPlannerProvider: commands.editPlannerProvider,
    addNodesCommand: commands.addNodesCommand,
    moveNodesCommand: commands.moveNodesCommand,
    deleteNodesCommand: commands.deleteNodesCommand,
    splitSkeletonsCommand: commands.splitSkeletonsCommand,
    mergeSkeletonsCommand: commands.mergeSkeletonsCommand,
    edgeDirection: SkeletonEdgeDirection.CHILD_TO_PARENT,
    getSkeletonManifest: async () => ({ fragmentKeys: [] }),
    getSkeletonFragment: async () => ({ nodes: [], edges: [] }),
  };
}

function makeCatmaidFetch(respond: () => unknown | Promise<unknown>) {
  vi.stubGlobal("fetch", async () => Response.json(await respond()));
}

function makeLayer(skeletonLayer: object | undefined) {
  const session = new SpatialSkeletonEditSession(new CompleteSkeletonStore());
  const layer = {
    spatialSkeletonEditSession: session,
    getSpatiallyIndexedSkeletonLayer: () => skeletonLayer as any,
  };
  return { layer, session };
}

function makeEditableLayer(nodes: readonly SkeletonNode[]) {
  const source = makeEditableSkeletonSource();
  const { layer, session } = makeLayer({
    editableSource: source,
    fragmentSource: source,
  });
  const segmentIds = new Set(nodes.map((node) => node.segmentId));
  session.store.replaceSegmentNodes(
    [...segmentIds].map((segmentId) => [
      segmentId,
      nodes.filter((node) => node.segmentId === segmentId),
    ]),
  );
  return { layer, session };
}

function mockStatusMessages() {
  const dispose = vi.fn();
  const showMessage = vi
    .spyOn(StatusMessage, "showMessage")
    .mockReturnValue({ dispose } as unknown as StatusMessage);
  const showTemporaryMessage = vi
    .spyOn(StatusMessage, "showTemporaryMessage")
    .mockReturnValue({ dispose() {} } as unknown as StatusMessage);
  const showErrorMessage = vi
    .spyOn(StatusMessage, "showErrorMessage")
    .mockReturnValue({ dispose() {} } as unknown as StatusMessage);
  return { dispose, showMessage, showTemporaryMessage, showErrorMessage };
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("skeleton edit commands", () => {
  it.each([
    [
      "the source has no factory for the action",
      (source: ReturnType<typeof makeEditableSkeletonSource>) => ({
        editableSource: { ...source, moveNodesCommand: undefined },
      }),
    ],
    [
      "the source is read-only",
      (source: ReturnType<typeof makeEditableSkeletonSource>) => ({
        fragmentSource: source,
      }),
    ],
    ["no skeleton source is loaded", () => undefined],
  ])(
    "refuses an edit the active source cannot perform when %s, without queuing it",
    async (_name, makeSkeletonLayer) => {
      const source = makeEditableSkeletonSource();
      const createCommand = vi.spyOn(source.moveNodesCommand, "createCommand");
      const { layer, session } = makeLayer(makeSkeletonLayer(source));
      const ensureEditQueue = vi.spyOn(session, "ensureEditQueue");

      await expect(executeSpatialSkeletonMoveNode(layer, {})).rejects.toThrow(
        "The active skeleton source does not support node movement.",
      );
      expect(createCommand).not.toHaveBeenCalled();
      expect(ensureEditQueue).not.toHaveBeenCalled();
    },
  );

  it.each([
    [
      "an add",
      (layer: any) =>
        executeSpatialSkeletonAddNode(layer, {
          skeletonId: 23n,
          parentNodeId: 17n,
          positionInModelSpace: [4, 5, 6],
        }),
      "Creating node...",
    ],
    [
      "a delete",
      (layer: any) =>
        executeSpatialSkeletonDeleteNode(layer, {
          nodeId: 18n,
          segmentId: 23n,
          parentNodeId: 17n,
          position: [2, 2, 2],
        }),
      "Deleting node...",
    ],
    [
      "a split",
      (layer: any) =>
        executeSpatialSkeletonSplit(layer, {
          nodeId: 18n,
          segmentId: 23n,
          parentNodeId: 17n,
          position: [2, 2, 2],
        }),
      "Splitting skeleton...",
    ],
    [
      "a merge",
      (layer: any) =>
        executeSpatialSkeletonMerge(
          layer,
          { nodeId: 17n, segmentId: 23n },
          { nodeId: 29n, segmentId: 31n },
        ),
      "Merging skeletons...",
    ],
  ] as const)(
    "%s shows its pending message while it is submitted",
    async (_name, execute, pendingMessage) => {
      const { showMessage } = mockStatusMessages();
      makeCatmaidFetch(() => new Promise(() => {}));
      const { layer, session } = makeEditableLayer([
        { nodeId: 17n, segmentId: 23n, position: [1, 1, 1] },
        { nodeId: 18n, segmentId: 23n, parentNodeId: 17n, position: [2, 2, 2] },
        { nodeId: 29n, segmentId: 31n, position: [3, 3, 3] },
      ]);

      await execute(layer);

      expect(showMessage).toHaveBeenCalledWith(pendingMessage);
      session.dispose();
    },
  );

  it("removes the pending message once the edit is previewed, and still reports when it is saved", async () => {
    const save = Promise.withResolvers<unknown>();
    makeCatmaidFetch(() => save.promise);
    const { dispose } = mockStatusMessages();
    const { layer, session } = makeEditableLayer([
      { nodeId: 17n, segmentId: 23n, position: [1, 1, 1] },
      { nodeId: 18n, segmentId: 23n, parentNodeId: 17n, position: [2, 2, 2] },
    ]);

    const execution = executeSpatialSkeletonSplit(layer, {
      nodeId: 18n,
      segmentId: 23n,
      parentNodeId: 17n,
      position: [2, 2, 2],
    });
    const saved = vi.fn();
    void execution.outcome.then(saved);
    expect(dispose).not.toHaveBeenCalled();

    await execution;
    expect(dispose).toHaveBeenCalledOnce();
    expect(saved).not.toHaveBeenCalled();

    save.resolve({ existing_skeleton_id: 23, new_skeleton_id: 41 });
    await expect(execution.outcome).resolves.toMatchObject({
      status: "committed",
    });
    session.dispose();
  });

  it("rerooting the root node is refused and says it is already root", async () => {
    const { layer, session } = makeLayer(undefined);
    const executeEdit = vi.spyOn(session, "executeEdit");

    await expect(
      executeSpatialSkeletonReroot(layer, {
        nodeId: 17n,
        segmentId: 23n,
        position: [1, 2, 3],
      }),
    ).rejects.toThrow("Node 17 is already root.");
    expect(executeEdit).not.toHaveBeenCalled();
  });
});

describe("skeleton edit failure messages", () => {
  it.each([
    [
      "an error with a cause",
      new Error("edit failed", { cause: new Error("provider unavailable") }),
      "Failed to delete node: edit failed: provider unavailable",
    ],
    [
      "a value that cannot be converted to a string",
      Object.create(null),
      "Failed to delete node: Unknown error",
    ],
  ] as const)("shows %s as a temporary message", (_name, error, message) => {
    const { showTemporaryMessage, showErrorMessage } = mockStatusMessages();
    showSpatialSkeletonActionError(SpatialSkeletonActions.deleteNodes, error);
    expect(showTemporaryMessage).toHaveBeenCalledWith(message);
    expect(showErrorMessage).not.toHaveBeenCalled();
  });

  it("tells the user to reload the page after an outdated-state conflict", () => {
    const { showErrorMessage } = mockStatusMessages();
    showSpatialSkeletonActionError(
      SpatialSkeletonActions.deleteNodes,
      new SpatialSkeletonEditConflictError(),
    );
    expect(showErrorMessage).toHaveBeenCalledWith(
      "Failed to delete node due to outdated state. Reload the page to sync.",
    );
  });

  it("names Undo in the message of a failed Undo", () => {
    const { showTemporaryMessage } = mockStatusMessages();
    showSpatialSkeletonActionError("undo", new Error("refused"));
    expect(showTemporaryMessage).toHaveBeenCalledWith(
      "Failed to undo: refused",
    );
  });
});
