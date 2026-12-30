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
import type { VisibleSegmentsState } from "#src/segmentation_display_state/base.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import { SkeletonEdgeDirection } from "#src/skeleton/api.js";
import { createSpatialSkeletonQueueInputPreparation } from "#src/skeleton/edit/queue_input_preparation.js";
import {
  ensureSpatialSkeletonEditQueue,
  type SpatialSkeletonLayerContext,
  SpatialSkeletonEditSession,
} from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type { EditableSkeletonSource } from "#src/skeleton/edit_queue/api.js";
import type { SpatialSkeletonEditCommand } from "#src/skeleton/edit_queue/edit_commands.js";
import type { SpatialSkeletonResolvedPreviewUiHints } from "#src/skeleton/edit_queue/preview_ui_hints.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { WatchableValue } from "#src/trackable_value.js";
import { Uint64Set } from "#src/uint64_set.js";

let lastProjectId = 0;

// CATMAID sends the edits of one project one at a time, so each session gets its own project.
function makeClient(projectId: number) {
  const credentialsProvider =
    new (class extends CredentialsProvider<CatmaidToken> {
      get = async () => ({
        generation: 1,
        credentials: { token: "token", kind: "personal" as const },
      });
    })();
  return new CatmaidClient(
    "https://catmaid.example",
    projectId,
    credentialsProvider,
  );
}

function makeCatmaidSession(
  layerHints: Omit<
    SpatialSkeletonLayerContext,
    "spatialSkeletonEditSession"
  > = {},
) {
  const session = new SpatialSkeletonEditSession(new CompleteSkeletonStore());
  const client = makeClient(++lastProjectId);
  const commands = new CatmaidSpatialSkeletonEditCommands({
    getClient: () => client,
  });
  const source = {
    readonly: false,
    editPlannerProvider: commands.editPlannerProvider,
  } as unknown as EditableSkeletonSource;
  ensureSpatialSkeletonEditQueue(
    { spatialSkeletonEditSession: session, ...layerHints },
    source,
  );
  return { session, commands };
}

interface CatmaidRequest {
  readonly endpoint: string;
  readonly form: URLSearchParams;
}

function makeCatmaidFetch(
  respond: (request: CatmaidRequest) => unknown | Promise<unknown>,
) {
  const requests: CatmaidRequest[] = [];
  vi.stubGlobal("fetch", async (input: string, init: RequestInit) => {
    const request = {
      endpoint: new URL(input).pathname.replace(/^\/\d+\//, ""),
      form: init.body as URLSearchParams,
    };
    requests.push(request);
    const answer = await respond(request);
    return answer instanceof Response ? answer : Response.json(answer);
  });
  return requests;
}

function makeSkeletonLayer(
  getSkeleton: (
    segmentId: bigint,
    signal: AbortSignal,
  ) => Promise<SkeletonNode[]>,
) {
  return {
    fragmentSource: {
      edgeDirection: SkeletonEdgeDirection.CHILD_TO_PARENT,
      getSkeletonManifest: async () => ({ fragmentKeys: ["skeleton"] }),
      getSkeletonFragment: async (
        segmentId: bigint,
        _fragmentKey: string,
        signal: AbortSignal,
      ) => ({ nodes: await getSkeleton(segmentId, signal), edges: [] }),
    },
  } as unknown as SpatiallyIndexedSkeletonLayer;
}

function prepareInputs(
  session: SpatialSkeletonEditSession,
  skeletonLayer: SpatiallyIndexedSkeletonLayer,
  command: SpatialSkeletonEditCommand,
) {
  return createSpatialSkeletonQueueInputPreparation(
    {
      spatialSkeletonEditSession: session,
      getSpatiallyIndexedSkeletonLayer: () => skeletonLayer,
    },
    command,
  );
}

function queueInputOf(
  session: SpatialSkeletonEditSession,
  segmentIds: readonly bigint[],
) {
  return {
    segments: segmentIds.map((segmentId) => ({
      segmentId,
      skeleton: session.store.getSnapshot(segmentId)!,
      generation: session.store.getSegmentGeneration(segmentId),
    })),
  };
}

function parentsOf(session: SpatialSkeletonEditSession, segmentId: bigint) {
  return new Map(
    session.store
      .getSegmentNodes(segmentId)!
      .map(({ nodeId, parentNodeId }) => [nodeId, parentNodeId]),
  );
}

async function flushMicrotasks() {
  for (let index = 0; index < 20; ++index) await Promise.resolve();
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("skeleton edit session with the CATMAID planner", () => {
  it("a reroot along a long path shows the new root, and Undo restores the old one", async () => {
    const requests = makeCatmaidFetch(({ form }) => ({
      newroot: Number(form.get("treenode_id")),
    }));
    const { session, commands } = makeCatmaidSession();
    session.store.replaceSegmentNodes([
      [
        23n,
        [1n, 2n, 3n, 4n, 5n, 6n].map((nodeId) => ({
          nodeId,
          segmentId: 23n,
          parentNodeId: nodeId === 1n ? undefined : nodeId - 1n,
          position: [Number(nodeId), 0, 0],
        })),
      ],
    ]);

    const reroot = session.executeEdit(
      commands.rerootCommand.createCommand({
        nodeId: 6n,
        segmentId: 23n,
        parentNodeId: 5n,
      }),
      queueInputOf(session, [23n]),
    );
    await reroot;
    expect(parentsOf(session, 23n)).toEqual(
      new Map([
        [1n, 2n],
        [2n, 3n],
        [3n, 4n],
        [4n, 5n],
        [5n, 6n],
        [6n, undefined],
      ]),
    );
    await reroot.outcome;

    await session.undoLatestEdit().outcome;
    expect(parentsOf(session, 23n)).toEqual(
      new Map([
        [1n, undefined],
        [2n, 1n],
        [3n, 2n],
        [4n, 3n],
        [5n, 4n],
        [6n, 5n],
      ]),
    );
    expect(
      requests.map(({ endpoint, form }) => [endpoint, form.get("treenode_id")]),
    ).toEqual([
      ["skeleton/reroot", "6"],
      ["skeleton/reroot", "1"],
    ]);
    session.dispose();
  });

  it("when CATMAID rejects an edit, a later unsaved edit is cancelled and the skeleton shows as before both", async () => {
    const firstAnswer = Promise.withResolvers<Response>();
    makeCatmaidFetch(({ form }) =>
      form.get("t[0][0]") === "2" ? firstAnswer.promise : {},
    );
    const { session, commands } = makeCatmaidSession();
    const root = { nodeId: 1n, segmentId: 23n, position: [1, 1, 1] };
    const first = {
      nodeId: 2n,
      segmentId: 23n,
      parentNodeId: 1n,
      position: [2, 2, 2],
    };
    const second = {
      nodeId: 3n,
      segmentId: 23n,
      parentNodeId: 1n,
      position: [3, 3, 3],
    };
    session.store.replaceSegmentNodes([[23n, [root, first, second]]]);
    const firstMove = session.executeEdit(
      commands.moveNodesCommand.createCommand({
        node: first,
        nextPositionInModelSpace: [20, 20, 20],
      }),
      queueInputOf(session, [23n]),
    );
    await firstMove;
    const secondMove = session.executeEdit(
      commands.moveNodesCommand.createCommand({
        node: second,
        nextPositionInModelSpace: [30, 30, 30],
      }),
      queueInputOf(session, [23n]),
    );
    await secondMove;

    firstAnswer.resolve(
      Response.json({ error: "Node is locked" }, { status: 403 }),
    );
    await expect(secondMove.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "not-started",
    });

    expect(session.store.getNode(2n)?.position).toEqual([2, 2, 2]);
    expect(session.store.getNode(3n)?.position).toEqual([3, 3, 3]);
    session.dispose();
  });

  it("a merge whose second skeleton is not loaded shows a pending marker until its preview shows", async () => {
    makeCatmaidFetch(() => new Promise(() => {}));
    const { session, commands } = makeCatmaidSession();
    session.store.replaceSegmentNodes([
      [
        11n,
        [
          { nodeId: 101n, segmentId: 11n, position: [1, 1, 1] },
          {
            nodeId: 102n,
            segmentId: 11n,
            parentNodeId: 101n,
            position: [2, 2, 2],
          },
        ],
      ],
    ]);
    const secondSkeletonLoaded = Promise.withResolvers<void>();
    const merge = session.executeEdit(
      commands.mergeSkeletonsCommand.createCommand({
        firstNode: { nodeId: 102n, segmentId: 11n },
        secondNode: { nodeId: 201n, segmentId: 17n },
      }),
      {
        getProtectedSegmentIds: () => [11n, 17n],
        validate: () => () => {},
        acquire: async () => {
          await secondSkeletonLoaded.promise;
          return {
            input: queueInputOf(session, [11n, 17n]),
            assertCurrent: () => {},
            release: () => {},
          };
        },
      },
    );
    await flushMicrotasks();
    expect(
      session.display.snapshot.value.pendingEdits.map(
        ({ descriptor }) => descriptor.operation,
      ),
    ).toEqual(["merge"]);

    session.store.replaceSegmentNodes([
      [
        17n,
        [
          { nodeId: 201n, segmentId: 17n, position: [3, 3, 3] },
          {
            nodeId: 202n,
            segmentId: 17n,
            parentNodeId: 201n,
            position: [4, 4, 4],
          },
        ],
      ],
    ]);
    secondSkeletonLoaded.resolve();
    await merge;

    expect(session.display.snapshot.value.pendingEdits).toEqual([]);
    expect(session.store.getNode(201n)?.parentNodeId).toBe(102n);
    session.dispose();
  });

  it("adding a node shows it under a provisional id, then under CATMAID's id, and selection follows", async () => {
    const createAnswer = Promise.withResolvers<unknown>();
    makeCatmaidFetch(() => createAnswer.promise);
    const shownHints: SpatialSkeletonResolvedPreviewUiHints[] = [];
    const { session, commands } = makeCatmaidSession({
      previewHintTarget: { apply: (hints) => shownHints.push(hints) },
    });

    const add = session.executeEdit(
      commands.addNodesCommand.createCommand({
        skeletonId: 0n,
        parentNodeId: undefined,
        positionInModelSpace: [4, 5, 6],
      }),
      { segments: [] },
    );
    await add;
    const [provisionalNodeId] =
      session.display.snapshot.value.provisionalNodeIds;
    expect(session.store.getNode(provisionalNodeId)?.position).toEqual([
      4, 5, 6,
    ]);
    expect(shownHints.at(-1)?.selectedNode).toMatchObject({
      kind: "select",
      nodeId: provisionalNodeId,
    });

    createAnswer.resolve({ treenode_id: 9, skeleton_id: 19 });
    await add.outcome;

    expect(session.store.getNode(provisionalNodeId)).toBeUndefined();
    expect(session.store.getNode(9n)).toMatchObject({
      segmentId: 19n,
      position: [4, 5, 6],
    });
    expect(shownHints.at(-1)?.nodeIdRemappings).toEqual(
      new Map([[provisionalNodeId, 9n]]),
    );
    session.dispose();
  });

  it("Undo of an add clears the selection of the removed node", async () => {
    makeCatmaidFetch(({ endpoint }) =>
      endpoint === "treenode/create"
        ? { treenode_id: 9, skeleton_id: 19 }
        : { success: "Removed treenode" },
    );
    const shownHints: SpatialSkeletonResolvedPreviewUiHints[] = [];
    const { session, commands } = makeCatmaidSession({
      previewHintTarget: { apply: (hints) => shownHints.push(hints) },
    });
    await session.executeEdit(
      commands.addNodesCommand.createCommand({
        skeletonId: 0n,
        parentNodeId: undefined,
        positionInModelSpace: [4, 5, 6],
      }),
      { segments: [] },
    ).outcome;
    shownHints.length = 0;

    await session.undoLatestEdit();

    expect(session.store.getNode(9n)).toBeUndefined();
    expect(shownHints[0]?.selectedNode).toEqual({ kind: "clear" });
    session.dispose();
  });

  it("a merge with a hidden skeleton keeps that skeleton's download until the merge is previewed", async () => {
    makeCatmaidFetch(() => ({
      result_skeleton_id: 11,
      deleted_skeleton_id: 17,
    }));
    const { session, commands } = makeCatmaidSession();
    session.store.replaceSegmentNodes([
      [11n, [{ nodeId: 101n, segmentId: 11n, position: [1, 1, 1] }]],
    ]);
    const download = Promise.withResolvers<SkeletonNode[]>();
    let downloadSignal: AbortSignal | undefined;
    const skeletonLayer = makeSkeletonLayer((_segmentId, signal) => {
      downloadSignal = signal;
      return download.promise;
    });
    const command = commands.mergeSkeletonsCommand.createCommand({
      firstNode: { nodeId: 101n, segmentId: 11n },
      secondNode: { nodeId: 201n, segmentId: 17n },
    });
    const merge = session.executeEdit(
      command,
      prepareInputs(session, skeletonLayer, command),
    );
    await vi.waitFor(() => expect(downloadSignal).toBeDefined());

    session.store.evictInactive([11n]);
    expect(downloadSignal?.aborted).toBe(false);

    download.resolve([{ nodeId: 201n, segmentId: 17n, position: [2, 2, 2] }]);
    await merge;
    expect(session.store.getNode(201n)).toMatchObject({
      segmentId: session.store.getNode(101n)?.segmentId,
      parentNodeId: 101n,
    });
    await merge.outcome;
    session.dispose();
  });

  it("does not download the skeleton again after a merge saves", async () => {
    makeCatmaidFetch(() => ({
      result_skeleton_id: 11,
      deleted_skeleton_id: 17,
    }));
    const { session, commands } = makeCatmaidSession();
    session.store.replaceSegmentNodes([
      [11n, [{ nodeId: 101n, segmentId: 11n, position: [1, 1, 1] }]],
      [17n, [{ nodeId: 201n, segmentId: 17n, position: [2, 2, 2] }]],
    ]);
    const getSkeleton = vi.fn(async () => [] as SkeletonNode[]);
    const skeletonLayer = makeSkeletonLayer(getSkeleton);
    const visibleSegments = new Uint64Set();
    visibleSegments.add(11n);
    const overlaySegments = new SkeletonOverlaySegments({
      segmentationGroupState: new WatchableValue({
        visibleSegments,
        temporaryVisibleSegments: new Uint64Set(),
        useTemporaryVisibleSegments: new WatchableValue(false),
      } as unknown as VisibleSegmentsState),
      skeletonStore: session.store,
      editDisplay: session.display,
    });
    const command = commands.mergeSkeletonsCommand.createCommand({
      firstNode: { nodeId: 101n, segmentId: 11n },
      secondNode: { nodeId: 201n, segmentId: 17n },
    });
    await session.executeEdit(
      command,
      prepareInputs(session, skeletonLayer, command),
    ).outcome;

    overlaySegments.updateGeometries(skeletonLayer, 1);

    expect(getSkeleton).not.toHaveBeenCalled();
    expect(session.store.getNode(201n)?.segmentId).toBe(11n);
    session.dispose();
  });

  it("undoing two merges quickly restores two separate skeletons while the first Undo is still saving", async () => {
    const splitAnswers = [
      Promise.withResolvers<unknown>(),
      Promise.withResolvers<unknown>(),
    ];
    let splits = 0;
    makeCatmaidFetch(({ endpoint, form }) => {
      if (endpoint === "skeleton/split") return splitAnswers[splits++].promise;
      return {
        result_skeleton_id: 11,
        deleted_skeleton_id: form.get("to_id") === "201" ? 17 : 23,
      };
    });
    const { session, commands } = makeCatmaidSession();
    session.store.replaceSegmentNodes([
      [11n, [{ nodeId: 101n, segmentId: 11n, position: [1, 1, 1] }]],
      [17n, [{ nodeId: 201n, segmentId: 17n, position: [2, 2, 2] }]],
      [23n, [{ nodeId: 301n, segmentId: 23n, position: [3, 3, 3] }]],
    ]);
    await session.executeEdit(
      commands.mergeSkeletonsCommand.createCommand({
        firstNode: { nodeId: 101n, segmentId: 11n },
        secondNode: { nodeId: 201n, segmentId: 17n },
      }),
      queueInputOf(session, [11n, 17n]),
    ).outcome;
    await session.executeEdit(
      commands.mergeSkeletonsCommand.createCommand({
        firstNode: { nodeId: 101n, segmentId: 11n },
        secondNode: { nodeId: 301n, segmentId: 23n },
      }),
      queueInputOf(session, [11n, 23n]),
    ).outcome;

    const firstUndo = session.undoLatestEdit();
    const secondUndo = session.undoLatestEdit();
    await firstUndo;
    await secondUndo;
    await vi.waitFor(() => expect(splits).toBe(1));

    const secondNode = session.store.getNode(201n)!;
    const thirdNode = session.store.getNode(301n)!;
    expect(secondNode.parentNodeId).toBeUndefined();
    expect(thirdNode.parentNodeId).toBeUndefined();
    expect(new Set([11n, secondNode.segmentId, thirdNode.segmentId]).size).toBe(
      3,
    );

    splitAnswers[0].resolve({ existing_skeleton_id: 11, new_skeleton_id: 29 });
    await vi.waitFor(() => expect(splits).toBe(2));
    splitAnswers[1].resolve({ existing_skeleton_id: 11, new_skeleton_id: 19 });
    await firstUndo.outcome;
    await secondUndo.outcome;

    expect(session.store.getNode(301n)?.segmentId).toBe(29n);
    expect(session.store.getNode(201n)?.segmentId).toBe(19n);
    session.dispose();
  });
});
