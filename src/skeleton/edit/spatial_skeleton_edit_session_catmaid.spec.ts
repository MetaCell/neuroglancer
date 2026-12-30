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

function makeDragRemappingHintTarget(
  getSession: () => SpatialSkeletonEditSession,
) {
  return {
    apply: (hints: SpatialSkeletonResolvedPreviewUiHints) =>
      getSession().editTool.remapDraggedNode(hints.nodeIdRemappings),
  };
}

function makeChain(
  segmentId: bigint,
  nodeIds: readonly bigint[],
  attributes: Partial<
    Record<string, { radius: number; confidence: number }>
  > = {},
): [bigint, SkeletonNode[]] {
  return [
    segmentId,
    nodeIds.map((nodeId, index) => {
      const nodeAttributes = attributes[String(nodeId)];
      return {
        nodeId,
        segmentId,
        parentNodeId: index === 0 ? undefined : nodeIds[index - 1],
        position: [index + 1, Number(segmentId), 0],
        ...(nodeAttributes === undefined
          ? {}
          : {
              attributes: {
                radius: [nodeAttributes.radius],
                confidence: [nodeAttributes.confidence],
              },
            }),
      };
    }),
  ];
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

  it("a dragged node keeps its drag position when its saved ID arrives", async () => {
    const createAnswer = Promise.withResolvers<unknown>();
    const requests = makeCatmaidFetch(({ endpoint }) =>
      endpoint === "treenode/create"
        ? createAnswer.promise
        : new Promise(() => {}),
    );
    const { session, commands } = makeCatmaidSession({
      previewHintTarget: makeDragRemappingHintTarget(() => session),
    });
    await session.executeEdit(
      commands.addNodesCommand.createCommand({
        skeletonId: 0n,
        parentNodeId: undefined,
        positionInModelSpace: [7, 8, 9],
      }),
      { segments: [] },
    );
    const [provisionalNodeId] =
      session.display.snapshot.value.provisionalNodeIds;
    const provisionalNode = session.store.getNode(provisionalNodeId)!;
    session.editTool.setDraggedPosition(provisionalNodeId, [8, 8, 8]);
    await session.executeEdit(
      commands.moveNodesCommand.createCommand({
        node: provisionalNode,
        nextPositionInModelSpace: [10, 11, 12],
      }),
      queueInputOf(session, [provisionalNode.segmentId]),
    );

    createAnswer.resolve({ treenode_id: 20, skeleton_id: 19 });
    await vi.waitFor(() => expect(requests).toHaveLength(2));

    expect(session.editTool.draggedNode.value).toEqual({
      nodeId: 20n,
      position: new Float32Array([8, 8, 8]),
    });
    expect(session.store.getNode(20n)?.position).toEqual([10, 11, 12]);
    session.dispose();
  });

  it("a dragged node keeps its drag position when its queued move is rejected", async () => {
    const moveAnswer = Promise.withResolvers<Response>();
    makeCatmaidFetch(() => moveAnswer.promise);
    const { session, commands } = makeCatmaidSession();
    const node = { nodeId: 20n, segmentId: 19n, position: [7, 8, 9] };
    session.store.replaceSegmentNodes([[19n, [node]]]);
    session.editTool.setDraggedPosition(20n, [8, 8, 8]);
    const move = session.executeEdit(
      commands.moveNodesCommand.createCommand({
        node,
        nextPositionInModelSpace: [10, 11, 12],
      }),
      queueInputOf(session, [19n]),
    );
    await move;

    moveAnswer.resolve(
      Response.json({ error: "Node is locked" }, { status: 403 }),
    );
    await move.outcome;

    expect(session.store.getNode(20n)?.position).toEqual([7, 8, 9]);
    expect(
      session.editTool.getDisplayedNode(session.store.getNode(20n))?.position,
    ).toEqual(new Float32Array([8, 8, 8]));
    session.dispose();
  });

  it("a dragged node stays where the user holds it while an earlier move and a merge save", async () => {
    const mergeAnswer = Promise.withResolvers<unknown>();
    const moveAnswer = Promise.withResolvers<unknown>();
    const requests = makeCatmaidFetch(({ endpoint }) =>
      endpoint === "skeleton/join" ? mergeAnswer.promise : moveAnswer.promise,
    );
    const { session, commands } = makeCatmaidSession();
    session.store.replaceSegmentNodes([
      [11n, [{ nodeId: 101n, segmentId: 11n, position: [1, 2, 3] }]],
      [17n, [{ nodeId: 201n, segmentId: 17n, position: [4, 5, 6] }]],
    ]);
    const merge = session.executeEdit(
      commands.mergeSkeletonsCommand.createCommand({
        firstNode: { nodeId: 101n, segmentId: 11n },
        secondNode: { nodeId: 201n, segmentId: 17n },
      }),
      queueInputOf(session, [11n, 17n]),
    );
    await merge;
    const mergedNode = session.store.getNode(101n)!;
    const move = session.executeEdit(
      commands.moveNodesCommand.createCommand({
        node: mergedNode,
        nextPositionInModelSpace: [10, 20, 30],
      }),
      queueInputOf(session, [mergedNode.segmentId]),
    );
    await move;
    session.editTool.setDraggedPosition(101n, [40, 50, 60]);

    mergeAnswer.resolve({ result_skeleton_id: 11, deleted_skeleton_id: 17 });
    await merge.outcome;
    await vi.waitFor(() => expect(requests).toHaveLength(2));
    session.editTool.setDraggedPosition(101n, [70, 80, 90]);
    moveAnswer.resolve({});
    await move.outcome;

    expect(
      session.editTool.getDisplayedNode(session.store.getNode(101n))?.position,
    ).toEqual(new Float32Array([70, 80, 90]));
    session.editTool.clearDraggedNode();
    expect(
      session.editTool.getDisplayedNode(session.store.getNode(101n))?.position,
    ).toEqual([10, 20, 30]);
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

  it.each(["ends", "  \n\t", ""])(
    "shows no description when CATMAID stores %j as empty, and Undo and Redo restore it",
    async (input) => {
      const requests = makeCatmaidFetch(() => ({ success: true }));
      const { session, commands } = makeCatmaidSession();
      const node = {
        nodeId: 1n,
        segmentId: 23n,
        position: [1, 2, 3],
        description: "before",
      };
      session.store.replaceSegmentNodes([[23n, [node]]]);

      await session.executeEdit(
        commands.editNodeDescriptionCommand.createCommand({
          node,
          nextDescription: input,
        }),
        queueInputOf(session, [23n]),
      ).outcome;
      expect(session.store.getNode(1n)?.description).toBeUndefined();
      await session.undoLatestEdit().outcome;
      expect(session.store.getNode(1n)?.description).toBe("before");
      await session.redoLatestEdit().outcome;
      expect(session.store.getNode(1n)?.description).toBeUndefined();

      expect(
        requests.map(({ endpoint, form }) => [
          endpoint,
          form.get("tags") ?? form.get("tag"),
        ]),
      ).toEqual([
        ["label/treenode/1/remove", "before"],
        ["label/treenode/1/update", "before"],
        ["label/treenode/1/remove", "before"],
      ]);
      session.dispose();
    },
  );

  it("previews up to 64 unsaved edits, and refuses the 65th with a message", async () => {
    makeCatmaidFetch(() => new Promise(() => {}));
    const { session, commands } = makeCatmaidSession();
    const nodes = Array.from({ length: 65 }, (_, index) => ({
      nodeId: BigInt(index + 1),
      segmentId: 23n,
      parentNodeId: index === 0 ? undefined : BigInt(index),
      position: [index, 0, 0],
    }));
    session.store.replaceSegmentNodes([[23n, nodes]]);
    const move = (node: SkeletonNode) =>
      session.executeEdit(
        commands.moveNodesCommand.createCommand({
          node: session.store.getNode(node.nodeId)!,
          nextPositionInModelSpace: [Number(node.nodeId), 1, 0],
        }),
        queueInputOf(session, [23n]),
      );

    for (const node of nodes.slice(0, 64)) await move(node);

    expect(session.store.getNode(64n)?.position).toEqual([64, 1, 0]);
    expect(() => move(nodes[64])).toThrow(
      "Optimistic edit queue has reached its 64-edit safety limit. Wait for the skeleton source to confirm some edits.",
    );
    expect(session.store.getNode(65n)?.position).toEqual([64, 0, 0]);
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
      draggedNode: session.editTool.draggedNode,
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

  it("after CATMAID reverses a Merge, Undo of a Delete made while it saved restores the node under the kept root, with its radius and confidence", async () => {
    const join = Promise.withResolvers<unknown>();
    const requests = makeCatmaidFetch(({ endpoint }) => {
      if (endpoint === "skeleton/join") return join.promise;
      if (endpoint === "treenode/delete") return { success: "Removed" };
      if (endpoint === "treenode/insert") {
        return { treenode_id: 1001, skeleton_id: 17 };
      }
      return {};
    });
    const { session, commands } = makeCatmaidSession();
    session.store.replaceSegmentNodes([
      makeChain(11n, [101n, 102n, 103n]),
      makeChain(17n, [201n, 202n, 203n], {
        202: { radius: 40, confidence: 25 },
        203: { radius: 40, confidence: 75 },
      }),
    ]);
    const merge = session.executeEdit(
      commands.mergeSkeletonsCommand.createCommand({
        firstNode: { nodeId: 103n, segmentId: 11n },
        secondNode: { nodeId: 203n, segmentId: 17n },
      }),
      queueInputOf(session, [11n, 17n]),
    );
    await merge;
    const previewNode = session.store.getNode(202n)!;
    const dependent = session.executeEdit(
      commands.deleteNodesCommand.createCommand(previewNode),
      queueInputOf(session, [previewNode.segmentId]),
    );
    await dependent;
    join.resolve({
      result_skeleton_id: 17,
      deleted_skeleton_id: 11,
      stable_annotation_swap: true,
    });
    await merge.outcome;
    await dependent.outcome;

    await session.undoLatestEdit().outcome;

    expect(parentsOf(session, 17n)).toEqual(
      new Map([
        [201n, undefined],
        [203n, 1001n],
        [101n, 102n],
        [102n, 103n],
        [103n, 203n],
        [1001n, 201n],
      ]),
    );
    expect(
      requests
        .slice(2)
        .map(({ endpoint, form }) => [
          endpoint,
          form.get("parent_id") ??
            form.get("radius") ??
            form.get("new_confidence"),
        ]),
    ).toEqual([
      ["treenode/insert", "201"],
      ["treenode/1001/radius", "40"],
      ["treenodes/1001/confidence", "2"],
    ]);
    expect(requests[2].form.get("child_id")).toBe("203");
    session.dispose();
  });

  it("after CATMAID reverses a Merge, Undo of a Split made while it saved joins the branch back to the kept root", async () => {
    const join = Promise.withResolvers<unknown>();
    const requests = makeCatmaidFetch(({ endpoint }) => {
      if (endpoint === "skeleton/join") return join.promise;
      if (endpoint === "skeleton/split") {
        return { existing_skeleton_id: 17, new_skeleton_id: 30 };
      }
      return { result_skeleton_id: 17, deleted_skeleton_id: 30 };
    });
    const { session, commands } = makeCatmaidSession();
    session.store.replaceSegmentNodes([
      makeChain(11n, [101n, 102n, 103n]),
      makeChain(17n, [201n, 202n, 203n], {
        202: { radius: 40, confidence: 25 },
        203: { radius: 40, confidence: 75 },
      }),
    ]);
    const merge = session.executeEdit(
      commands.mergeSkeletonsCommand.createCommand({
        firstNode: { nodeId: 103n, segmentId: 11n },
        secondNode: { nodeId: 203n, segmentId: 17n },
      }),
      queueInputOf(session, [11n, 17n]),
    );
    await merge;
    const previewNode = session.store.getNode(202n)!;
    const dependent = session.executeEdit(
      commands.splitSkeletonsCommand.createCommand(previewNode),
      queueInputOf(session, [previewNode.segmentId]),
    );
    await dependent;
    join.resolve({
      result_skeleton_id: 17,
      deleted_skeleton_id: 11,
      stable_annotation_swap: true,
    });
    await merge.outcome;
    await dependent.outcome;

    await session.undoLatestEdit().outcome;

    expect(parentsOf(session, 17n)).toEqual(
      new Map([
        [201n, undefined],
        [202n, 201n],
        [203n, 202n],
        [101n, 102n],
        [102n, 103n],
        [103n, 203n],
      ]),
    );
    expect(
      requests
        .slice(1)
        .map(({ endpoint, form }) => [
          endpoint,
          form.get("treenode_id") ?? form.get("from_id"),
          form.get("to_id"),
        ]),
    ).toEqual([
      ["skeleton/split", "202", null],
      ["skeleton/join", "201", "202"],
    ]);
    session.dispose();
  });

  it("after CATMAID reverses a Merge, Undo of a Confidence change made while it saved restores the saved confidence", async () => {
    const join = Promise.withResolvers<unknown>();
    const requests = makeCatmaidFetch(({ endpoint }) => {
      if (endpoint === "skeleton/join") return join.promise;
      return {};
    });
    const { session, commands } = makeCatmaidSession();
    session.store.replaceSegmentNodes([
      makeChain(11n, [101n, 102n, 103n]),
      makeChain(17n, [201n, 202n, 203n], {
        202: { radius: 40, confidence: 25 },
        203: { radius: 40, confidence: 75 },
      }),
    ]);
    const merge = session.executeEdit(
      commands.mergeSkeletonsCommand.createCommand({
        firstNode: { nodeId: 103n, segmentId: 11n },
        secondNode: { nodeId: 203n, segmentId: 17n },
      }),
      queueInputOf(session, [11n, 17n]),
    );
    await merge;
    const previewNode = session.store.getNode(202n)!;
    const dependent = session.executeEdit(
      commands.editNodeConfidenceCommand.createCommand({
        node: previewNode,
        nextConfidence: 50,
      }),
      queueInputOf(session, [previewNode.segmentId]),
    );
    await dependent;
    join.resolve({
      result_skeleton_id: 17,
      deleted_skeleton_id: 11,
      stable_annotation_swap: true,
    });
    await merge.outcome;
    await dependent.outcome;

    await session.undoLatestEdit().outcome;

    expect(session.store.getNode(202n)).toMatchObject({
      parentNodeId: 201n,
      attributes: { confidence: [25] },
    });
    expect(
      requests
        .slice(1)
        .map(({ endpoint, form }) => [endpoint, form.get("new_confidence")]),
    ).toEqual([
      ["treenodes/202/confidence", "3"],
      ["treenodes/202/confidence", "2"],
    ]);
    session.dispose();
  });

  it("after CATMAID reverses a Merge, Undo of a Reroot made while it saved reroots at the kept skeleton's root", async () => {
    const join = Promise.withResolvers<unknown>();
    const requests = makeCatmaidFetch(({ endpoint, form }) => {
      if (endpoint === "skeleton/join") return join.promise;
      return { newroot: Number(form.get("treenode_id")) };
    });
    const { session, commands } = makeCatmaidSession();
    session.store.replaceSegmentNodes([
      makeChain(11n, [101n, 102n, 103n]),
      makeChain(17n, [201n, 202n, 203n], {
        202: { radius: 40, confidence: 25 },
        203: { radius: 40, confidence: 75 },
      }),
    ]);
    const merge = session.executeEdit(
      commands.mergeSkeletonsCommand.createCommand({
        firstNode: { nodeId: 103n, segmentId: 11n },
        secondNode: { nodeId: 203n, segmentId: 17n },
      }),
      queueInputOf(session, [11n, 17n]),
    );
    await merge;
    const previewNode = session.store.getNode(102n)!;
    const dependent = session.executeEdit(
      commands.rerootCommand.createCommand(previewNode),
      queueInputOf(session, [previewNode.segmentId]),
    );
    await dependent;
    join.resolve({
      result_skeleton_id: 17,
      deleted_skeleton_id: 11,
      stable_annotation_swap: true,
    });
    await merge.outcome;
    await dependent.outcome;

    await session.undoLatestEdit().outcome;

    expect(parentsOf(session, 17n)).toEqual(
      new Map([
        [201n, undefined],
        [202n, 201n],
        [203n, 202n],
        [101n, 102n],
        [102n, 103n],
        [103n, 203n],
      ]),
    );
    expect(
      requests
        .slice(1)
        .map(({ endpoint, form }) => [endpoint, form.get("treenode_id")]),
    ).toEqual([
      ["skeleton/reroot", "102"],
      ["skeleton/reroot", "201"],
    ]);
    session.dispose();
  });

  it.each([
    {
      case: "keeps",
      firstNodeId: 301n,
      secondNodeId: 103n,
      secondJoin: { result_skeleton_id: 40, deleted_skeleton_id: 17 },
    },
    {
      case: "also reverses",
      firstNodeId: 103n,
      secondNodeId: 301n,
      secondJoin: {
        result_skeleton_id: 40,
        deleted_skeleton_id: 17,
        stable_annotation_swap: true,
      },
    },
  ])(
    "after CATMAID reverses a Merge, Undo of a second Merge that CATMAID $case restores the first skeleton's root and its confidence",
    async ({ firstNodeId, secondNodeId, secondJoin }) => {
      const firstJoin = Promise.withResolvers<unknown>();
      let joins = 0;
      const requests = makeCatmaidFetch(({ endpoint, form }) => {
        if (endpoint === "skeleton/join") {
          return joins++ === 0 ? firstJoin.promise : secondJoin;
        }
        if (endpoint === "skeleton/split") {
          return { existing_skeleton_id: 40, new_skeleton_id: 31 };
        }
        if (endpoint === "skeleton/reroot") {
          return { newroot: Number(form.get("treenode_id")) };
        }
        return {};
      });
      const { session, commands } = makeCatmaidSession();
      session.store.replaceSegmentNodes([
        makeChain(11n, [101n, 102n, 103n], {
          101: { radius: 40, confidence: 50 },
        }),
        makeChain(17n, [201n, 202n, 203n], {
          201: { radius: 40, confidence: 25 },
        }),
        makeChain(40n, [301n]),
      ]);
      const firstMerge = session.executeEdit(
        commands.mergeSkeletonsCommand.createCommand({
          firstNode: { nodeId: 103n, segmentId: 11n },
          secondNode: { nodeId: 203n, segmentId: 17n },
        }),
        queueInputOf(session, [11n, 17n]),
      );
      await firstMerge;
      const mergedSegmentId = session.store.getNode(103n)!.segmentId;
      const segmentIdOf = (nodeId: bigint) =>
        nodeId === 301n ? 40n : mergedSegmentId;
      const secondMerge = session.executeEdit(
        commands.mergeSkeletonsCommand.createCommand({
          firstNode: {
            nodeId: firstNodeId,
            segmentId: segmentIdOf(firstNodeId),
          },
          secondNode: {
            nodeId: secondNodeId,
            segmentId: segmentIdOf(secondNodeId),
          },
        }),
        queueInputOf(session, [40n, mergedSegmentId]),
      );
      await secondMerge;
      firstJoin.resolve({
        result_skeleton_id: 17,
        deleted_skeleton_id: 11,
        stable_annotation_swap: true,
      });
      await firstMerge.outcome;
      await secondMerge.outcome;

      await session.undoLatestEdit().outcome;

      expect(session.store.getNode(201n)?.segmentId).toBe(31n);
      expect(parentsOf(session, 31n)).toEqual(
        new Map([
          [201n, undefined],
          [202n, 201n],
          [203n, 202n],
          [101n, 102n],
          [102n, 103n],
          [103n, 203n],
        ]),
      );
      expect(session.store.getNode(301n)).toMatchObject({
        segmentId: 40n,
        parentNodeId: undefined,
      });
      expect(session.store.getNode(201n)?.attributes).toMatchObject({
        confidence: [25],
      });
      expect(
        requests
          .slice(3)
          .map(({ endpoint, form }) => [
            endpoint,
            form.get("treenode_id") ?? form.get("new_confidence"),
          ]),
      ).toEqual([
        ["skeleton/reroot", "201"],
        ["treenodes/201/confidence", "2"],
      ]);
      session.dispose();
    },
  );
});
