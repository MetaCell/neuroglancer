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

import { SkeletonEdgeDirection, type SkeletonNode } from "#src/skeleton/api.js";
import type { SpatialSkeletonLayerContext } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import {
  ensureSpatialSkeletonEditQueue,
  SpatialSkeletonEditSession,
  SpatialSkeletonSessionPreviewTarget,
} from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type {
  EditableSkeletonSource,
  SpatialSkeletonEditPlannerRegistration,
  SpatialSkeletonEditPlannerProvider,
} from "#src/skeleton/edit_queue/api.js";
import { SpatialSkeletonDatasourceContractError } from "#src/skeleton/edit_queue/api.js";
import { createCompleteSkeleton } from "#src/skeleton/edit_queue/complete_skeleton.js";
import { SpatialSkeletonActions } from "#src/skeleton/edit_queue/edit_commands.js";
import { SpatialSkeletonEditPreviewError } from "#src/skeleton/edit_queue/edit_errors.js";
import {
  spatialSkeletonLogicalNode,
  spatialSkeletonLogicalSegment,
} from "#src/skeleton/edit_queue/logical_id_map.js";
import { SpatialSkeletonEditPreview } from "#src/skeleton/edit_queue/preview.js";
import { SpatialSkeletonReloadRequiredError } from "#src/skeleton/edit_queue/types.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";

function makeSkeletonLayer(
  getSkeleton: (
    segmentId: bigint,
    signal: AbortSignal,
  ) => Promise<readonly SkeletonNode[]>,
) {
  const fragmentSource = {
    edgeDirection: SkeletonEdgeDirection.CHILD_TO_PARENT,
    getSkeletonManifest: async () => ({ fragmentKeys: ["skeleton"] }),
    getSkeletonFragment: async (
      segmentId: bigint,
      _fragmentKey: string,
      signal: AbortSignal,
    ) => {
      const skeletonNodes = await getSkeleton(segmentId, signal);
      return {
        nodes: skeletonNodes.map(({ parentNodeId: _, ...node }) => node),
        edges: skeletonNodes.flatMap(({ nodeId, parentNodeId }) =>
          parentNodeId === undefined
            ? []
            : [{ firstNodeId: nodeId, secondNodeId: parentNodeId }],
        ),
      };
    },
  };
  return { fragmentSource } as unknown as SpatiallyIndexedSkeletonLayer;
}

function makeSession() {
  return new SpatialSkeletonEditSession(new CompleteSkeletonStore());
}

function makePreview(session: SpatialSkeletonEditSession) {
  return new SpatialSkeletonEditPreview(
    new SpatialSkeletonSessionPreviewTarget(session.store, session.display),
  );
}

function generationsOf(
  session: SpatialSkeletonEditSession,
  segmentIds: readonly bigint[],
) {
  return new Map(
    segmentIds.map((segmentId) => [
      segmentId,
      session.store.getSegmentGeneration(segmentId),
    ]),
  );
}

function readLoadedSkeleton(
  session: SpatialSkeletonEditSession,
  preview: SpatialSkeletonEditPreview,
  segmentId: bigint,
) {
  preview.applyAuthoritativeRead(
    [{ segmentId, snapshot: session.store.getSnapshot(segmentId) }],
    { expectedGenerations: generationsOf(session, [segmentId]) },
  );
}

function deleteOnlyNode(
  session: SpatialSkeletonEditSession,
  segmentId: bigint,
  nodeId: bigint,
) {
  const preview = makePreview(session);
  const segment = preview.getOrCreateSegmentHandle(segmentId);
  const node = preview.getOrCreateNodeHandle(nodeId);
  readLoadedSkeleton(session, preview, segmentId);
  const prepared = preview.preparePreview(1, {
    delta: { kind: "delete", segment, node },
  });
  preview.stagePreview(1);
  return { preview, prepared };
}

async function flushMicrotasks() {
  for (let index = 0; index < 10; ++index) await Promise.resolve();
}

function makeSource(editPlannerProvider?: unknown): EditableSkeletonSource {
  return {
    readonly: false,
    editPlannerProvider,
  } as unknown as EditableSkeletonSource;
}

function makeRegistration(
  cleanup = vi.fn(),
): SpatialSkeletonEditPlannerRegistration {
  return {
    planner: {
      describeIntent: () => ({ operation: "test", commandLabel: "Test" }),
      planIntent: (_command, context) => ({
        operation: "test",
        commandLabel: "Test",
        logicalResources: [],
        plan: { intentId: context.intentId },
        preview: undefined as never,
      }),
      nextAttempt: () => undefined,
      createReconciliation: () => ({}),
    },
    editRequestAdapter: {
      editRequestScope: {},
      commit: async () => ({}),
      classifyFailure: () => "indeterminate",
    },
    cleanup,
  };
}

function makeEditQueueLayer(editPlannerProvider?: unknown) {
  const session = makeSession();
  const source = makeSource(editPlannerProvider);
  const layer = {
    spatialSkeletonEditSession: session,
  } as SpatialSkeletonLayerContext;
  return { session, source, layer };
}

interface HeldCommit {
  resolve(result: { readonly ok: true }): void;
  reject(error: unknown): void;
}

function makeHeldCommitProvider(cleanup = vi.fn()) {
  const commits: HeldCommit[] = [];
  const provider: SpatialSkeletonEditPlannerProvider = {
    createPlanner: ({ identities }) => {
      const segment = identities.getOrCreateSegmentHandle(11n);
      const node = identities.getOrCreateNodeHandle(21n);
      return {
        planner: {
          describeIntent: () => ({ operation: "test", commandLabel: "Test" }),
          planIntent: () => ({
            operation: "test",
            commandLabel: "Controlled edit",
            logicalResources: [
              { handle: segment, access: "write" },
              { handle: node, access: "write" },
            ],
            plan: Object.freeze({}),
            preview: {
              delta: {
                kind: "add",
                segment,
                node,
                position: [1, 2, 3],
              },
            },
          }),
          nextAttempt: (_plan, context) =>
            context.committedAttempts.length !== 0
              ? undefined
              : { materializeEditRequest: () => ({ operation: "edit" }) },
          createReconciliation: () => ({}),
        },
        editRequestAdapter: {
          editRequestScope: {},
          commit: () =>
            new Promise<{ readonly ok: true }>((resolve, reject) => {
              commits.push({ resolve, reject });
            }),
          classifyFailure: (error) =>
            (
              error as Error & {
                disposition?: "not-started" | "rejected" | "indeterminate";
              }
            ).disposition ?? "indeterminate",
        },
        cleanup,
      };
    },
  };
  return { provider, commits, cleanup };
}

function makeAddNodesCommand() {
  return Object.freeze({
    action: SpatialSkeletonActions.addNodes,
    label: "Controlled edit",
    payload: Object.freeze({}),
    getQueueInputRequirements: () => ({ required: [] }),
  });
}

function makeMoveCommand() {
  return Object.freeze({
    action: SpatialSkeletonActions.moveNodes,
    label: "Move",
    payload: Object.freeze({}),
    getQueueInputRequirements: () => ({ required: [] }),
  });
}

function makeUnsavedMoveProvider(
  session: SpatialSkeletonEditSession,
  move: {
    segmentId: bigint;
    nodeId: bigint;
    position: [number, number, number];
  },
): SpatialSkeletonEditPlannerProvider {
  return {
    createPlanner: ({ identities }) => {
      const segment = identities.getOrCreateSegmentHandle(move.segmentId);
      const node = identities.getOrCreateNodeHandle(move.nodeId);
      return {
        planner: {
          describeIntent: () => ({ operation: "move", commandLabel: "Move" }),
          planIntent: () => ({
            operation: "move",
            commandLabel: "Move",
            logicalResources: [
              { handle: segment, access: "write" },
              { handle: node, access: "write" },
            ],
            plan: Object.freeze({}),
            preview: {
              delta: { kind: "move", segment, node, position: move.position },
              inspectionSeed: {
                segments: [
                  {
                    segment,
                    skeleton: session.store.getSnapshot(move.segmentId)!,
                  },
                ],
                authoritativeBindings: {
                  segments: [[segment, move.segmentId]],
                  nodes: [[node, move.nodeId]],
                },
                expectedCacheGenerations: generationsOf(session, [
                  move.segmentId,
                ]),
              },
            },
          }),
          nextAttempt: (_plan, context) =>
            context.committedAttempts.length !== 0
              ? undefined
              : { materializeEditRequest: () => ({}) },
          createReconciliation: () => ({}),
        },
        editRequestAdapter: {
          editRequestScope: {},
          commit: () => new Promise<never>(() => {}),
          classifyFailure: () => "indeterminate",
        },
        cleanup: vi.fn(),
      };
    },
  };
}

function makeMoveProviderHeldWhilePrepared(
  session: SpatialSkeletonEditSession,
  move: {
    segmentId: bigint;
    nodeId: bigint;
    position: [number, number, number];
  },
  whilePrepared: () => Promise<unknown>,
): SpatialSkeletonEditPlannerProvider {
  const moveProvider = makeUnsavedMoveProvider(session, move);
  return {
    createPlanner: (context) => {
      const preview = context.identities as SpatialSkeletonEditPreview;
      const prepare = preview.preparePreview.bind(preview);
      const heldPrepare = async (...args: Parameters<typeof prepare>) => {
        const prepared = prepare(...args);
        await whilePrepared();
        return prepared;
      };
      // The queue awaits preparation, so a hook may finish it later.
      vi.spyOn(preview, "preparePreview").mockImplementation(
        heldPrepare as unknown as typeof prepare,
      );
      return moveProvider.createPlanner(context);
    },
  };
}

describe("skeleton edit session", () => {
  describe("edit queue for a source", () => {
    it("edits to one source share one edit queue, set up once", () => {
      const createPlanner = vi.fn<
        SpatialSkeletonEditPlannerProvider["createPlanner"]
      >(() => makeRegistration());
      const { session, layer, source } = makeEditQueueLayer({ createPlanner });

      const first = ensureSpatialSkeletonEditQueue(layer, source);
      const second = ensureSpatialSkeletonEditQueue(layer, source);

      expect(second).toBe(first);
      expect(createPlanner).toHaveBeenCalledOnce();
      session.dispose();
    });

    it("a source whose edit setup fails leaves the current edit queue working", () => {
      const cleanup = vi.fn();
      const { session, layer, source } = makeEditQueueLayer({
        createPlanner: () => makeRegistration(cleanup),
      });
      const current = ensureSpatialSkeletonEditQueue(layer, source);
      const replacementError = new Error("provider setup failed");
      const replacement = makeSource({
        createPlanner: () => {
          throw replacementError;
        },
      });

      expect(() => ensureSpatialSkeletonEditQueue(layer, replacement)).toThrow(
        replacementError,
      );
      expect(ensureSpatialSkeletonEditQueue(layer, source)).toBe(current);
      expect(cleanup).not.toHaveBeenCalled();
      session.dispose();
    });

    it("closing the edit queue runs the source's cleanup once", async () => {
      const cleanup = vi.fn();
      const { session, layer, source } = makeEditQueueLayer({
        createPlanner: () => makeRegistration(cleanup),
      });
      ensureSpatialSkeletonEditQueue(layer, source);

      expect(session.clearRuntimeState()).toBe(true);
      expect(session.clearRuntimeState()).toBe(false);
      await flushMicrotasks();
      expect(cleanup).toHaveBeenCalledOnce();
      session.dispose();
    });

    it.each([
      [
        "lost",
        {
          answer: (commit: HeldCommit) =>
            commit.reject(new Error("connection lost")),
          reloadRequiredReason: "authority-indeterminate",
        },
      ],
      [
        "rejected",
        {
          answer: (commit: HeldCommit) =>
            commit.reject(
              Object.assign(new Error("not saved"), {
                disposition: "rejected" as const,
              }),
            ),
          reloadRequiredReason: undefined,
        },
      ],
    ])(
      "the old source's cleanup waits for CATMAID's answer when the edit is %s",
      async (_answer, { answer, reloadRequiredReason }) => {
        const { provider, commits, cleanup } = makeHeldCommitProvider();
        const { session, layer, source } = makeEditQueueLayer(provider);
        const queue = ensureSpatialSkeletonEditQueue(layer, source);
        await session.executeEdit(makeAddNodesCommand(), { segments: [] });
        await flushMicrotasks();
        expect(commits).toHaveLength(1);

        expect(session.clearRuntimeState()).toBe(true);
        await flushMicrotasks();
        expect(cleanup).not.toHaveBeenCalled();

        answer(commits[0]!);
        await queue.dispose();
        expect(cleanup).toHaveBeenCalledOnce();
        expect(session.getReloadRequired()?.reason).toBe(reloadRequiredReason);
        session.dispose();
      },
    );

    it("switching sources starts a new edit queue at once while the old source's cleanup waits for its unsaved edit", async () => {
      const { provider, commits, cleanup } = makeHeldCommitProvider();
      const { session, layer, source } = makeEditQueueLayer(provider);
      const oldQueue = ensureSpatialSkeletonEditQueue(layer, source);
      await session.executeEdit(makeAddNodesCommand(), { segments: [] });
      await flushMicrotasks();
      expect(commits).toHaveLength(1);

      const replacementCleanup = vi.fn();
      const replacementSource = makeSource({
        createPlanner: () => makeRegistration(replacementCleanup),
      });
      const replacementQueue = ensureSpatialSkeletonEditQueue(
        layer,
        replacementSource,
      );
      expect(replacementQueue).not.toBe(oldQueue);
      expect(cleanup).not.toHaveBeenCalled();

      commits[0]!.resolve({ ok: true });
      await oldQueue.dispose();

      expect(cleanup).toHaveBeenCalledOnce();
      expect(ensureSpatialSkeletonEditQueue(layer, replacementSource)).toBe(
        replacementQueue,
      );
      session.dispose();
      await flushMicrotasks();
      expect(replacementCleanup).toHaveBeenCalledOnce();
    });

    it("a writable source whose edit planner has no createPlanner cannot start editing", () => {
      const { session, layer, source } = makeEditQueueLayer({
        supportsAction: () => true,
      });
      expect(() => ensureSpatialSkeletonEditQueue(layer, source)).toThrow(
        SpatialSkeletonDatasourceContractError,
      );
      session.dispose();
    });

    it("a source whose edit request scope is missing is rejected as a datasource error", () => {
      const registration = makeRegistration();
      const { session, layer, source } = makeEditQueueLayer({
        createPlanner: () => ({
          ...registration,
          editRequestAdapter: {
            commit: registration.editRequestAdapter.commit,
            classifyFailure: registration.editRequestAdapter.classifyFailure,
          },
        }),
      });
      expect(() => ensureSpatialSkeletonEditQueue(layer, source)).toThrow(
        SpatialSkeletonDatasourceContractError,
      );
      session.dispose();
    });

    it("Undo and Redo with no edit queue do nothing and report a no-op", async () => {
      const session = makeSession();

      const undo = session.undoLatestEdit();
      const redo = session.redoLatestEdit();

      expect(session.canUndoEdit()).toBe(false);
      expect(session.canRedoEdit()).toBe(false);
      for (const execution of [undo, redo]) {
        await expect(execution).resolves.toBe(false);
        await expect(execution.outcome).resolves.toEqual({
          status: "unchanged",
          reason: "no-op",
        });
      }
    });
  });

  describe("Reload required", () => {
    it("Reload required refuses Undo and Redo", async () => {
      const session = makeSession();
      session.markReloadRequired(
        { reason: "authority-indeterminate", intentId: 5 },
        { origin: undefined },
      );

      expect(session.canUndoEdit()).toBe(false);
      expect(session.canRedoEdit()).toBe(false);
      for (const execution of [
        session.undoLatestEdit(),
        session.redoLatestEdit(),
      ]) {
        await expect(execution).rejects.toBeInstanceOf(
          SpatialSkeletonReloadRequiredError,
        );
        await expect(execution.outcome).resolves.toMatchObject({
          status: "unchanged",
          reason: "not-started",
        });
      }
    });

    it("Reload required leaves the edit tool's mode, merge anchor and drag", () => {
      const session = makeSession();
      const { editTool } = session;
      editTool.mode.value = "merge";
      editTool.setMergeAnchor(11n);
      editTool.selectedNodeHighlightHidden.value = true;
      editTool.setDraggedPosition(12n, [1, 2, 3]);

      session.markReloadRequired(
        { reason: "authority-indeterminate", intentId: 5 },
        { origin: undefined },
      );

      expect(editTool.mode.value).toBe("edit");
      expect(editTool.mergeAnchorNodeId.value).toBeUndefined();
      expect(editTool.selectedNodeHighlightHidden.value).toBe(false);
      expect(editTool.draggedNode.value).toBeUndefined();
    });

    it("Reload required survives a source reset", () => {
      const session = makeSession();
      session.markReloadRequired(
        { reason: "authority-indeterminate", intentId: 5 },
        { origin: undefined },
      );

      session.clearRuntimeState();

      expect(session.getReloadRequired()).toEqual({
        reason: "authority-indeterminate",
        intentId: 5,
      });
      expect(() => session.assertEditingAllowed()).toThrow(
        SpatialSkeletonReloadRequiredError,
      );
    });

    it("the first cause of Reload required is kept", () => {
      const session = makeSession();
      const cause = new Error("ambiguous transport");
      expect(
        session.markReloadRequired(
          { reason: "authority-indeterminate", intentId: 5, cause },
          { origin: undefined },
        ),
      ).toBe(true);

      expect(
        session.markReloadRequired(
          { reason: "committed-preview-apply-failed", intentId: 9 },
          { origin: undefined },
        ),
      ).toBe(false);

      expect(session.getReloadRequired()).toEqual({
        reason: "authority-indeterminate",
        intentId: 5,
        cause,
      });
    });
  });

  describe("edit previews", () => {
    it("staging an edit leaves other loaded skeletons untouched", () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [11n, [{ nodeId: 1n, segmentId: 11n, position: [1, 2, 3] }]],
        [17n, [{ nodeId: 2n, segmentId: 17n, position: [4, 5, 6] }]],
      ]);
      const untouchedSkeleton = session.store.getSnapshot(17n);
      const untouchedGeneration = session.store.getSegmentGeneration(17n);
      const preview = makePreview(session);
      const segment = preview.getOrCreateSegmentHandle(11n);
      const node = preview.getOrCreateNodeHandle(1n);
      readLoadedSkeleton(session, preview, 11n);
      preview.preparePreview(1, {
        delta: { kind: "move", segment, node, position: [7, 8, 9] },
      });

      preview.stagePreview(1);

      expect(session.store.getNode(1n)?.position).toEqual([7, 8, 9]);
      expect(session.store.getSnapshot(17n)).toBe(untouchedSkeleton);
      expect(session.store.getSegmentGeneration(17n)).toBe(untouchedGeneration);
    });

    it("an edit prepared before a source reset is refused and shows nothing", () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [11n, [{ nodeId: 1n, segmentId: 11n, position: [1, 2, 3] }]],
      ]);
      const preview = makePreview(session);
      const segment = preview.getOrCreateSegmentHandle(11n);
      const node = preview.getOrCreateNodeHandle(1n);
      readLoadedSkeleton(session, preview, 11n);
      preview.preparePreview(1, {
        delta: { kind: "move", segment, node, position: [7, 8, 9] },
      });
      session.clearRuntimeState();
      const displayAfterReset = session.display.snapshot.value;

      expect(() => preview.stagePreview(1)).toThrow(
        SpatialSkeletonEditPreviewError,
      );

      expect(session.store.getNode(1n)).toBeUndefined();
      expect(session.display.snapshot.value).toBe(displayAfterReset);
    });

    it("an edit that would put one node in two skeletons is refused and changes nothing", () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [11n, [{ nodeId: 1n, segmentId: 11n, position: [1, 1, 1] }]],
        [17n, [{ nodeId: 2n, segmentId: 17n, position: [2, 2, 2] }]],
      ]);
      const preview = makePreview(session);
      const segment = preview.getOrCreateSegmentHandle(11n);
      const root = preview.getOrCreateNodeHandle(1n);
      readLoadedSkeleton(session, preview, 11n);
      const skeletonBefore = session.store.getSnapshot(11n);
      const displayBefore = session.display.snapshot.value;
      const added = spatialSkeletonLogicalNode("added");

      preview.preparePreview(1, {
        delta: {
          kind: "add",
          segment,
          node: added,
          parent: root,
          position: [9, 9, 9],
        },
        provisionalBindings: { nodes: [[added, 2n]] },
      });

      expect(() => preview.stagePreview(1)).toThrow(
        "node 2 is present in both segment 17 and segment 11",
      );

      expect(session.store.getSnapshot(11n)).toBe(skeletonBefore);
      expect(session.store.getNode(2n)?.segmentId).toBe(17n);
      expect(session.display.snapshot.value).toBe(displayBefore);
    });

    it("a skeleton an edit deletes stays hidden through eviction", () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [17n, [{ nodeId: 1n, segmentId: 17n, position: [1, 2, 3] }]],
      ]);
      deleteOnlyNode(session, 17n, 1n);

      session.store.evictInactive([]);

      expect(session.display.snapshot.value.removedSegmentIds).toEqual([17n]);
    });

    it("a skeleton an edit deletes shows again once the delete is rolled back", () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [17n, [{ nodeId: 1n, segmentId: 17n, position: [1, 2, 3] }]],
      ]);
      const { preview, prepared } = deleteOnlyNode(session, 17n, 1n);

      preview.rollbackAndReplay({
        rollbackIntents: [
          {
            intentId: 1,
            preview: prepared.preview,
            inversePreview: prepared.inversePreview,
          },
        ],
        replayIntents: [],
      });

      expect(session.display.snapshot.value.removedSegmentIds).toEqual([]);
      expect(session.store.getNode(1n)?.segmentId).toBe(17n);
    });

    it("a skeleton an edit deletes shows again once reloaded", async () => {
      const session = makeSession();
      const skeletonNodes = [
        { nodeId: 1n, segmentId: 17n, position: [1, 2, 3] },
      ];
      session.store.replaceSegmentNodes([[17n, skeletonNodes]]);
      deleteOnlyNode(session, 17n, 1n);

      await session.store.fetchSegmentNodes(
        makeSkeletonLayer(async () => skeletonNodes),
        17n,
      );

      expect(session.display.snapshot.value.removedSegmentIds).toEqual([]);
    });

    it("a source reset forgets a skeleton an edit deleted", () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [17n, [{ nodeId: 1n, segmentId: 17n, position: [1, 2, 3] }]],
      ]);
      deleteOnlyNode(session, 17n, 1n);

      session.clearRuntimeState();

      expect(session.display.snapshot.value.removedSegmentIds).toEqual([]);
    });

    it("a download of a skeleton CATMAID confirms deleted is cancelled, while other downloads continue", async () => {
      const session = makeSession();
      const deletedRead = Promise.withResolvers<readonly SkeletonNode[]>();
      const otherRead = Promise.withResolvers<readonly SkeletonNode[]>();
      const signals = new Map<bigint, AbortSignal>();
      // The reads ignore cancellation, so the deleted skeleton's result still arrives late.
      const layer = makeSkeletonLayer((segmentId, signal) => {
        signals.set(segmentId, signal);
        return (segmentId === 17n ? deletedRead : otherRead).promise;
      });
      const download = session.store.fetchSegmentNodes(layer, 17n);
      const otherDownload = session.store.fetchSegmentNodes(layer, 29n);
      const downloadAborted = expect(download).rejects.toMatchObject({
        name: "AbortError",
      });
      await flushMicrotasks();
      const preview = makePreview(session);
      const segment = preview.getOrCreateSegmentHandle(17n);
      const node = preview.getOrCreateNodeHandle(1n);
      preview.preparePreview(1, {
        delta: { kind: "delete", segment, node },
        inspectionSeed: {
          segments: [
            {
              segment,
              skeleton: createCompleteSkeleton([
                { nodeId: 1n, segmentId: 17n, position: [1, 2, 3] },
              ]),
            },
          ],
          authoritativeBindings: {
            segments: [[segment, 17n]],
            nodes: [[node, 1n]],
          },
          expectedCacheGenerations: generationsOf(session, [17n]),
        },
      });
      preview.stagePreview(1);
      expect(signals.get(17n)?.aborted).toBe(false);

      preview.applyAuthoritative({
        intentId: 1,
        reconciliation: { retiredResources: [node, segment] },
        activePreviews: [],
      });

      await downloadAborted;
      expect(signals.get(29n)?.aborted).toBe(false);
      deletedRead.resolve([
        { nodeId: 1n, segmentId: 17n, position: [1, 2, 3] },
      ]);
      await flushMicrotasks();
      expect(session.store.getNode(1n)).toBeUndefined();
      otherRead.resolve([{ nodeId: 2n, segmentId: 29n, position: [4, 5, 6] }]);
      await expect(otherDownload).resolves.toMatchObject([{ nodeId: 2n }]);
    });

    it("a split-off skeleton is listed as provisional until CATMAID confirms it", () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [
          11n,
          [
            { nodeId: 1n, segmentId: 11n, position: [1, 1, 1] },
            {
              nodeId: 2n,
              segmentId: 11n,
              parentNodeId: 1n,
              position: [2, 2, 2],
            },
          ],
        ],
      ]);
      const preview = makePreview(session);
      const sourceSegment = preview.getOrCreateSegmentHandle(11n);
      preview.getOrCreateNodeHandle(1n);
      const cut = preview.getOrCreateNodeHandle(2n);
      readLoadedSkeleton(session, preview, 11n);
      const downstreamSegment = spatialSkeletonLogicalSegment("split-output");
      preview.preparePreview(1, {
        delta: { kind: "split", sourceSegment, downstreamSegment, node: cut },
        provisionalBindings: { segments: [[downstreamSegment, 1017n]] },
      });
      preview.stagePreview(1);
      expect([...session.display.provisionalSegmentIds]).toEqual([1017n]);

      preview.applyAuthoritative({
        intentId: 1,
        reconciliation: {
          bindings: { segments: [[downstreamSegment, 17n]] },
        },
        activePreviews: [],
      });

      expect([...session.display.provisionalSegmentIds]).toEqual([]);
      expect(session.store.getNode(2n)?.segmentId).toBe(17n);
    });
  });

  describe("cached skeletons", () => {
    it("a source reset forgets loaded skeletons and pending-edit markers", () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [11n, [{ nodeId: 5n, segmentId: 11n, position: [1, 2, 3] }]],
      ]);
      session.display.setPendingEdit({
        intentId: 1,
        kind: "execute",
        descriptor: {
          operation: "reroot",
          segmentIds: [11n],
          logicalNodeHandles: [],
          logicalSegmentHandles: [],
          nodeId: 101n,
          rootNodeId: 101n,
        },
      });
      const notifications = session.store.changed.count;

      expect(session.clearRuntimeState()).toBe(true);
      expect(session.store.getSegmentNodes(11n)).toBeUndefined();
      expect(session.store.getNode(5n)).toBeUndefined();
      expect(session.display.snapshot.value.pendingEdits).toEqual([]);
      expect(session.store.changed.count).toBe(notifications + 1);
    });

    it("evicting inactive skeletons keeps the one an unsaved edit shows", async () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [11n, [{ nodeId: 21n, segmentId: 11n, position: [1, 2, 3] }]],
        [17n, [{ nodeId: 7n, segmentId: 17n, position: [4, 5, 6] }]],
      ]);
      ensureSpatialSkeletonEditQueue(
        { spatialSkeletonEditSession: session },
        makeSource(
          makeUnsavedMoveProvider(session, {
            segmentId: 11n,
            nodeId: 21n,
            position: [7, 8, 9],
          }),
        ),
      );
      await session.executeEdit(makeMoveCommand(), { segments: [] });

      expect(session.store.evictInactive([])).toBe(true);

      expect(session.store.getNode(21n)?.position).toEqual([7, 8, 9]);
      expect(session.store.getSegmentNodes(17n)).toBeUndefined();
      session.dispose();
    });

    it("a skeleton downloaded again while a Move is unsaved still shows the node at its moved position", async () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [11n, [{ nodeId: 21n, segmentId: 11n, position: [1, 2, 3] }]],
      ]);
      ensureSpatialSkeletonEditQueue(
        { spatialSkeletonEditSession: session },
        makeSource(
          makeUnsavedMoveProvider(session, {
            segmentId: 11n,
            nodeId: 21n,
            position: [7, 8, 9],
          }),
        ),
      );
      await session.executeEdit(makeMoveCommand(), { segments: [] });
      expect(session.store.getNode(21n)?.position).toEqual([7, 8, 9]);
      session.store.replaceSegmentNodes([[11n, undefined]]);

      await session.store.fetchSegmentNodes(
        makeSkeletonLayer(async () => [
          { nodeId: 21n, segmentId: 11n, position: [1, 2, 3] },
        ]),
        11n,
      );

      expect(session.store.getNode(21n)?.position).toEqual([7, 8, 9]);
      session.dispose();
    });

    it("a Move still shows when another skeleton finishes downloading while the Move is prepared", async () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [11n, [{ nodeId: 21n, segmentId: 11n, position: [1, 2, 3] }]],
      ]);
      const otherRead = Promise.withResolvers<readonly SkeletonNode[]>();
      const otherDownload = session.store.fetchSegmentNodes(
        makeSkeletonLayer(() => otherRead.promise),
        17n,
      );
      ensureSpatialSkeletonEditQueue(
        { spatialSkeletonEditSession: session },
        makeSource(
          makeMoveProviderHeldWhilePrepared(
            session,
            { segmentId: 11n, nodeId: 21n, position: [7, 8, 9] },
            () => {
              otherRead.resolve([
                { nodeId: 7n, segmentId: 17n, position: [4, 5, 6] },
              ]);
              return otherDownload;
            },
          ),
        ),
      );

      await session.executeEdit(makeMoveCommand(), { segments: [] });

      expect(session.store.getNode(7n)?.position).toEqual([4, 5, 6]);
      expect(session.store.getNode(21n)?.position).toEqual([7, 8, 9]);
      session.dispose();
    });

    it("a Move still shows when another edit's marker appears while the Move is prepared", async () => {
      const session = makeSession();
      session.store.replaceSegmentNodes([
        [11n, [{ nodeId: 21n, segmentId: 11n, position: [1, 2, 3] }]],
      ]);
      ensureSpatialSkeletonEditQueue(
        { spatialSkeletonEditSession: session },
        makeSource(
          makeMoveProviderHeldWhilePrepared(
            session,
            { segmentId: 11n, nodeId: 21n, position: [7, 8, 9] },
            async () => {
              session.display.setPendingEdit({
                intentId: 99,
                kind: "execute",
                descriptor: {
                  operation: "reroot",
                  segmentIds: [11n],
                  logicalNodeHandles: [],
                  logicalSegmentHandles: [],
                  nodeId: 21n,
                  rootNodeId: 21n,
                },
              });
            },
          ),
        ),
      );

      await session.executeEdit(makeMoveCommand(), { segments: [] });

      expect(session.store.getNode(21n)?.position).toEqual([7, 8, 9]);
      expect(
        session.display.snapshot.value.pendingEdits.map(
          ({ intentId }) => intentId,
        ),
      ).toEqual([99]);
      session.dispose();
    });
  });
});
