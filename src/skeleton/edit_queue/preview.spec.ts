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

import type { SkeletonNode, SkeletonVector } from "#src/skeleton/api.js";
import type { SpatialSkeletonPendingEdit } from "#src/skeleton/edit/spatial_skeleton_edit_display.js";
import {
  SpatialSkeletonEditSession,
  SpatialSkeletonSessionPreviewTarget,
} from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type { SpatialSkeletonPreviewIntentDelta } from "#src/skeleton/edit_queue/api.js";
import { createCompleteSkeleton } from "#src/skeleton/edit_queue/complete_skeleton.js";
import { SpatialSkeletonEditPreviewError } from "#src/skeleton/edit_queue/edit_errors.js";
import {
  spatialSkeletonLogicalNode,
  spatialSkeletonLogicalSegment,
} from "#src/skeleton/edit_queue/logical_id_map.js";
import type { SpatialSkeletonEditPreviewOptions } from "#src/skeleton/edit_queue/preview.js";
import { SpatialSkeletonEditPreview } from "#src/skeleton/edit_queue/preview.js";
import type { SpatialSkeletonResolvedPreviewUiHints } from "#src/skeleton/edit_queue/preview_ui_hints.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import { bigintCompare } from "#src/util/bigint.js";

function node(
  nodeId: bigint,
  segmentId: bigint,
  parentNodeId?: bigint,
  position: readonly number[] = [0, 0, 0],
  options: Partial<SkeletonNode> = {},
): SkeletonNode {
  return { nodeId, segmentId, parentNodeId, position, ...options };
}

function makeSession() {
  return new SpatialSkeletonEditSession(new CompleteSkeletonStore());
}

function previewTargetOf(session: SpatialSkeletonEditSession) {
  return new SpatialSkeletonSessionPreviewTarget(
    session.store,
    session.display,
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

function makeFixture(options: SpatialSkeletonEditPreviewOptions = {}) {
  const session = makeSession();
  session.store.replaceSegmentNodes([
    [
      10n,
      [
        node(1n, 10n, undefined, [1, 1, 1]),
        node(2n, 10n, 1n, [2, 2, 2]),
        node(3n, 10n, 1n, [3, 3, 3]),
      ],
    ],
  ]);
  const auxiliaryErrors = vi.fn();
  const preview = new SpatialSkeletonEditPreview(previewTargetOf(session), {
    onAuxiliaryError: auxiliaryErrors,
    ...options,
  });
  const segment = preview.getOrCreateSegmentHandle(10n);
  const nodes = {
    root: preview.getOrCreateNodeHandle(1n),
    first: preview.getOrCreateNodeHandle(2n),
    second: preview.getOrCreateNodeHandle(3n),
    added: spatialSkeletonLogicalNode("added"),
    missing: spatialSkeletonLogicalNode("missing"),
  };
  const baselineSkeleton = session.store.getSnapshot(10n)!;
  preview.applyAuthoritativeRead(
    [{ segmentId: 10n, snapshot: baselineSkeleton }],
    { expectedGenerations: generationsOf(session, [10n]) },
  );
  return {
    session,
    segment,
    nodes,
    baselineSkeleton,
    preview,
    auxiliaryErrors,
  };
}

function makeMovePreview(
  segment: ReturnType<typeof spatialSkeletonLogicalSegment>,
  nodeHandle: ReturnType<typeof spatialSkeletonLogicalNode>,
  position: readonly number[],
): SpatialSkeletonPreviewIntentDelta {
  return {
    delta: { kind: "move", segment, node: nodeHandle, position },
  };
}

function makeIntentPreview(
  intentId: number,
  prepared: ReturnType<SpatialSkeletonEditPreview["preparePreview"]>,
) {
  return {
    intentId,
    preview: prepared.preview,
    inversePreview: prepared.inversePreview,
  };
}

function makePendingReroot(intentId: number): SpatialSkeletonPendingEdit {
  return {
    intentId,
    kind: "execute",
    descriptor: {
      operation: "reroot",
      segmentIds: [10n],
      logicalNodeHandles: [],
      logicalSegmentHandles: [],
      nodeId: 2n,
      rootNodeId: 2n,
    },
  };
}

function makeTwoSkeletonMerge(session: SpatialSkeletonEditSession) {
  session.store.replaceSegmentNodes([
    [11n, [node(101n, 11n), node(102n, 11n, 101n)]],
    [17n, [node(201n, 17n), node(202n, 17n, 201n)]],
  ]);
  const preview = new SpatialSkeletonEditPreview(previewTargetOf(session));
  const firstSegment = preview.getOrCreateSegmentHandle(11n);
  const secondSegment = preview.getOrCreateSegmentHandle(17n);
  const firstRoot = preview.getOrCreateNodeHandle(101n);
  const firstEndpoint = preview.getOrCreateNodeHandle(102n);
  const secondRoot = preview.getOrCreateNodeHandle(201n);
  const secondChild = preview.getOrCreateNodeHandle(202n);
  const prepared = preview.preparePreview(1, {
    delta: {
      kind: "merge",
      firstSegment,
      secondSegment,
      resultSegment: firstSegment,
      firstNode: firstEndpoint,
      secondNode: secondRoot,
    },
    inspectionSeed: {
      segments: [
        { segment: firstSegment, skeleton: session.store.getSnapshot(11n)! },
        { segment: secondSegment, skeleton: session.store.getSnapshot(17n)! },
      ],
      authoritativeBindings: {
        segments: [
          [firstSegment, 11n],
          [secondSegment, 17n],
        ],
        nodes: [
          [firstRoot, 101n],
          [firstEndpoint, 102n],
          [secondRoot, 201n],
          [secondChild, 202n],
        ],
      },
      expectedCacheGenerations: generationsOf(session, [11n, 17n]),
    },
  });
  return {
    preview,
    prepared,
    firstSegment,
    secondSegment,
    firstEndpoint,
    secondRoot,
  };
}

function makeOneNodeSkeleton() {
  const session = makeSession();
  session.store.replaceSegmentNodes([
    [10n, [node(1n, 10n, undefined, [1, 2, 3])]],
  ]);
  const baselineSkeleton = session.store.getSnapshot(10n)!;
  const preview = new SpatialSkeletonEditPreview(previewTargetOf(session));
  const segment = preview.getOrCreateSegmentHandle(10n);
  const root = preview.getOrCreateNodeHandle(1n);
  preview.applyAuthoritativeRead(
    [{ segmentId: 10n, snapshot: baselineSkeleton }],
    { expectedGenerations: generationsOf(session, [10n]) },
  );
  return { session, preview, segment, root };
}

describe("SpatialSkeletonEditPreview", () => {
  it("deleting the last node removes its skeleton", () => {
    const { session, preview, segment, root } = makeOneNodeSkeleton();

    preview.preparePreview(1, {
      delta: { kind: "delete", segment, node: root },
    });
    preview.stagePreview(1);

    expect(session.store.getSegmentNodes(10n)).toBeUndefined();
    expect(session.display.snapshot.value.removedSegmentIds).toEqual([10n]);
  });

  it("a fresh read of a deleted skeleton does not show its node beside the Undo that restores it", () => {
    const { session, preview, segment, root } = makeOneNodeSkeleton();
    const deletion = preview.preparePreview(1, {
      delta: { kind: "delete", segment, node: root },
    });
    preview.stagePreview(1);
    preview.preparePreview(2, {
      delta: deletion.inversePreview,
      provisionalBindings: {
        segments: [[segment, 1010n]],
        nodes: [[root, 1001n]],
      },
    });
    preview.stagePreview(2);

    expect(
      preview.applyAuthoritativeRead(
        [
          {
            segmentId: 10n,
            snapshot: createCompleteSkeleton([
              node(1n, 10n, undefined, [1, 2, 3]),
            ]),
          },
        ],
        { expectedGenerations: generationsOf(session, [10n]) },
      ),
    ).toBe(true);

    expect(session.store.getNode(1n)).toBeUndefined();
    expect(session.store.getNode(1001n)).toMatchObject({
      segmentId: 1010n,
      position: [1, 2, 3],
    });
  });

  it("after CATMAID confirms a delete and its Undo, the restored node shows under CATMAID's ids", () => {
    const { session, preview, segment, root } = makeOneNodeSkeleton();
    const deletion = preview.preparePreview(1, {
      delta: { kind: "delete", segment, node: root },
    });
    preview.stagePreview(1);
    const restoration = preview.preparePreview(2, {
      delta: deletion.inversePreview,
      provisionalBindings: {
        segments: [[segment, 1010n]],
        nodes: [[root, 1001n]],
      },
    });
    preview.stagePreview(2);

    preview.applyAuthoritative({
      intentId: 1,
      reconciliation: { retiredResources: [root, segment] },
      activePreviews: [makeIntentPreview(2, restoration)],
    });
    expect(session.store.getNode(1001n)).toMatchObject({ segmentId: 1010n });

    preview.applyAuthoritative({
      intentId: 2,
      reconciliation: {
        bindings: { segments: [[segment, 20n]], nodes: [[root, 2n]] },
      },
      activePreviews: [],
    });
    expect(session.store.getNode(1001n)).toBeUndefined();
    expect(session.store.getNode(2n)).toMatchObject({
      segmentId: 20n,
      position: [1, 2, 3],
    });
  });

  it("looking up the same node ids again gives the same handles", () => {
    const preview = new SpatialSkeletonEditPreview(
      previewTargetOf(makeSession()),
    );
    const known = preview.getOrCreateNodeHandle(11n);

    const handles = preview.getOrCreateNodeHandles([11n, 12n, 12n, 13n]);
    expect([...handles.keys()]).toEqual([11n, 12n, 13n]);
    expect(handles.get(11n)).toEqual(known);

    const repeated = preview.getOrCreateNodeHandles([13n, 11n, 12n]);
    expect(repeated.get(11n)).toBe(handles.get(11n));
    expect(repeated.get(12n)).toBe(handles.get(12n));
    expect(repeated.get(13n)).toBe(handles.get(13n));
  });

  it("an edit still shows when other ids were looked up between its prepare and stage", () => {
    const { preview, session, segment, nodes } = makeFixture();
    preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 21, 22]),
    );
    const laterNode = preview.getOrCreateNodeHandle(20n);
    const laterSegment = preview.getOrCreateSegmentHandle(30n);

    preview.stagePreview(1);

    expect(preview.resolveNode(laterNode)).toBe(20n);
    expect(preview.resolveSegment(laterSegment)).toBe(30n);
    expect(session.store.getNode(2n)?.position).toEqual([20, 21, 22]);
  });

  it("looking up the merged-away skeleton's id after a merge gives the surviving skeleton", () => {
    const session = makeSession();
    const { preview, firstSegment, secondSegment } =
      makeTwoSkeletonMerge(session);
    preview.stagePreview(1);
    preview.applyAuthoritative({
      intentId: 1,
      reconciliation: {
        bindings: {
          segments: [
            [firstSegment, 17n],
            [secondSegment, 17n],
          ],
        },
      },
      activePreviews: [],
    });

    const mergedAway = preview.getOrCreateSegmentHandle(11n);

    expect(mergedAway).toBe(firstSegment);
    expect(preview.resolveSegment(mergedAway)).toBe(17n);
  });

  it("showing a merge removes the merged-away skeleton and attaches its nodes to the survivor", () => {
    const session = makeSession();
    const { preview } = makeTwoSkeletonMerge(session);

    preview.stagePreview(1);

    expect(session.store.getSnapshot(17n)).toBeUndefined();
    expect(session.store.getNode(201n)).toMatchObject({
      segmentId: 11n,
      parentNodeId: 102n,
    });
  });

  it("the preview kept for Undo does not hold the skeletons the edit was prepared from, and the edit still shows", () => {
    const session = makeSession();
    const { preview, prepared } = makeTwoSkeletonMerge(session);
    const reported: unknown[] = [];
    preview.subscribeIntentPreviews((intentPreviews) => {
      reported.push(...intentPreviews.map(({ preview }) => preview));
    });

    preview.stagePreview(1);

    expect(reported).not.toHaveLength(0);
    for (const kept of [prepared.preview, ...reported]) {
      expect(kept).not.toHaveProperty("inspectionSeed");
    }
    expect(session.store.getNode(201n)).toMatchObject({
      segmentId: 11n,
      parentNodeId: 102n,
    });
  });

  it("a second edit on a skeleton not yet saved shows both nodes", () => {
    const session = makeSession();
    const preview = new SpatialSkeletonEditPreview(previewTargetOf(session));
    const segment = spatialSkeletonLogicalSegment("provisional-root-segment");
    const root = spatialSkeletonLogicalNode("provisional-root");
    const child = spatialSkeletonLogicalNode("provisional-child");
    preview.preparePreview(1, {
      delta: {
        kind: "add",
        segment,
        node: root,
        parent: undefined,
        position: [1, 2, 3],
      },
      provisionalBindings: {
        segments: [[segment, 1002n]],
        nodes: [[root, 1001n]],
      },
    });
    preview.stagePreview(1);
    preview.preparePreview(2, {
      delta: {
        kind: "add",
        segment,
        node: child,
        parent: root,
        position: [4, 5, 6],
      },
      provisionalBindings: { nodes: [[child, 1003n]] },
      inspectionSeed: {
        segments: [{ segment, skeleton: session.store.getSnapshot(1002n)! }],
        authoritativeBindings: {
          segments: [[segment, 1002n]],
          nodes: [[root, 1001n]],
        },
        expectedCacheGenerations: generationsOf(session, [1002n]),
      },
    });

    preview.stagePreview(2);

    expect(
      session.store.getSegmentNodes(1002n)?.map(({ nodeId }) => nodeId),
    ).toEqual([1001n, 1003n]);
  });

  it("staging an edit shows it and clears its pending marker in one redraw", () => {
    const { session, segment, nodes, preview } = makeFixture();
    session.display.setPendingEdit(makePendingReroot(1));
    const redraws: Array<{
      readonly nodePosition: SkeletonVector | undefined;
      readonly pendingEdits: number;
    }> = [];
    session.display.snapshot.changed.add(() => {
      redraws.push({
        nodePosition: session.store.getNode(2n)?.position,
        pendingEdits: session.display.snapshot.value.pendingEdits.length,
      });
    });
    preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 21, 22]),
    );
    expect(session.store.getNode(2n)?.position).toEqual([2, 2, 2]);

    preview.stagePreview(1);

    expect(redraws).toEqual([{ nodePosition: [20, 21, 22], pendingEdits: 0 }]);
  });

  it("an edit planned before an earlier edit was confirmed still shows", () => {
    const { session, segment, nodes, preview } = makeFixture();
    preview.preparePreview(1, {
      delta: {
        kind: "node-attributes",
        segment,
        node: nodes.first,
        changes: { description: "first" },
      },
    });
    preview.stagePreview(1);
    const generationBeforeConfirmation =
      session.store.getSegmentGeneration(10n);
    const skeletonBeforeConfirmation = session.store.getSnapshot(10n)!;
    preview.applyAuthoritative({
      intentId: 1,
      reconciliation: {},
      activePreviews: [],
    });
    preview.preparePreview(2, {
      delta: {
        kind: "node-attributes",
        segment,
        node: nodes.first,
        changes: { description: "second" },
      },
      inspectionSeed: {
        segments: [{ segment, skeleton: skeletonBeforeConfirmation }],
        authoritativeBindings: {},
        expectedCacheGenerations: new Map([
          [10n, generationBeforeConfirmation],
        ]),
      },
    });

    preview.stagePreview(2);

    expect(session.store.getNode(2n)?.description).toBe("second");
  });

  it("an edit stays shown and the error is reported when a listener throws", () => {
    const { session, segment, nodes, preview, auxiliaryErrors } = makeFixture();
    session.display.setPendingEdit(makePendingReroot(1));
    const notifications: Array<{
      readonly listener: "display" | "nodes";
      readonly nodePosition: SkeletonVector | undefined;
      readonly pendingEdits: number;
    }> = [];
    const record = (listener: "display" | "nodes") => () => {
      notifications.push({
        listener,
        nodePosition: session.store.getNode(2n)?.position,
        pendingEdits: session.display.snapshot.value.pendingEdits.length,
      });
    };
    session.display.snapshot.changed.add(record("display"));
    session.store.changed.add(record("nodes"));
    const displayListenerFailure = new Error("display listener failed");
    session.display.snapshot.changed.add(() => {
      throw displayListenerFailure;
    });
    const nodeListenerFailure = new Error("node listener failed");
    session.store.changed.add(() => {
      throw nodeListenerFailure;
    });
    preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 21, 22]),
    );

    preview.stagePreview(1);

    expect(notifications).toEqual([
      { listener: "display", nodePosition: [20, 21, 22], pendingEdits: 0 },
      { listener: "nodes", nodePosition: [20, 21, 22], pendingEdits: 0 },
    ]);
    expect(auxiliaryErrors).toHaveBeenCalledWith(displayListenerFailure);
    expect(auxiliaryErrors).toHaveBeenCalledWith(nodeListenerFailure);
  });

  it("an edit CATMAID adjusts shows CATMAID's value, and its Undo restores the original", () => {
    const { session, segment, nodes, preview } = makeFixture();
    preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    preview.stagePreview(1);

    const finalized = preview.applyAuthoritative({
      intentId: 1,
      reconciliation: {
        finalizedPreviewDelta: {
          kind: "move",
          segment,
          node: nodes.first,
          position: [15, 15, 15],
        },
      },
      activePreviews: [],
    });
    expect(session.store.getNode(2n)?.position).toEqual([15, 15, 15]);

    preview.preparePreview(2, { delta: finalized.inversePreview });
    preview.stagePreview(2);
    expect(session.store.getNode(2n)?.position).toEqual([2, 2, 2]);
  });

  it("rolling back an earlier edit keeps a later edit shown, in one redraw", () => {
    const { session, segment, nodes, preview } = makeFixture();
    const first = preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    preview.stagePreview(1);
    preview.preparePreview(
      2,
      makeMovePreview(segment, nodes.second, [30, 30, 30]),
    );
    preview.stagePreview(2);
    const redraws: Array<readonly [SkeletonVector, SkeletonVector]> = [];
    session.display.snapshot.changed.add(() => {
      redraws.push([
        session.store.getNode(2n)!.position,
        session.store.getNode(3n)!.position,
      ]);
    });

    preview.rollbackAndReplay({
      rollbackIntents: [makeIntentPreview(1, first)],
      replayIntents: [],
    });

    expect(redraws).toEqual([
      [
        [2, 2, 2],
        [30, 30, 30],
      ],
    ]);
  });

  it("counts the nodes of each skeleton that Undo history keeps, and only while an edit to it is kept or shown", () => {
    const { segment, nodes, preview } = makeFixture();
    const prepared = preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    expect(
      preview.countRetainedHistoryNodes([prepared.preview, prepared.preview]),
    ).toBe(3);
    expect(preview.countRetainedHistoryNodes([])).toBe(0);

    preview.stagePreview(1);
    expect(preview.countRetainedHistoryNodes([])).toBe(3);
  });

  it("an edit dropped from Undo history still rolls back if CATMAID rejects it", () => {
    const { session, segment, nodes, preview } = makeFixture();
    const prepared = preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    preview.stagePreview(1);
    preview.setRetainedHistoryPreviews([]);

    preview.rollbackAndReplay({
      rollbackIntents: [makeIntentPreview(1, prepared)],
      replayIntents: [],
    });

    expect(session.store.getNode(2n)?.position).toEqual([2, 2, 2]);
  });

  it("a new node switches to its CATMAID id in one redraw, and a later edit follows it", () => {
    const { session, segment, nodes, preview } = makeFixture();
    preview.preparePreview(1, {
      delta: {
        kind: "add",
        segment,
        node: nodes.added,
        parent: nodes.root,
        position: [4, 4, 4],
      },
      provisionalBindings: { nodes: [[nodes.added, 1001n]] },
    });
    preview.stagePreview(1);
    expect(session.store.getNode(1001n)?.position).toEqual([4, 4, 4]);
    expect(session.display.snapshot.value.provisionalNodeIds).toEqual([1001n]);
    const laterMove = preview.preparePreview(
      2,
      makeMovePreview(segment, nodes.added, [8, 8, 8]),
    );
    preview.stagePreview(2);
    const redraws: Array<{
      readonly ids: readonly bigint[];
      readonly provisional: readonly bigint[];
    }> = [];
    session.display.snapshot.changed.add(() => {
      redraws.push({
        ids: session.store
          .getSegmentNodes(10n)!
          .map(({ nodeId }) => nodeId)
          .sort(bigintCompare),
        provisional: session.display.snapshot.value.provisionalNodeIds,
      });
    });

    preview.applyAuthoritative({
      intentId: 1,
      reconciliation: { bindings: { nodes: [[nodes.added, 9n]] } },
      activePreviews: [makeIntentPreview(2, laterMove)],
    });

    expect(redraws).toEqual([{ ids: [1n, 2n, 3n, 9n], provisional: [] }]);
    expect(session.store.getNode(9n)?.position).toEqual([8, 8, 8]);
    expect(preview.resolveNode(nodes.added)).toBe(9n);
  });

  it("selection moves to an added node once the node is shown", () => {
    const shownHints: Array<{
      readonly hints: SpatialSkeletonResolvedPreviewUiHints;
      readonly nodePosition: SkeletonVector | undefined;
    }> = [];
    const { session, segment, nodes, preview } = makeFixture({
      uiHints: {
        apply: (hints) =>
          shownHints.push({
            hints,
            nodePosition: session.store.getNode(1001n)?.position,
          }),
      },
    });
    preview.preparePreview(1, {
      delta: {
        kind: "add",
        segment,
        node: nodes.added,
        parent: nodes.root,
        position: [4, 4, 4],
      },
      provisionalBindings: { nodes: [[nodes.added, 1001n]] },
      uiHints: {
        selectedNode: {
          kind: "select",
          node: nodes.added,
          segment,
          position: [4, 4, 4],
          moveView: true,
        },
      },
    });

    preview.stagePreview(1);

    expect(shownHints).toEqual([
      {
        hints: expect.objectContaining({
          selectedNode: expect.objectContaining({
            kind: "select",
            nodeId: 1001n,
            segmentId: 10n,
          }),
        }),
        nodePosition: [4, 4, 4],
      },
    ]);
  });

  it("a failing selection update leaves the edit shown and reports the error", () => {
    const { session, segment, nodes, preview, auxiliaryErrors } = makeFixture({
      uiHints: {
        apply: () => {
          throw new Error("selection UI unavailable");
        },
      },
    });
    preview.preparePreview(1, {
      delta: {
        kind: "add",
        segment,
        node: nodes.added,
        parent: nodes.root,
        position: [4, 4, 4],
      },
      provisionalBindings: { nodes: [[nodes.added, 1001n]] },
      uiHints: {
        selectedNode: {
          kind: "select",
          node: nodes.added,
          segment,
          moveView: true,
        },
      },
    });

    preview.stagePreview(1);

    expect(session.store.getNode(1001n)?.position).toEqual([4, 4, 4]);
    expect(auxiliaryErrors).toHaveBeenCalledWith(
      expect.objectContaining({ message: "selection UI unavailable" }),
    );
  });

  it("a split-off skeleton is made visible under the id it has on screen", () => {
    const applyHints = vi.fn();
    const { segment, nodes, preview } = makeFixture({
      uiHints: { apply: applyHints },
    });
    const downstreamSegment = spatialSkeletonLogicalSegment("split-output");
    preview.preparePreview(1, {
      delta: {
        kind: "split",
        sourceSegment: segment,
        downstreamSegment,
        node: nodes.first,
      },
      provisionalBindings: { segments: [[downstreamSegment, 1002n]] },
      uiHints: {
        segmentVisibility: [
          {
            segment: downstreamSegment,
            visible: true,
            unlessHiddenSegmentsDrawn: true,
          },
        ],
      },
    });

    preview.stagePreview(1);

    expect(applyHints).toHaveBeenCalledWith(
      expect.objectContaining({
        segmentVisibility: [
          expect.objectContaining({
            segmentId: 1002n,
            unlessHiddenSegmentsDrawn: true,
          }),
        ],
      }),
    );
  });

  it("rolling back a split restores the visibility and star of the skeleton as they were before", () => {
    const applyHints = vi.fn();
    let visibilityState = {
      visible: false,
      temporaryVisible: true,
      starred: true,
    };
    const { segment, nodes, preview } = makeFixture({
      uiHints: {
        apply: applyHints,
        readSegmentVisibilityState: () => visibilityState,
      },
    });
    const downstreamSegment = spatialSkeletonLogicalSegment("split-output");
    const prepared = preview.preparePreview(1, {
      delta: {
        kind: "split",
        sourceSegment: segment,
        downstreamSegment,
        node: nodes.first,
      },
      provisionalBindings: { segments: [[downstreamSegment, 1002n]] },
      rollbackUiHints: {
        segmentVisibility: [
          { segment, visible: true, restoreVisibilityState: true },
        ],
      },
    });
    preview.stagePreview(1);
    visibilityState = {
      visible: true,
      temporaryVisible: false,
      starred: false,
    };
    applyHints.mockClear();

    preview.rollbackAndReplay({
      rollbackIntents: [makeIntentPreview(1, prepared)],
      replayIntents: [],
    });

    expect(applyHints).toHaveBeenCalledWith(
      expect.objectContaining({
        segmentVisibility: [
          expect.objectContaining({
            segmentId: 10n,
            visible: false,
            temporaryVisible: true,
            starred: true,
          }),
        ],
      }),
    );
  });

  it("a rejected new node is deselected by the id it had on screen", () => {
    const applyHints = vi.fn();
    const { session, preview } = makeFixture({
      uiHints: { apply: applyHints },
    });
    const createdSegment = spatialSkeletonLogicalSegment("rollback-segment");
    const createdRoot = spatialSkeletonLogicalNode("rollback-root");
    const prepared = preview.preparePreview(1, {
      delta: {
        kind: "add",
        segment: createdSegment,
        node: createdRoot,
        parent: undefined,
        position: [4, 4, 4],
      },
      provisionalBindings: {
        nodes: [[createdRoot, 1001n]],
        segments: [[createdSegment, 1002n]],
      },
      rollbackUiHints: {
        segmentVisibility: [
          { segment: createdSegment, visible: false, deselect: true },
        ],
        selectedNode: { kind: "clear" },
      },
    });
    preview.stagePreview(1);

    preview.rollbackAndReplay({
      rollbackIntents: [makeIntentPreview(1, prepared)],
      replayIntents: [],
    });

    expect(applyHints).toHaveBeenCalledWith(
      expect.objectContaining({
        segmentVisibility: [
          expect.objectContaining({ segmentId: 1002n, visible: false }),
        ],
        selectedNode: { kind: "clear" },
      }),
    );
    expect(preview.resolveSegment(createdSegment)).toBeUndefined();
    expect(session.store.getNode(1001n)).toBeUndefined();
  });

  it("rolling back the same edit twice changes the screen and selection once", () => {
    const applyHints = vi.fn();
    const { session, preview, auxiliaryErrors } = makeFixture({
      uiHints: { apply: applyHints },
    });
    const createdSegment = spatialSkeletonLogicalSegment(
      "repeated-rollback-segment",
    );
    const createdRoot = spatialSkeletonLogicalNode("repeated-rollback-root");
    const prepared = preview.preparePreview(1, {
      delta: {
        kind: "add",
        segment: createdSegment,
        node: createdRoot,
        parent: undefined,
        position: [4, 4, 4],
      },
      provisionalBindings: {
        nodes: [[createdRoot, 1001n]],
        segments: [[createdSegment, 1002n]],
      },
      rollbackUiHints: {
        segmentVisibility: [
          { segment: createdSegment, visible: false, deselect: true },
        ],
      },
    });
    preview.stagePreview(1);
    applyHints.mockClear();
    const redraws = vi.fn();
    session.display.snapshot.changed.add(redraws);

    preview.rollbackAndReplay({
      rollbackIntents: [makeIntentPreview(1, prepared)],
      replayIntents: [],
    });
    preview.rollbackAndReplay({
      rollbackIntents: [makeIntentPreview(1, prepared)],
      replayIntents: [],
    });

    expect(session.store.getNode(1001n)).toBeUndefined();
    expect(redraws).toHaveBeenCalledOnce();
    expect(applyHints).toHaveBeenCalledOnce();
    expect(auxiliaryErrors).not.toHaveBeenCalled();
  });

  it("selection moves to CATMAID's ids of a new node and skeleton once they are shown", () => {
    const shownHints: Array<{
      readonly hints: SpatialSkeletonResolvedPreviewUiHints;
      readonly provisionalNodeShown: boolean;
      readonly confirmedNodeShown: boolean;
    }> = [];
    const { session, preview } = makeFixture({
      uiHints: {
        apply: (hints) =>
          shownHints.push({
            hints,
            provisionalNodeShown: session.store.getNode(1001n) !== undefined,
            confirmedNodeShown: session.store.getNode(9n) !== undefined,
          }),
      },
    });
    const createdSegment = spatialSkeletonLogicalSegment("created-segment");
    const createdRoot = spatialSkeletonLogicalNode("created-root");
    preview.preparePreview(1, {
      delta: {
        kind: "add",
        segment: createdSegment,
        node: createdRoot,
        parent: undefined,
        position: [4, 4, 4],
      },
      provisionalBindings: {
        nodes: [[createdRoot, 1001n]],
        segments: [[createdSegment, 1002n]],
      },
    });
    preview.stagePreview(1);
    shownHints.length = 0;

    preview.applyAuthoritative({
      intentId: 1,
      reconciliation: {
        bindings: {
          nodes: [[createdRoot, 9n]],
          segments: [[createdSegment, 19n]],
        },
      },
      activePreviews: [],
    });

    expect(shownHints).toEqual([
      {
        hints: expect.objectContaining({
          nodeIdRemappings: new Map([[1001n, 9n]]),
          segmentIdRemappings: new Map([[1002n, 19n]]),
        }),
        provisionalNodeShown: false,
        confirmedNodeShown: true,
      },
    ]);
    expect(session.store.getNode(9n)).toMatchObject({ segmentId: 19n });
  });

  it("after a merge is confirmed, a late read of the merged-away skeleton does not bring it back", () => {
    const session = makeSession();
    const { preview, firstSegment, secondSegment } =
      makeTwoSkeletonMerge(session);
    preview.stagePreview(1);
    const generationsAfterMerge = generationsOf(session, [17n]);
    preview.applyAuthoritative({
      intentId: 1,
      reconciliation: {
        retiredSegmentIds: [17n],
        bindings: {
          segments: [
            [firstSegment, 11n],
            [secondSegment, 11n],
          ],
        },
      },
      activePreviews: [],
    });
    expect(preview.resolveSegment(secondSegment)).toBe(11n);

    expect(
      preview.applyAuthoritativeRead(
        [
          {
            segmentId: 17n,
            snapshot: createCompleteSkeleton([
              node(201n, 17n),
              node(202n, 17n, 201n),
            ]),
          },
        ],
        { expectedGenerations: generationsAfterMerge },
      ),
    ).toBe(false);

    expect(session.store.getSnapshot(17n)).toBeUndefined();
    expect(session.store.getNode(201n)).toMatchObject({
      segmentId: 11n,
      parentNodeId: 102n,
    });
  });

  it("a late read of the merged-away skeleton is refused after the survivor was evicted", () => {
    const session = makeSession();
    const { preview, firstSegment, secondSegment } =
      makeTwoSkeletonMerge(session);
    preview.stagePreview(1);
    const generationsAfterMerge = generationsOf(session, [17n]);
    preview.applyAuthoritative({
      intentId: 1,
      reconciliation: {
        retiredSegmentIds: [17n],
        bindings: {
          segments: [
            [firstSegment, 11n],
            [secondSegment, 11n],
          ],
        },
      },
      activePreviews: [],
    });
    session.store.evictInactive([]);

    expect(
      preview.applyAuthoritativeRead(
        [
          {
            segmentId: 17n,
            snapshot: createCompleteSkeleton([
              node(201n, 17n),
              node(202n, 17n, 201n),
            ]),
          },
        ],
        { expectedGenerations: generationsAfterMerge },
      ),
    ).toBe(false);

    expect(session.store.getNode(201n)).toBeUndefined();
  });

  it("an Undo of a merge, pending when the merge is confirmed, shows the restored skeleton and then CATMAID's id", () => {
    const session = makeSession();
    const { preview, prepared, firstSegment, secondSegment } =
      makeTwoSkeletonMerge(session);
    preview.stagePreview(1);
    const undo = {
      intentId: 2,
      preview: {
        delta: prepared.inversePreview,
        provisionalBindings: { segments: [[secondSegment, 1017n]] },
      } satisfies SpatialSkeletonPreviewIntentDelta,
      inversePreview: prepared.preview.delta,
    };

    preview.applyAuthoritative({
      intentId: 1,
      reconciliation: {
        retiredSegmentIds: [17n],
        bindings: {
          segments: [
            [firstSegment, 11n],
            [secondSegment, 11n],
          ],
        },
      },
      activePreviews: [undo],
    });
    expect(session.store.getNode(201n)).toMatchObject({
      segmentId: 1017n,
      parentNodeId: undefined,
    });

    preview.applyAuthoritative({
      intentId: 2,
      reconciliation: { bindings: { segments: [[secondSegment, 27n]] } },
      activePreviews: [],
    });
    expect(session.store.getSegmentNodes(1017n)).toBeUndefined();
    expect(session.store.getNode(201n)).toMatchObject({
      segmentId: 27n,
      parentNodeId: undefined,
    });
    expect(session.store.getNode(202n)).toMatchObject({
      segmentId: 27n,
      parentNodeId: 201n,
    });
    expect(preview.resolveSegment(firstSegment)).toBe(11n);
  });

  it("a merge where CATMAID kept the other skeleton shows CATMAID's result", () => {
    const session = makeSession();
    const { preview, firstSegment, secondSegment, firstEndpoint, secondRoot } =
      makeTwoSkeletonMerge(session);
    preview.stagePreview(1);

    preview.applyAuthoritative({
      intentId: 1,
      reconciliation: {
        bindings: {
          segments: [
            [firstSegment, 17n],
            [secondSegment, 17n],
          ],
        },
        finalizedPreviewDelta: {
          kind: "merge",
          firstSegment: secondSegment,
          secondSegment: firstSegment,
          resultSegment: secondSegment,
          firstNode: secondRoot,
          secondNode: firstEndpoint,
        },
      },
      activePreviews: [],
    });

    expect(session.store.getSnapshot(11n)).toBeUndefined();
    expect(session.store.getNode(102n)).toMatchObject({
      segmentId: 17n,
      parentNodeId: 201n,
    });
    expect(session.store.getNode(201n)).toMatchObject({
      segmentId: 17n,
      parentNodeId: undefined,
    });
  });

  it("an edit built on skeleton data that changed since is refused and nothing on screen changes", () => {
    const { session, segment, nodes, preview } = makeFixture();
    session.display.setPendingEdit(makePendingReroot(1));
    preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    session.store.replaceSegmentNodes([
      [
        10n,
        [node(1n, 10n, undefined, [1, 1, 1]), node(2n, 10n, 1n, [99, 99, 99])],
      ],
    ]);
    const displayBefore = session.display.snapshot.value;

    expect(() => preview.stagePreview(1)).toThrow(
      SpatialSkeletonEditPreviewError,
    );

    expect(session.store.getNode(2n)?.position).toEqual([99, 99, 99]);
    expect(session.display.snapshot.value).toBe(displayBefore);
    expect(session.display.snapshot.value.pendingEdits).toHaveLength(1);
  });

  it("a CATMAID answer that names a node the edit does not know is refused and changes nothing", () => {
    const { session, segment, nodes, preview } = makeFixture();
    preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    preview.stagePreview(1);
    const skeletonBefore = session.store.getSnapshot(10n);
    const displayBefore = session.display.snapshot.value;

    expect(() =>
      preview.applyAuthoritative({
        intentId: 1,
        reconciliation: {
          finalizedPreviewDelta: {
            kind: "move",
            segment,
            node: nodes.missing,
            position: [20, 20, 20],
          },
        },
        activePreviews: [],
      }),
    ).toThrow("Logical node missing has no physical id.");

    expect(session.store.getSnapshot(10n)).toBe(skeletonBefore);
    expect(session.display.snapshot.value).toBe(displayBefore);
  });

  it("a later edit that cannot be rebased leaves the screen unchanged, and the confirmation can be retried", () => {
    const { session, segment, nodes, preview } = makeFixture();
    preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    preview.stagePreview(1);
    const second = preview.preparePreview(2, {
      delta: {
        kind: "add",
        segment,
        node: nodes.added,
        parent: nodes.root,
        position: [4, 4, 4],
      },
      provisionalBindings: { nodes: [[nodes.added, 500n]] },
    });
    preview.stagePreview(2);
    const skeletonBefore = session.store.getSnapshot(10n);
    const displayBefore = session.display.snapshot.value;
    const confirmation = {
      intentId: 1,
      reconciliation: {},
      activePreviews: [makeIntentPreview(2, second)],
    };

    expect(() =>
      preview.applyAuthoritative({
        ...confirmation,
        rebaseActivePreview: () => ({
          delta: {
            kind: "add",
            segment,
            node: nodes.added,
            parent: nodes.missing,
            position: [4, 4, 4],
          },
          provisionalBindings: { nodes: [[nodes.added, 600n]] },
        }),
      }),
    ).toThrow("Logical node missing has no physical id.");
    expect(session.store.getSnapshot(10n)).toEqual(skeletonBefore);
    expect(session.display.snapshot.value).toBe(displayBefore);

    preview.applyAuthoritative(confirmation);
    expect(preview.resolveNode(nodes.added)).toBe(500n);
    expect(session.store.getNode(500n)?.parentNodeId).toBe(1n);
  });

  it("two edits prepared at the same time both show", () => {
    const { session, segment, nodes, preview } = makeFixture();
    preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    const second = preview.preparePreview(
      2,
      makeMovePreview(segment, nodes.second, [30, 30, 30]),
    );

    preview.stagePreview(1);
    preview.stagePreview(2);

    expect(session.store.getNode(2n)?.position).toEqual([20, 20, 20]);
    expect(session.store.getNode(3n)?.position).toEqual([30, 30, 30]);
    expect(second.inversePreview).toMatchObject({
      kind: "move",
      position: [3, 3, 3],
    });
  });

  it("a skeleton read that started before an edit does not overwrite the edit", () => {
    const { session, segment, nodes, preview } = makeFixture();
    const generationsBeforeEdit = generationsOf(session, [10n]);
    preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    preview.stagePreview(1);
    const displayBefore = session.display.snapshot.value;

    expect(
      preview.applyAuthoritativeRead(
        [
          {
            segmentId: 10n,
            snapshot: createCompleteSkeleton([
              node(1n, 10n),
              node(2n, 10n, 1n, [7, 7, 7]),
              node(3n, 10n, 1n),
            ]),
          },
        ],
        { expectedGenerations: generationsBeforeEdit },
      ),
    ).toBe(false);

    expect(session.store.getNode(2n)?.position).toEqual([20, 20, 20]);
    expect(session.display.snapshot.value).toBe(displayBefore);
  });

  it("an edit to one skeleton does not block a read of another", () => {
    const { session, segment, nodes, preview } = makeFixture();
    session.store.replaceSegmentNodes([
      [20n, [node(21n, 20n), node(22n, 20n, 21n)]],
    ]);
    const generationsBeforeEdit = generationsOf(session, [20n]);
    preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    preview.stagePreview(1);

    expect(
      preview.applyAuthoritativeRead(
        [
          {
            segmentId: 20n,
            snapshot: createCompleteSkeleton([
              node(21n, 20n),
              node(22n, 20n, 21n, [44, 44, 44]),
            ]),
          },
        ],
        { expectedGenerations: generationsBeforeEdit },
      ),
    ).toBe(true);

    expect(session.store.getNode(2n)?.position).toEqual([20, 20, 20]);
    expect(session.store.getNode(22n)?.position).toEqual([44, 44, 44]);
  });

  it("a fresh read of an edited skeleton keeps the edit shown, in one redraw", () => {
    const { session, segment, nodes, preview } = makeFixture();
    preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    preview.stagePreview(1);
    const redraws: Array<readonly [SkeletonVector, SkeletonVector]> = [];
    session.display.snapshot.changed.add(() => {
      redraws.push([
        session.store.getNode(2n)!.position,
        session.store.getNode(3n)!.position,
      ]);
    });

    expect(
      preview.applyAuthoritativeRead(
        [
          {
            segmentId: 10n,
            snapshot: createCompleteSkeleton([
              node(1n, 10n),
              node(2n, 10n, 1n, [7, 7, 7]),
              node(3n, 10n, 1n, [33, 33, 33]),
            ]),
          },
        ],
        { expectedGenerations: generationsOf(session, [10n]) },
      ),
    ).toBe(true);

    expect(redraws).toEqual([
      [
        [20, 20, 20],
        [33, 33, 33],
      ],
    ]);
  });

  it("rolling back an edit after a fresh read shows the fresh value", () => {
    const { session, segment, nodes, preview } = makeFixture();
    const prepared = preview.preparePreview(
      1,
      makeMovePreview(segment, nodes.first, [20, 20, 20]),
    );
    preview.stagePreview(1);
    preview.applyAuthoritativeRead(
      [
        {
          segmentId: 10n,
          snapshot: createCompleteSkeleton([
            node(1n, 10n),
            node(2n, 10n, 1n, [7, 7, 7]),
            node(3n, 10n, 1n, [33, 33, 33]),
          ]),
        },
      ],
      { expectedGenerations: generationsOf(session, [10n]) },
    );

    preview.rollbackAndReplay({
      rollbackIntents: [makeIntentPreview(1, prepared)],
      replayIntents: [],
    });

    expect(session.store.getNode(2n)?.position).toEqual([7, 7, 7]);
    expect(session.store.getNode(3n)?.position).toEqual([33, 33, 33]);
  });
});
