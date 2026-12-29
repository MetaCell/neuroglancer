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

import { expect } from "@playwright/test";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import type { Viewer } from "#src/viewer.js";
import {
  test,
  change,
  model,
  remap,
  type ModelNode,
  type RealSession,
} from "./harness/real_test.js";

// Holds a read that CATMAID answers before it removes the skeleton.
async function holdRetiringSegmentRead(real: RealSession, segmentId: bigint) {
  const { ui, transport } = real;
  const gate = transport.hold(`skeletons/${segmentId}/compact-detail`, {
    phase: "afterResponse",
    method: "GET",
  });
  const before = await ui.page.evaluate((segmentId) => {
    const layer = (
      window as unknown as { viewer: Viewer }
    ).viewer.layerManager.getLayerByName("Skeletons")!
      .layer as SegmentationUserLayer;
    return {
      generation: layer.skeletonStore.getSegmentGeneration(segmentId),
      cached: layer.skeletonStore.getSegmentNodes(segmentId) !== undefined,
    };
  }, segmentId);
  expect(before.cached).toBe(false);
  const result = ui.page.evaluate(async (segmentId) => {
    const layer = (
      window as unknown as { viewer: Viewer }
    ).viewer.layerManager.getLayerByName("Skeletons")!
      .layer as SegmentationUserLayer;
    const owner = {};
    try {
      await layer.skeletonStore.fetchSegmentNodes(
        layer.spatiallyIndexedSkeletonLayer.value!,
        segmentId,
        { owner },
      );
      return null;
    } catch (error) {
      return error instanceof Error ? error.name : String(error);
    } finally {
      layer.skeletonStore.releaseDownloadOwner(owner);
    }
  }, segmentId);
  // Avoids an unhandled rejection if the page closes before the result is checked.
  void result.catch(() => {});
  expect((await gate.reached).status).toBe(200);
  return async () => {
    const after = await ui.page.evaluate((segmentId) => {
      const layer = (
        window as unknown as { viewer: Viewer }
      ).viewer.layerManager.getLayerByName("Skeletons")!
        .layer as SegmentationUserLayer;
      return {
        generation: layer.skeletonStore.getSegmentGeneration(segmentId),
        cached: layer.skeletonStore.getSegmentNodes(segmentId) !== undefined,
      };
    }, segmentId);
    gate.release();
    expect(await result).toBe("AbortError");
    expect(after.generation).toBeGreaterThan(before.generation);
    expect(after.cached).toBe(false);
  };
}

test.describe("branch", () => {
  test.use({ preset: "branch" });
  test("Split a branch: both parts are complete, and Undo and Redo join and split them again", async ({
    real,
  }) => {
    const { ui, ids, original, transport } = real;
    await real.open();
    const split = change(original, ids.Amiddle, { parentId: null });
    const gate = transport.hold("skeleton/split");
    await ui.split(ids.Amiddle);
    await gate.reached;
    await real.pending(split);
    await real.persisted(original, { checkViewer: false });
    const cutNode = real.initial.find((node) => node.id === ids.Amiddle)!;
    expect(await ui.selected()).toMatchObject({
      id: cutNode.parentId,
      skeletonId: real.initial[0].skeletonId,
    });
    gate.release();
    const graph = await real.saved(split);
    const splitId = graph.find((node) => node.id === ids.Amiddle)!.skeletonId;
    expect(splitId).not.toBe(real.initial[0].skeletonId);
    await real.visibleCurrentSegments({ hiddenSkeletonsOf: [ids.Amiddle] });
    await ui.undo();
    await real.saved(original);
    await ui.redo();
    const redone = await real.saved(split);
    expect(redone.find((node) => node.id === ids.Amiddle)!.skeletonId).not.toBe(
      splitId,
    );
    await real.visibleCurrentSegments({ hiddenSkeletonsOf: [ids.Amiddle] });
    expect(transport.mutations.map((record) => record.endpoint)).toEqual([
      "skeleton/split",
      "skeleton/join",
      "skeleton/split",
    ]);
    await real.reload(split, { hiddenSkeletonsOf: [ids.Amiddle] });
  });

  test("Undo of a Split discards a read of the split-off skeleton that CATMAID answered before the join", async ({
    real,
  }) => {
    const { ui, ids, original, transport } = real;
    await real.open();
    const split = change(original, ids.Amiddle, { parentId: null });
    await ui.split(ids.Amiddle);
    const graph = await real.saved(split);
    const splitId = graph.find((node) => node.id === ids.Amiddle)!.skeletonId;
    const join = transport.hold("skeleton/join");
    await ui.undo();
    await join.reached;
    await real.pending(original);
    const expectRetired = await holdRetiringSegmentRead(real, splitId);
    join.release();
    await real.saved(original);
    await expectRetired();
    await real.persisted(original);
  });
});

test.describe("merge at root", () => {
  test.use({ seedOverrides: { Broot: { confidence: 25 } } });
  test("Merge at the target root separates again without reroot", async ({
    real,
  }) => {
    const { ui, ids, original, transport } = real;
    await real.open();
    const merged = change(original, ids.Broot, { parentId: ids.Amiddle });
    const gate = transport.hold("skeleton/join");
    await ui.merge(ids.Amiddle, ids.Broot);
    await gate.reached;
    await real.pending(merged);
    await real.persisted(original, { checkViewer: false });
    expect((await ui.selected()).id).toBe(ids.Broot);
    gate.release();
    await real.saved(merged);
    expect((await ui.selected()).id).toBe(ids.Broot);
    await real.visibleCurrentSegments();
    await ui.undo();
    await real.saved(original);
    await ui.redo();
    await real.saved(merged);
    expect(transport.mutations.map((record) => record.endpoint)).toEqual([
      "skeleton/join",
      "skeleton/split",
      "skeleton/join",
    ]);
    await real.reload(merged);
  });

  test("a Merge discards a read of the target skeleton that CATMAID answered before the Merge", async ({
    real,
  }) => {
    const { ui, ids, original, transport } = real;
    await real.open();
    const merged = change(original, ids.Broot, { parentId: ids.Amiddle });
    const gate = transport.hold("skeleton/join");
    await ui.merge(ids.Amiddle, ids.Broot);
    await gate.reached;
    await real.pending(merged);
    const targetId = real.initial.find(
      (node) => node.id === ids.Broot,
    )!.skeletonId;
    const expectRetired = await holdRetiringSegmentRead(real, targetId);
    gate.release();
    await real.saved(merged);
    await expectRetired();
    await real.persisted(merged);
  });
});

test.describe("branched merge", () => {
  test.use({
    preset: "branchPair",
    seedOverrides: { Broot: { confidence: 25 } },
  });
  function mergeAtSide(original: ModelNode[], ids: Record<string, bigint>) {
    return change(
      change(
        change(original, ids.Bside, { parentId: ids.Aside }),
        ids.Bmiddle,
        { parentId: ids.Bside },
      ),
      ids.Broot,
      { parentId: ids.Bmiddle, confidence: 100 },
    );
  }

  test("non-root Merge preserves branches, and Undo restores both original roots", async ({
    real,
  }) => {
    const { ui, ids, original, transport } = real;
    await real.open();
    const merged = mergeAtSide(original, ids);
    const forward = transport.hold("skeleton/join");
    await ui.merge(ids.Aside, ids.Bside);
    await forward.reached;
    await real.pending(merged);
    await real.persisted(original, { checkViewer: false });
    expect((await ui.selected()).id).toBe(ids.Bside);
    forward.release();
    await real.saved(merged);
    await real.visibleCurrentSegments();
    const confidenceGate = transport.hold(`treenodes/${ids.Broot}/confidence`);
    await ui.undo();
    await confidenceGate.reached;
    await real.pending(original);
    confidenceGate.release();
    const restored = await real.saved(original);
    expect((await ui.selected()).id).toBe(ids.Aside);
    const initialTargetSkeleton = real.initial.find(
      (node) => node.id === ids.Broot,
    )!.skeletonId;
    expect(restored.find((node) => node.id === ids.Broot)!.skeletonId).not.toBe(
      initialTargetSkeleton,
    );
    await real.visibleCurrentSegments({ hiddenSkeletonsOf: [ids.Bside] });
    expect(transport.mutations.map((record) => record.endpoint)).toEqual([
      "skeleton/join",
      "skeleton/split",
      "skeleton/reroot",
      `treenodes/${ids.Broot}/confidence`,
    ]);
    expect(transport.mutations[2].body.treenode_id).toBe(String(ids.Broot));
    await real.reload(original, { hiddenSkeletonsOf: [ids.Bside] });
  });

  test("Undo after Redo of a non-root Merge restores both original roots again", async ({
    real,
  }) => {
    const { ui, ids, original, transport } = real;
    await real.open();
    const merged = mergeAtSide(original, ids);
    await ui.merge(ids.Aside, ids.Bside);
    await real.saved(merged);
    await ui.undo();
    const firstRestore = await real.saved(original);
    await ui.redo();
    await real.saved(merged);
    await ui.undo();
    const secondRestore = await real.saved(original);
    expect((await ui.selected()).id).toBe(ids.Aside);
    const targetSkeleton = (nodes: typeof firstRestore) =>
      nodes.find((node) => node.id === ids.Broot)!.skeletonId;
    expect(targetSkeleton(secondRestore)).not.toBe(
      targetSkeleton(firstRestore),
    );
    await real.visibleCurrentSegments({ hiddenSkeletonsOf: [ids.Bside] });
    expect(transport.mutations.map((record) => record.endpoint)).toEqual([
      "skeleton/join",
      "skeleton/split",
      "skeleton/reroot",
      `treenodes/${ids.Broot}/confidence`,
      "skeleton/join",
      "skeleton/split",
      "skeleton/reroot",
      `treenodes/${ids.Broot}/confidence`,
    ]);
    expect(
      transport.mutations
        .filter((record) => record.endpoint === "skeleton/reroot")
        .map((record) => record.body.treenode_id),
    ).toEqual([String(ids.Broot), String(ids.Broot)]);
    await real.reload(original, { hiddenSkeletonsOf: [ids.Bside] });
  });
});

test.describe("branched reroot", () => {
  test.use({
    preset: "branch",
    seedOverrides: {
      Aroot: { confidence: 25 },
      Amiddle: { confidence: 75 },
      Aside: { confidence: 50 },
      Aleaf: { confidence: 25, description: "side branch" },
    },
  });
  test("reroot reverses the attachment path and carries edge confidence", async ({
    real,
  }) => {
    const { ui, ids, original, transport } = real;
    await real.open();
    // CATMAID stores edge confidence on the child, so reversing an edge moves it.
    const rerooted = change(
      change(
        change(original, ids.Aside, { parentId: null, confidence: 100 }),
        ids.Amiddle,
        { parentId: ids.Aside, confidence: 50 },
      ),
      ids.Aroot,
      { parentId: ids.Amiddle, confidence: 75 },
    );
    const gate = transport.hold("skeleton/reroot");
    await ui.reroot(ids.Aside);
    await gate.reached;
    await real.pending(rerooted);
    await real.persisted(original, { checkViewer: false });
    expect((await ui.selected()).id).toBe(ids.Aside);
    gate.release();
    await real.saved(rerooted);
    const restoreConfidence = transport.hold(
      `treenodes/${ids.Aroot}/confidence`,
    );
    await ui.undo();
    await restoreConfidence.reached;
    await real.pending(original);
    await real.persisted(change(original, ids.Aroot, { confidence: 100 }), {
      checkViewer: false,
    });
    restoreConfidence.release();
    await real.saved(original);
    await ui.redo();
    await real.saved(rerooted);
    expect(
      transport.mutations
        .filter((record) => record.endpoint === "skeleton/reroot")
        .map((record) => record.body.treenode_id),
    ).toEqual([String(ids.Aside), String(ids.Aroot), String(ids.Aside)]);
    await real.reload(rerooted);
  });
});

test("skeletons and nodes with IDs above 2^32 keep their exact IDs through create, merge and split", async ({
  real,
}) => {
  const { ui, ids, original, transport } = real;
  for (const node of real.initial) {
    expect(node.id).toBeGreaterThan(2n ** 32n);
    expect(node.skeletonId).toBeGreaterThan(2n ** 32n);
  }
  await real.open();

  const root = await ui.createRoot();
  await ui.waitSaved();
  const [created] = transport.mutations.filter(
    (record) => record.endpoint === "treenode/create",
  );
  const rootId = BigInt(created.response.treenode_id);
  expect(rootId).toBeGreaterThan(2n ** 32n);
  const withRoot = remap([...original, ...model([root])], root.id, rootId);
  await real.saved(withRoot);
  expect((await ui.selected()).skeletonId).toBe(
    BigInt(created.response.skeleton_id),
  );

  const merged = change(withRoot, ids.Broot, { parentId: ids.Amiddle });
  await ui.merge(ids.Amiddle, ids.Broot);
  await real.saved(merged);

  const split = change(merged, ids.Broot, { parentId: null });
  await ui.split(ids.Broot);
  const graph = await real.saved(split);
  const splitSkeletonId = graph.find(
    (node) => node.id === ids.Broot,
  )!.skeletonId;
  expect(splitSkeletonId).toBeGreaterThan(2n ** 32n);
  await real.visibleCurrentSegments({ hiddenSkeletonsOf: [ids.Broot] });
  await real.reload(split, { hiddenSkeletonsOf: [ids.Broot] });
});

test("hovering a hidden skeleton above 2^32 reports its exact skeleton and node", async ({
  real,
}) => {
  const { ui, ids } = real;
  await ui.open(real.api.datasourceUrl, {
    segmentIds: [],
    inspectIds: [],
    position: [2000, 2000, 1000],
  });
  await ui.page.evaluate(() => {
    const layer = (
      window as unknown as { viewer: Viewer }
    ).viewer.layerManager.getLayerByName("Skeletons")!
      .layer as SegmentationUserLayer;
    layer.displayState.hiddenObjectAlpha.value = 1;
  });
  const node = real.initial.find(({ id }) => id === ids.Amiddle)!;
  const center = await ui.panelCenter();
  await ui.page.mouse.move(
    center.x + (node.position[0] - 2000) / 10,
    center.y + (node.position[1] - 2000) / 10,
  );
  await expect
    .poll(() =>
      ui.page.evaluate(() => {
        const picked = (window as unknown as { viewer: Viewer }).viewer
          .mouseState.pickedSpatialSkeleton;
        return { nodeId: picked?.nodeId, segmentId: picked?.segmentId };
      }),
    )
    .toEqual({ nodeId: node.id, segmentId: node.skeletonId });
});

test("a visible skeleton above 2^32 can be picked when hidden skeletons are transparent", async ({
  real,
}) => {
  const { ui, ids } = real;
  const node = real.initial.find(({ id }) => id === ids.Amiddle)!;
  await ui.open(real.api.datasourceUrl, {
    segmentIds: [node.skeletonId],
    inspectIds: [],
    position: [2000, 2000, 1000],
  });
  await ui.page.evaluate(() => {
    const layer = (
      window as unknown as { viewer: Viewer }
    ).viewer.layerManager.getLayerByName("Skeletons")!
      .layer as SegmentationUserLayer;
    layer.displayState.hiddenObjectAlpha.value = 0;
  });
  const center = await ui.panelCenter();
  await ui.page.mouse.move(
    center.x + (node.position[0] - 2000) / 10,
    center.y + (node.position[1] - 2000) / 10,
  );
  await expect
    .poll(() =>
      ui.page.evaluate(
        () =>
          (window as unknown as { viewer: Viewer }).viewer.mouseState
            .pickedSpatialSkeleton?.nodeId,
      ),
    )
    .toBe(node.id);
});
