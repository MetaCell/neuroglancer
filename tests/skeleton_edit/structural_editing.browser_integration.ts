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

import { expect, type Page } from "@playwright/test";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import type { Viewer } from "#src/viewer.js";
import type { CatmaidMockServer } from "./harness/catmaid_mock_server.js";
import { test } from "./harness/fixtures.js";
import {
  SkeletonEditPage,
  readGraph,
  readQueue,
  readRenderedNodeIds,
  parentMap,
  type ViewerNode,
} from "./harness/skeleton_edit_page.js";

function savedParents(catmaidServer: CatmaidMockServer) {
  return catmaidServer
    .snapshot()
    .map(({ id, parentId }) => [
      BigInt(id),
      parentId === null ? null : BigInt(parentId),
    ]);
}

function savedTopology(catmaidServer: CatmaidMockServer) {
  return catmaidServer.snapshot().map((node) => ({
    id: BigInt(node.id),
    parentId: node.parentId === null ? null : BigInt(node.parentId),
    skeletonId: BigInt(node.skeletonId),
    position: [node.x, node.y, node.z],
  }));
}

function topology(nodes: ViewerNode[]) {
  return nodes.map(({ id, parentId, skeletonId, position }) => ({
    id,
    parentId,
    skeletonId,
    position,
  }));
}

test("split previews the complete branch before CATMAID confirms it and keeps the parent of the cut selected", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const held = catmaidServer.holdNextMutation("skeleton/split");
  await ui.split(102n);
  await held.received;
  await expect
    .poll(async () =>
      parentMap(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual([
      [101n, null],
      [102n, null],
      [103n, 102n],
      [201n, null],
      [202n, 201n],
      [203n, 202n],
    ]);
  const preview = await readGraph(page, nodeIds);
  expect(preview.find((n) => n.id === 101n)!.skeletonId).not.toBe(
    preview.find((n) => n.id === 102n)!.skeletonId,
  );
  expect(preview.find((n) => n.id === 102n)!.skeletonId).toBe(
    preview.find((n) => n.id === 103n)!.skeletonId,
  );
  expect(await readSelectedNodeId(page)).toBe(101n);
  await ui.showQueue();
  await expect(page.getByText("Saving", { exact: true })).toBeVisible();
  held.release();
  await ui.waitSaved();
  expect(await readSelectedNodeId(page)).toBe(101n);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));
  expect(savedParents(catmaidServer)).toEqual([
    [101n, null],
    [102n, null],
    [103n, 102n],
    [201n, null],
    [202n, 201n],
    [203n, 202n],
  ]);
});

test("Undo of a split rejoins the skeleton, and Redo splits it again under a new skeleton ID", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.split(102n);
  await ui.waitSaved();
  const firstSplitId = catmaidServer
    .snapshot()
    .find((n) => n.id === 102)!.skeletonId;

  await ui.undo();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual([
    [101n, null],
    [102n, 101n],
    [103n, 102n],
    [201n, null],
    [202n, 201n],
    [203n, 202n],
  ]);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));

  await ui.redo();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual([
    [101n, null],
    [102n, null],
    [103n, 102n],
    [201n, null],
    [202n, 201n],
    [203n, 202n],
  ]);
  expect(
    catmaidServer.snapshot().find((n) => n.id === 102)!.skeletonId,
  ).not.toBe(firstSplitId);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));
  expect(catmaidServer.mutations.map((r) => r.path)).toEqual([
    "skeleton/split",
    "skeleton/join",
    "skeleton/split",
  ]);
});

async function mergeIntoBrowseTarget(ui: SkeletonEditPage) {
  const { page } = ui;
  await ui.selectNode(103n);
  const center = await ui.panelCenter();
  const scale = await page.evaluate(
    () =>
      (window as unknown as { viewer: Viewer }).viewer.crossSectionScale.value,
  );
  await page.mouse.move(center.x, center.y);
  await ui.runEdit(async () => {
    await page.keyboard.down("m");
    try {
      await page.mouse.click(center.x, center.y);
      await page.mouse.click(center.x, center.y + 2000 / scale);
    } finally {
      await page.keyboard.up("m");
    }
  });
}

test("a cold merge appears in Queue immediately and can be undone before its target loads", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  let releaseReads!: () => void;
  const readBarrier = new Promise<void>((resolve) => {
    releaseReads = resolve;
  });
  let blocked = true;
  await page.route("**/20/compact-detail*", async (route) => {
    if (blocked) await readBarrier;
    await route.continue().catch(() => {});
  });
  const ui = new SkeletonEditPage(page);
  try {
    await ui.open(catmaidServer.sourceUrl, { inspectIds: [10n] });
    await mergeIntoBrowseTarget(ui);
    const pending = await readQueue(page);
    expect(pending.entries).toMatchObject([
      {
        kind: "execute",
        status: "preparing",
      },
    ]);
    expect(pending.canUndo).toBe(true);
    expect(catmaidServer.mutations).toHaveLength(0);
    await ui.showQueue();
    await expect(page.getByText("Preparing", { exact: true })).toBeVisible();
    await ui.showSkeleton();
    await ui.undo();
    expect(catmaidServer.mutations).toHaveLength(0);
    await expect.poll(async () => (await readQueue(page)).canRedo).toBe(true);
    await ui.redo();
    blocked = false;
    releaseReads();
    await ui.waitSaved();
    expect(catmaidServer.mutations.map(({ path }) => path)).toEqual([
      "skeleton/join",
    ]);
    await expect
      .poll(async () =>
        parentMap(await readGraph(page, nodeIds, { completeComponents: true })),
      )
      .toEqual([
        [101n, null],
        [102n, 101n],
        [103n, 102n],
        [201n, 202n],
        [202n, 203n],
        [203n, 103n],
      ]);
  } finally {
    blocked = false;
    releaseReads();
  }
});

function readSelectedNodeId(page: Page) {
  return page.evaluate(() => {
    const viewer = (window as unknown as { viewer: Viewer }).viewer;
    const layer = viewer.layerManager.getLayerByName("Skeletons")!
      .layer as SegmentationUserLayer;
    return layer.skeletonNodeSelection.selected.value!.nodeId;
  });
}

async function readSegVisibilityState(page: Page) {
  return page.evaluate(() => {
    const viewer = (window as unknown as { viewer: Viewer }).viewer;
    const layer = viewer.layerManager.getLayerByName("Skeletons")!
      .layer as SegmentationUserLayer;
    const group = layer.displayState.segmentationGroupState.value;
    return {
      visible: [...group.visibleSegments].map(String).sort(),
      selected: [...group.selectedSegments].map(String).sort(),
    };
  });
}

async function holdRejectedMutation(
  page: Page,
  path: string,
  response: { error: string; meta?: { code: string } },
) {
  const { promise: received, resolve: markReceived } =
    Promise.withResolvers<void>();
  const { promise: released, resolve: release } = Promise.withResolvers<void>();
  await page.route(
    `**/${path}`,
    async (route) => {
      markReceived();
      await released;
      await route.fulfill({ status: 409, json: response });
    },
    { times: 1 },
  );
  return { received, release };
}

test("a rejected merge removes its preview from the Seg list", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const initialSegments = await readSegVisibilityState(page);
  const initialGraph = topology(
    await readGraph(page, nodeIds, { completeComponents: true }),
  );

  const { received, release } = await holdRejectedMutation(
    page,
    "skeleton/join",
    {
      error: "This merge would remove a skeleton linked to a task.",
      meta: { code: "task_skeleton_merge_blocked" },
    },
  );

  try {
    await ui.merge(103n, 203n);
    await received;
    const [target] = await readGraph(page, [203n]);
    expect(initialSegments.visible).not.toContain(String(target.skeletonId));
    expect((await readSegVisibilityState(page)).visible).toContain(
      String(target.skeletonId),
    );
  } finally {
    release();
  }

  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);
  expect(
    topology(await readGraph(page, nodeIds, { completeComponents: true })),
  ).toEqual(initialGraph);
  const queue = await readQueue(page);
  expect(queue).toMatchObject({ canUndo: false, canRedo: false });
  expect(queue.recent[0]).toMatchObject({
    kind: "execute",
    status: "not-saved",
    unchangedReason: "rejected",
  });
  expect(await readSegVisibilityState(page)).toEqual(initialSegments);

  await ui.merge(203n, 103n);
  await ui.waitSaved();
  expect(await readSegVisibilityState(page)).toEqual({
    visible: ["20"],
    selected: ["20"],
  });
});

test("a rejected Merge keeps a hidden browse target hidden", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl, { inspectIds: [10n] });
  await ui.toggleSegmentVisibility(20n);
  const before = await readSegVisibilityState(page);
  expect(before).toEqual({ visible: ["10"], selected: ["10", "20"] });
  const saved = savedTopology(catmaidServer);
  const { received, release } = await holdRejectedMutation(
    page,
    "skeleton/join",
    { error: "CATMAID rejected the merge with a hidden target" },
  );

  try {
    await mergeIntoBrowseTarget(ui);
    await received;
    const [target] = await readGraph(page, [203n]);
    const previewId = String(target.skeletonId);
    expect(before.selected).not.toContain(previewId);
    expect((await readSegVisibilityState(page)).visible).toContain(previewId);
  } finally {
    release();
  }

  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);
  const queue = await readQueue(page);
  expect(queue).toMatchObject({ canUndo: false, canRedo: false });
  expect(queue.recent[0]).toMatchObject({
    kind: "execute",
    status: "not-saved",
    unchangedReason: "rejected",
  });
  expect(
    topology(await readGraph(page, nodeIds, { completeComponents: true })),
  ).toEqual(saved);
  expect(await readSegVisibilityState(page)).toEqual(before);

  await ui.toggleSegmentVisibility(20n);
  await ui.inspect(20n);
  await ui.merge(103n, 203n);
  await ui.waitSaved();
});

test("a rejected Merge clears its previews after queued Undo and Redo", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const before = await readSegVisibilityState(page);
  const beforeGraph = topology(
    await readGraph(page, nodeIds, { completeComponents: true }),
  );
  const { received, release } = await holdRejectedMutation(
    page,
    "skeleton/join",
    { error: "CATMAID rejected the original merge" },
  );
  const waitForPreview = (kind: "undo" | "redo") =>
    expect
      .poll(async () => {
        const status = (await readQueue(page)).entries.find(
          (entry) => entry.kind === kind,
        )?.status;
        return status !== undefined && status !== "preparing";
      })
      .toBe(true);

  try {
    await ui.merge(103n, 203n);
    await received;
    await ui.undo();
    await waitForPreview("undo");
    await ui.redo();
    await waitForPreview("redo");
    const [target] = await readGraph(page, [203n]);
    const redoPreviewId = String(target.skeletonId);
    expect(before.visible).not.toContain(redoPreviewId);
    expect((await readSegVisibilityState(page)).visible).toContain(
      redoPreviewId,
    );
  } finally {
    release();
  }

  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);
  const after = await readSegVisibilityState(page);
  const queue = await readQueue(page);
  expect(queue).toMatchObject({ canUndo: false, canRedo: false });
  expect(queue.recent).toEqual(
    expect.arrayContaining([
      expect.objectContaining({
        kind: "execute",
        status: "not-saved",
        unchangedReason: "rejected",
      }),
      expect.objectContaining({ kind: "undo", status: "not-saved" }),
      expect.objectContaining({ kind: "redo", status: "not-saved" }),
    ]),
  );
  expect(
    topology(await readGraph(page, nodeIds, { completeComponents: true })),
  ).toEqual(beforeGraph);

  expect(after).toEqual(before);
});

test("a rejected Merge Undo restores the saved Seg entries", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.merge(103n, 203n);
  await ui.waitSaved();
  const before = await readSegVisibilityState(page);
  const saved = savedTopology(catmaidServer);
  const savedSegmentIds = new Set(
    saved.map(({ skeletonId }) => String(skeletonId)),
  );
  const { received, release } = await holdRejectedMutation(
    page,
    "skeleton/split",
    { error: "CATMAID rejected Merge Undo" },
  );
  try {
    await ui.undo();
    await received;
    const preview = await readSegVisibilityState(page);
    const [splitOff] = await readGraph(page, [203n]);
    expect(savedSegmentIds).not.toContain(String(splitOff.skeletonId));
    expect(preview.visible).not.toContain(String(splitOff.skeletonId));
    expect(preview.selected).not.toContain(String(splitOff.skeletonId));
    await expect
      .poll(() => ui.hoverSkeleton(splitOff))
      .toBe(splitOff.skeletonId);
  } finally {
    release();
  }

  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);
  expect(await readSegVisibilityState(page)).toEqual(before);
  expect(
    topology(await readGraph(page, nodeIds, { completeComponents: true })),
  ).toEqual(saved);
  expect(savedTopology(catmaidServer)).toEqual(saved);
  const queue = await readQueue(page);
  expect(queue).toMatchObject({ canUndo: true, canRedo: false });
  expect(queue.recent[0]).toMatchObject({
    kind: "undo",
    status: "not-saved",
    unchangedReason: "rejected",
  });
});

test("a rejected Merge Undo keeps a hidden merged survivor hidden", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.merge(103n, 203n);
  await ui.waitSaved();
  const survivorId = (await readGraph(page, [203n]))[0].skeletonId;
  await ui.toggleSegmentVisibility(survivorId);
  const before = await readSegVisibilityState(page);
  expect(before.visible).not.toContain(String(survivorId));
  expect(before.selected).toContain(String(survivorId));
  const { received, release } = await holdRejectedMutation(
    page,
    "skeleton/split",
    { error: "CATMAID rejected Merge Undo" },
  );
  try {
    await ui.undo();
    await received;
  } finally {
    release();
  }

  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);
  expect(await readSegVisibilityState(page)).toEqual(before);
});

test("a rejected Merge Redo restores the saved Seg entries", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.merge(103n, 203n);
  await ui.waitSaved();
  await ui.undo();
  await ui.waitSaved();
  const before = await readSegVisibilityState(page);
  const saved = savedTopology(catmaidServer);
  const savedSegmentIds = new Set(
    saved.map(({ skeletonId }) => String(skeletonId)),
  );
  const { received, release } = await holdRejectedMutation(
    page,
    "skeleton/join",
    { error: "CATMAID rejected Merge Redo" },
  );
  try {
    await ui.redo();
    await received;
    const preview = await readSegVisibilityState(page);
    const provisional = preview.visible.filter(
      (id) => !savedSegmentIds.has(id),
    );
    expect(provisional).toHaveLength(1);
    expect(preview.selected).toContain(provisional[0]);
  } finally {
    release();
  }

  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);
  expect(await readSegVisibilityState(page)).toEqual(before);
  expect(
    topology(await readGraph(page, nodeIds, { completeComponents: true })),
  ).toEqual(saved);
  expect(savedTopology(catmaidServer)).toEqual(saved);
  const queue = await readQueue(page);
  expect(queue).toMatchObject({ canUndo: false, canRedo: true });
  expect(queue.recent[0]).toMatchObject({
    kind: "redo",
    status: "not-saved",
    unchangedReason: "rejected",
  });
});

test("after a rejected Merge Undo, Undo can be retried and shows only the kept skeleton", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.merge(103n, 203n);
  await ui.waitSaved();
  const { received, release } = await holdRejectedMutation(
    page,
    "skeleton/split",
    { error: "CATMAID rejected Merge Undo" },
  );
  await ui.undo();
  await received;
  release();
  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);

  await ui.undo();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual([
    [101n, null],
    [102n, 101n],
    [103n, 102n],
    [201n, null],
    [202n, 201n],
    [203n, 202n],
  ]);
  expect(await readSegVisibilityState(page)).toEqual({
    visible: ["10"],
    selected: ["10"],
  });
});

test("after a rejected Merge Redo, Redo can be retried and saves the Merge once", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.merge(103n, 203n);
  await ui.waitSaved();
  await ui.undo();
  await ui.waitSaved();
  const { received, release } = await holdRejectedMutation(
    page,
    "skeleton/join",
    { error: "CATMAID rejected Merge Redo" },
  );
  await ui.redo();
  await received;
  release();
  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);

  await ui.redo();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual([
    [101n, null],
    [102n, 101n],
    [103n, 102n],
    [201n, 202n],
    [202n, 203n],
    [203n, 103n],
  ]);
  expect(catmaidServer.mutations.map(({ path }) => path)).toEqual([
    "skeleton/join",
    "skeleton/split",
    "skeleton/reroot",
    "skeleton/join",
  ]);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));
});

test("merge through a non-root node restores the original root after repeated Undo and reload", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const initialParents = [
    [101n, null],
    [102n, 101n],
    [103n, 102n],
    [201n, null],
    [202n, 201n],
    [203n, 202n],
  ];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const heldMerge = catmaidServer.holdNextMutation("skeleton/join");
  await ui.merge(103n, 203n);
  await heldMerge.received;
  const mergedParents = [
    [101n, null],
    [102n, 101n],
    [103n, 102n],
    [201n, 202n],
    [202n, 203n],
    [203n, 103n],
  ];
  await expect
    .poll(async () =>
      parentMap(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(mergedParents);
  expect(
    new Set((await readGraph(page, nodeIds)).map((n) => n.skeletonId)).size,
  ).toBe(1);
  await ui.showQueue();
  await expect(page.getByText("Saving", { exact: true })).toBeVisible();
  heldMerge.release();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual(mergedParents);
  await ui.showSkeleton();

  // The inverse sends a split and a reroot, and Saved waits for both.
  const heldSplit = catmaidServer.holdNextMutation("skeleton/split");
  const heldReroot = catmaidServer.holdNextMutation("skeleton/reroot");
  await ui.undo();
  await heldSplit.received;
  await expect
    .poll(async () =>
      parentMap(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(initialParents);
  expect(
    catmaidServer.snapshot().find((n) => n.id === 203)!.parentId,
  ).toBeNull();
  expect(catmaidServer.snapshot().find((n) => n.id === 201)!.parentId).toBe(
    202,
  );
  heldSplit.release();
  await heldReroot.received;
  expect((await readQueue(page)).pending).toBe(true);
  expect(
    (await readQueue(page)).recent.filter((entry) => entry.kind === "undo"),
  ).toEqual([]);
  await ui.showQueue();
  await expect(page.getByText("Saving", { exact: true })).toBeVisible();
  heldReroot.release();
  await ui.waitSaved();
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));
  expect(savedParents(catmaidServer)).toEqual(initialParents);
  const restoredId = catmaidServer
    .snapshot()
    .find((n) => n.id === 201)!.skeletonId;
  await ui.showSkeleton();
  await ui.redo();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual(mergedParents);
  await expect
    .poll(async () =>
      parentMap(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(mergedParents);
  await ui.undo();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual(initialParents);
  await expect
    .poll(async () =>
      parentMap(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(initialParents);
  expect(
    catmaidServer.snapshot().find((n) => n.id === 201)!.skeletonId,
  ).not.toBe(restoredId);
  expect(catmaidServer.mutations.map((r) => r.path)).toEqual([
    "skeleton/join",
    "skeleton/split",
    "skeleton/reroot",
    "skeleton/join",
    "skeleton/split",
    "skeleton/reroot",
  ]);
  expect(savedParents(catmaidServer)).toEqual(initialParents);
  expect(
    catmaidServer.mutations
      .filter((entry) => entry.path === "skeleton/reroot")
      .map((entry) => entry.body.treenode_id),
  ).toEqual(["201", "201"]);
  const persisted = savedTopology(catmaidServer);
  // Undo of a merge leaves the split-off skeleton hidden.
  const splitOffId = BigInt(
    catmaidServer.snapshot().find((n) => n.id === 201)!.skeletonId,
  );
  await ui.reload(
    [
      ...new Set(catmaidServer.snapshot().map((n) => BigInt(n.skeletonId))),
    ].filter((id) => id !== splitOffId),
  );
  await ui.toggleSegmentVisibility(splitOffId);
  await ui.inspect(splitOffId);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(persisted);
  expect(
    parentMap(await readGraph(page, nodeIds, { completeComponents: true })),
  ).toEqual(initialParents);
});

test("Undo during a saving Split shows the restored skeleton at once and saves the inverse after the Split", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const initialParents = [
    [101n, null],
    [102n, 101n],
    [103n, 102n],
    [201n, null],
    [202n, 201n],
    [203n, 202n],
  ];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const held = catmaidServer.holdNextMutation("skeleton/split");
  await ui.split(102n);
  await held.received;
  await ui.undo();
  expect(
    parentMap(await readGraph(page, nodeIds, { completeComponents: true })),
  ).toEqual(initialParents);
  expect(catmaidServer.mutations.map((r) => r.path)).toEqual([
    "skeleton/split",
  ]);
  await ui.showQueue();
  await expect(page.getByText("Saving", { exact: true })).toBeVisible();
  await expect(page.getByText("Queued", { exact: true })).toBeVisible();
  held.release();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual(initialParents);
  expect(catmaidServer.mutations.map((r) => r.path)).toEqual([
    "skeleton/split",
    "skeleton/join",
  ]);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));
});

async function reverseNextMerge(page: Page) {
  // Reverses the request itself, so the mock's saved topology matches the reported swap.
  await page.route(
    "**/skeleton/join",
    async (route) => {
      const body = new URLSearchParams(route.request().postData()!);
      const from = body.get("from_id")!;
      body.set("from_id", body.get("to_id")!);
      body.set("to_id", from);
      const response = await route.fetch({ postData: body.toString() });
      await route.fulfill({
        response,
        json: { ...(await response.json()), stable_annotation_swap: true },
      });
    },
    { times: 1 },
  );
}

test("Undo and Redo during root creation preserve the preview and save in order", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const held = catmaidServer.holdNextMutation("treenode/create");
  const center = await ui.panelCenter();
  await page.mouse.move(center.x, center.y);
  await ui.runEdit(async () => {
    await page.keyboard.down("n");
    try {
      await page.mouse.click(center.x + 50, center.y + 30);
    } finally {
      await page.keyboard.up("n");
    }
  });
  await held.received;
  await ui.undo();
  await ui.redo();
  expect(catmaidServer.mutations).toHaveLength(1);
  const previewNodeId = await readSelectedNodeId(page);
  const preview = await readGraph(page, [previewNodeId]);
  expect(preview).toHaveLength(1);

  const undoHeld = catmaidServer.holdNextMutation("treenode/delete");
  held.release();
  await undoHeld.received;
  expect(await readGraph(page, [previewNodeId])).toEqual(preview);
  await expect
    .poll(() => readRenderedNodeIds(page))
    .toEqual(expect.arrayContaining([previewNodeId]));
  await page.mouse.click(center.x, center.y);
  await expect(
    page.locator(".neuroglancer-skeleton-node-segment-chip", {
      hasText: /^Preview$/,
    }),
  ).toBeVisible();
  undoHeld.release();
  await ui.waitSaved();
  expect(
    catmaidServer.mutations.map(({ path }) =>
      path.split("/").slice(-2).join("/"),
    ),
  ).toEqual(["treenode/create", "treenode/delete", "treenode/create"]);
  const ids = [...nodeIds, 1002n];
  await expect
    .poll(async () =>
      topology(await readGraph(page, ids, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));
  expect(await readGraph(page, [previewNodeId, 1001n])).toEqual([]);
  expect((await readQueue(page)).recent.map(({ status }) => status)).toEqual([
    "saved",
    "saved",
    "saved",
  ]);
});

test("Undo and Redo of a new root are saved and survive reload", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const center = await ui.panelCenter();
  await page.mouse.move(center.x, center.y);
  await ui.runEdit(async () => {
    await page.keyboard.down("n");
    try {
      await page.mouse.click(center.x + 50, center.y + 30);
    } finally {
      await page.keyboard.up("n");
    }
  });
  await ui.waitSaved();

  await ui.undo();
  await ui.waitSaved();
  expect(catmaidServer.snapshot().map(({ id }) => id)).toEqual([
    101, 102, 103, 201, 202, 203,
  ]);
  await ui.redo();
  await ui.waitSaved();
  await ui.reload([
    ...new Set(
      catmaidServer.snapshot().map(({ skeletonId }) => BigInt(skeletonId)),
    ),
  ]);
  expect(
    topology(
      await readGraph(page, [101n, 102n, 103n, 201n, 202n, 203n, 1002n], {
        completeComponents: true,
      }),
    ),
  ).toEqual(savedTopology(catmaidServer));
});

for (const {
  kind,
  inputPath,
  startInput,
  savedNodeId,
  mergedNodeIds,
  nodeIds,
} of [
  {
    kind: "new root",
    inputPath: "treenode/create",
    startInput: async (ui: SkeletonEditPage) => {
      const center = await ui.panelCenter();
      await ui.page.mouse.move(center.x, center.y);
      await ui.runEdit(async () => {
        await ui.page.keyboard.down("n");
        try {
          await ui.page.mouse.click(center.x + 50, center.y + 30);
        } finally {
          await ui.page.keyboard.up("n");
        }
      });
      return readSelectedNodeId(ui.page);
    },
    savedNodeId: 1001n,
    mergedNodeIds: [201n, 202n, 203n, 1001n],
    nodeIds: [101n, 102n, 103n, 201n, 202n, 203n, 1001n],
  },
  {
    kind: "split",
    inputPath: "skeleton/split",
    startInput: async (ui: SkeletonEditPage) => {
      // The merge must start on a visible skeleton.
      await ui.page.evaluate(() => {
        const viewer = (window as unknown as { viewer: Viewer }).viewer;
        const layer = viewer.layerManager.getLayerByName("Skeletons")!
          .layer as SegmentationUserLayer;
        layer.displayState.hiddenObjectAlpha.value = 0;
      });
      await ui.split(102n);
      return 102n;
    },
    savedNodeId: 102n,
    mergedNodeIds: [102n, 103n, 201n, 202n, 203n],
    nodeIds: [101n, 102n, 103n, 201n, 202n, 203n],
  },
]) {
  test(`a pending Merge stays visible when its ${kind} input saves`, async ({
    page,
    catmaidServer,
  }) => {
    const ui = new SkeletonEditPage(page);
    await ui.open(catmaidServer.sourceUrl);
    const inputHeld = catmaidServer.holdNextMutation(inputPath);
    const inputNodeId = await startInput(ui);
    await inputHeld.received;
    const [source] = await readGraph(page, [inputNodeId]);
    const [target] = await readGraph(page, [203n]);
    const center = await ui.panelCenter();
    const camera = await page.evaluate(() => {
      const viewer = (window as unknown as { viewer: Viewer }).viewer;
      return {
        position: [...viewer.position.value],
        scale: viewer.crossSectionScale.value,
      };
    });
    // Click the provisional root directly: its node-list label is "Preview".
    await ui.runEdit(async () => {
      await page.mouse.move(center.x, center.y);
      await page.keyboard.down("m");
      try {
        for (const node of [source, target]) {
          await page.mouse.click(
            center.x + (node.position[0] - camera.position[0]) / camera.scale,
            center.y + (node.position[1] - camera.position[1]) / camera.scale,
          );
        }
      } finally {
        await page.keyboard.up("m");
      }
    });
    const [mergedTarget] = await readGraph(page, [203n]);
    const previewId = mergedTarget.skeletonId;
    expect(previewId).not.toBe(source.skeletonId);
    const previewChip = page.locator(
      ".neuroglancer-skeleton-node-segment-chip",
      { hasText: /^Preview$/ },
    );
    await expect(previewChip).toBeVisible();

    const mergeHeld = catmaidServer.holdNextMutation("skeleton/join");
    inputHeld.release();
    await mergeHeld.received;
    await expect
      .poll(async () => (await readGraph(page, [savedNodeId]))[0]?.skeletonId)
      .toBe(previewId);
    const merged = await readGraph(page, [savedNodeId], {
      completeComponents: true,
    });
    expect(merged.map(({ id }) => id)).toEqual(mergedNodeIds);
    expect(merged.every(({ skeletonId }) => skeletonId === previewId)).toBe(
      true,
    );
    expect(merged.find(({ id }) => id === 203n)?.parentId).toBe(savedNodeId);
    await expect
      .poll(() => readRenderedNodeIds(page))
      .toEqual(expect.arrayContaining(mergedNodeIds));
    await expect(previewChip).toBeVisible();
    const selected = await page.evaluate(() => {
      const viewer = (window as unknown as { viewer: Viewer }).viewer;
      const layer = viewer.layerManager.getLayerByName("Skeletons")!
        .layer as SegmentationUserLayer;
      return {
        segmentId: layer.skeletonNodeSelection.selected.value?.segmentId,
        visible: [
          ...layer.displayState.segmentationGroupState.value.visibleSegments,
        ],
      };
    });
    expect(selected.segmentId).toBe(previewId);
    expect(selected.visible).toContain(previewId);

    mergeHeld.release();
    await ui.waitSaved();
    await expect
      .poll(async () =>
        topology(await readGraph(page, nodeIds, { completeComponents: true })),
      )
      .toEqual(savedTopology(catmaidServer));
    await expect(previewChip).toHaveCount(0);
    await ui.reload([
      ...new Set(
        catmaidServer.snapshot().map(({ skeletonId }) => BigInt(skeletonId)),
      ),
    ]);
    expect(
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    ).toEqual(savedTopology(catmaidServer));
  });
}

test("when CATMAID swaps the direction of a Merge, a queued Undo of that Merge still matches the saved skeletons", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await reverseNextMerge(page);
  const held = catmaidServer.holdNextMutation("skeleton/join");
  await ui.merge(103n, 203n);
  await held.received;
  await ui.undo();
  held.release();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual([
    [101n, null],
    [102n, 101n],
    [103n, 102n],
    [201n, null],
    [202n, 201n],
    [203n, 202n],
  ]);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));
  expect(
    (await readQueue(page)).recent.every(({ status }) => status === "saved"),
  ).toBe(true);
});

test("when CATMAID swaps the direction of a Merge, Undo, Redo and Undo keep the viewer and CATMAID in agreement, also after reload", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const initialParents = [
    [101n, null],
    [102n, 101n],
    [103n, 102n],
    [201n, null],
    [202n, 201n],
    [203n, 202n],
  ];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await reverseNextMerge(page);
  await ui.merge(103n, 203n);
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual([
    [101n, 102n],
    [102n, 103n],
    [103n, 203n],
    [201n, null],
    [202n, 201n],
    [203n, 202n],
  ]);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));

  await ui.undo();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual(initialParents);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));

  await ui.redo();
  await ui.waitSaved();
  expect(
    new Set(catmaidServer.snapshot().map(({ skeletonId }) => skeletonId)).size,
  ).toBe(1);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));

  await ui.undo();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual(initialParents);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));
  expect(
    (await readQueue(page)).recent.every(({ status }) => status === "saved"),
  ).toBe(true);

  const persisted = savedTopology(catmaidServer);
  const { visible } = await readSegVisibilityState(page);
  const savedSkeletonIds = [
    ...new Set(persisted.map(({ skeletonId }) => skeletonId)),
  ];
  const [splitOffId] = savedSkeletonIds.filter(
    (id) => !visible.includes(String(id)),
  );
  await ui.reload(savedSkeletonIds.filter((id) => id !== splitOffId));
  await ui.toggleSegmentVisibility(splitOffId);
  await ui.inspect(splitOffId);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(persisted);
});

for (const action of ["Delete", "Split"] as const) {
  test(`when CATMAID swaps the direction of a Merge, Undo of a ${action} queued behind it restores the node's parent, confidence and radius`, async ({
    page,
    catmaidServer,
  }) => {
    const initial = catmaidServer.snapshot();
    initial.find(({ id }) => id === 202)!.confidence = 2;
    initial.find(({ id }) => id === 203)!.confidence = 4;
    catmaidServer.reset(initial);
    const ui = new SkeletonEditPage(page);
    await ui.open(catmaidServer.sourceUrl);
    await reverseNextMerge(page);
    const held = catmaidServer.holdNextMutation("skeleton/join");
    await ui.merge(103n, 203n);
    await held.received;
    expect((await readGraph(page, [202n]))[0]).toMatchObject({
      parentId: 203n,
      confidence: 75,
    });
    if (action === "Split") {
      await ui.split(202n);
    } else {
      await ui.selectNode(202n);
      await ui.runEdit(() =>
        page
          .locator(
            '.neuroglancer-selection-details-skeleton-action[title="Delete node"]',
          )
          .click(),
      );
    }
    held.release();
    await ui.waitSaved();

    await ui.undo();
    await ui.waitSaved();
    const saved = catmaidServer.snapshot();
    const restored = saved.find(({ x, y }) => x === 2000 && y === 3000)!;
    expect(restored).toMatchObject({
      parentId: 201,
      confidence: 2,
      radius: 40,
    });
    expect(saved.find(({ id }) => id === 203)?.parentId).toBe(restored.id);
    await expect
      .poll(async () =>
        topology(
          await readGraph(
            page,
            saved.map(({ id }) => BigInt(id)),
            { completeComponents: true },
          ),
        ),
      )
      .toEqual(savedTopology(catmaidServer));
    expect((await readGraph(page, [BigInt(restored.id)]))[0]).toMatchObject({
      confidence: 25,
      radius: 40,
    });
  });
}

test("reroot reverses the full path and preserves values through Undo and Redo", async ({
  page,
  catmaidServer,
}) => {
  const nodeIds = [101n, 102n, 103n, 201n, 202n, 203n];
  const initialParents = [
    [101n, null],
    [102n, 101n],
    [103n, 102n],
    [201n, null],
    [202n, 201n],
    [203n, 202n],
  ];
  const rerootParents = [
    [101n, 102n],
    [102n, 103n],
    [103n, null],
    [201n, null],
    [202n, 201n],
    [203n, 202n],
  ];
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const initial = await readGraph(page, nodeIds, { completeComponents: true });
  const initialSaved = catmaidServer.snapshot();
  await ui.reroot(103n);
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual(rerootParents);
  await expect
    .poll(async () =>
      parentMap(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual([
      [101n, 102n],
      [102n, 103n],
      [103n, null],
      [201n, null],
      [202n, 201n],
      [203n, 202n],
    ]);
  await ui.undo();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual(initialParents);
  await expect
    .poll(() => readGraph(page, nodeIds, { completeComponents: true }))
    .toEqual(initial);
  expect(catmaidServer.snapshot()).toEqual(initialSaved);
  await ui.redo();
  await ui.waitSaved();
  expect(savedParents(catmaidServer)).toEqual(rerootParents);
  await expect
    .poll(async () =>
      topology(await readGraph(page, nodeIds, { completeComponents: true })),
    )
    .toEqual(savedTopology(catmaidServer));
  expect(catmaidServer.mutations.map((r) => r.body.treenode_id)).toEqual([
    "103",
    "101",
    "103",
  ]);
});
