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
import {
  readGraph,
  readQueue,
  readRenderedNodeIds,
} from "./harness/skeleton_edit_page.js";

type Field = "move" | "radius" | "confidence" | "description" | "true-end";
const fields: Field[] = [
  "move",
  "radius",
  "confidence",
  "description",
  "true-end",
];

async function openForField(real: RealSession, field: Field) {
  const { ids } = real;
  // Toggling true-end must keep an existing description.
  if (field === "true-end") {
    await real.api.request(
      `label/treenode/${ids.Aleaf}/update`,
      new URLSearchParams({ tags: "preserve me", delete_existing: "true" }),
    );
    await real.api.recordInitial();
  }
  await real.open();
  return {
    before: real.original,
    id: field === "true-end" ? ids.Aleaf : ids.Amiddle,
  };
}

function fieldEndpoint(field: Field, id: bigint) {
  if (field === "move") return "node/update";
  if (field === "radius") return `treenode/${id}/radius`;
  if (field === "confidence") return `treenodes/${id}/confidence`;
  return `label/treenode/${id}/update`;
}

async function editField(
  real: RealSession,
  field: Field,
  before: ModelNode[],
  id: bigint,
): Promise<Partial<ModelNode>> {
  const { ui } = real;
  if (field === "move") {
    const moved = await real.moved(before, id);
    return { position: moved.find((node) => node.id === id)!.position };
  }
  if (field === "radius") {
    await ui.radius(id, 160);
    return { radius: 160 };
  }
  if (field === "confidence") {
    await ui.confidence(id, 75);
    return { confidence: 75 };
  }
  if (field === "description") {
    await ui.description(id, "Árvore, ramo\nβeta");
    return { description: "Árvore, ramo\nβeta" };
  }
  await ui.trueEnd(id);
  return { isTrueEnd: true };
}

for (const field of fields) {
  test(`${field}: the edit shows at once, is saved to CATMAID and stays after reload`, async ({
    real,
  }) => {
    const { transport } = real;
    const { before, id } = await openForField(real, field);
    const gate = transport.hold(fieldEndpoint(field, id));
    const edited = change(before, id, await editField(real, field, before, id));
    await gate.reached;
    await real.pending(edited);
    await real.persisted(before, { checkViewer: false });
    gate.release();
    await real.saved(edited);
    expect(transport.mutations).toHaveLength(1);
    await real.reload(edited);
  });

  test(`${field}: Undo and Redo save the earlier and the edited value`, async ({
    real,
  }) => {
    const { ui, transport } = real;
    const { before, id } = await openForField(real, field);
    const edited = change(before, id, await editField(real, field, before, id));
    await real.saved(edited);
    await ui.undo();
    await real.saved(before);
    await ui.redo();
    await real.saved(edited);
    expect(transport.mutations).toHaveLength(3);
  });
}

test("clearing a description with an empty, 'ends' or blank value saves no description, through Undo and Redo", async ({
  real,
}) => {
  const { ui, ids, original, transport } = real;
  await real.open();
  const described = change(original, ids.Amiddle, {
    description: "Árvore, ramo\nβeta",
  });
  await ui.description(ids.Amiddle, "Árvore, ramo\nβeta");
  await real.saved(described);
  const cleared = change(original, ids.Amiddle, { description: "" });
  for (const input of ["", "ends", "  \n\t"]) {
    await ui.description(ids.Amiddle, input);
    await real.saved(cleared);
    await ui.undo();
    await real.saved(described);
    await ui.redo();
    await real.saved(cleared);
    await ui.undo();
    await real.saved(described);
  }
  expect(transport.mutations).toHaveLength(13);
});

test("a description draft keeps its focus, text and text Undo when a Move finishes saving", async ({
  real,
}) => {
  const { ui, ids, original, transport } = real;
  await real.open();
  const gate = transport.hold("node/update");
  const moved = await real.moved(original, ids.Amiddle);
  await gate.reached;
  await real.pending(moved);
  const descriptionInput = ui.page.getByRole("textbox", {
    name: "Description",
    exact: true,
  });
  await descriptionInput.focus();
  await descriptionInput.press("ControlOrMeta+a");
  await ui.page.keyboard.type("unfinished description α");
  await expect(descriptionInput).toBeFocused();
  gate.release();
  await real.saved(moved);
  expect(transport.mutations).toHaveLength(1);
  await expect(descriptionInput).toBeFocused();
  await expect(descriptionInput).toHaveValue("unfinished description α");
  const queueBeforeTextUndo = await readQueue(ui.page);
  await descriptionInput.press("ControlOrMeta+z");
  await expect(descriptionInput).not.toHaveValue("unfinished description α");
  await descriptionInput.press("ControlOrMeta+Shift+z");
  await expect(descriptionInput).toHaveValue("unfinished description α");
  expect(await readQueue(ui.page)).toEqual(queueBeforeTextUndo);
  expect(transport.mutations).toHaveLength(1);
  await ui.page.keyboard.type(" completed");
  await ui.runEdit(() => descriptionInput.press("Tab"));
  await real.saved(
    change(moved, ids.Amiddle, {
      description: "unfinished description α completed",
    }),
  );
  expect(transport.mutations).toHaveLength(2);
  await ui.undo();
  await real.saved(moved);
});

test("a Radius draft survives a Move finishing its save, and saves on blur", async ({
  real,
}) => {
  const { ui, ids, original, transport } = real;
  await real.open();
  const acknowledgement = transport.hold("node/update", {
    phase: "afterResponse",
  });
  const moved = await real.moved(original, ids.Amiddle);
  await acknowledgement.reached;
  await real.pending(moved);
  const radiusInput = ui.page.getByRole("spinbutton");
  await radiusInput.fill("123");
  await expect(radiusInput).toBeFocused();
  acknowledgement.release();
  await real.saved(moved);
  expect(transport.mutations).toHaveLength(1);
  await expect(radiusInput).toBeFocused();
  await expect(radiusInput).toHaveValue("123");
  await ui.runEdit(() => radiusInput.press("Tab"));
  await real.saved(change(moved, ids.Amiddle, { radius: 123 }));
  expect(transport.mutations).toHaveLength(2);
  await ui.undo();
  await real.saved(moved);
  await ui.undo();
  await real.saved(original);
});

test("a Radius spinner change made while a Move saves is sent after the Move", async ({
  real,
}) => {
  const { ui, ids, original, transport } = real;
  await real.open();
  const id = ids.Amiddle;
  const acknowledgement = transport.hold("node/update", {
    phase: "afterResponse",
  });
  const moved = await real.moved(original, id);
  await acknowledgement.reached;
  await real.pending(moved);
  const radiusInput = ui.page.getByRole("spinbutton");
  const radiusSave = transport.hold(`treenode/${id}/radius`);
  await radiusInput.focus();
  await ui.runEdit(async () => {
    await radiusInput.press("ArrowUp");
    await expect(radiusInput).toHaveValue("101");
    acknowledgement.release();
  });
  // Wait for the real debounce to dispatch, without blurring the control.
  await radiusSave.reached;
  const resized = change(moved, id, { radius: 101 });
  expect(transport.mutations.map((record) => record.endpoint)).toEqual([
    "node/update",
    `treenode/${id}/radius`,
  ]);
  await real.pending(resized);
  await real.persisted(moved, { checkViewer: false });
  radiusSave.release();
  await real.saved(resized);
  await ui.undo();
  await real.saved(moved);
  await ui.undo();
  await real.saved(original);
});

async function createSavedRootAndChild(real: RealSession) {
  const { ui } = real;
  await ui.createRoot();
  await ui.waitSaved();
  const root = await ui.selected();
  await ui.addChild();
  await ui.waitSaved();
  const child = await ui.selected();
  expect(child.parentId).toBe(root.id);
  const saved = model([root, child]);
  await real.saved(saved);
  return { saved, rootId: root.id, childId: child.id };
}

test.describe("creation", () => {
  test.use({ preset: "empty" });
  test("children added while the root saves get CATMAID's IDs", async ({
    real,
  }) => {
    const { ui, transport } = real;
    await real.open();
    const held = transport.hold("treenode/create");
    const root = await ui.createRoot();
    await held.reached;
    const middle = await ui.addChild();
    const leaf = await ui.addChild();
    const moved = await ui.moveSelected();
    expect(middle.parentId).toBe(root.id);
    expect(leaf.parentId).toBe(middle.id);
    expect(moved.id).toBe(leaf.id);
    expect(moved.position).not.toEqual(leaf.position);
    const preview = model([root, middle, moved]);
    await real.pending(preview);
    await real.persisted([], { checkViewer: false });
    expect(transport.mutations).toHaveLength(1);
    held.release();
    await ui.waitSaved();
    const created = transport.mutations.filter(
      (record) => record.endpoint === "treenode/create",
    );
    expect(created).toHaveLength(3);
    let saved = preview;
    [root, middle, leaf].forEach((node, index) => {
      saved = remap(
        saved,
        node.id,
        BigInt(created[index].response.treenode_id),
      );
    });
    expect(created[1].body.parent_id).toBe(
      String(created[0].response.treenode_id),
    );
    expect(created[2].body.parent_id).toBe(
      String(created[1].response.treenode_id),
    );
    expect(transport.mutations.at(-1)!.body["t[0][0]"]).toBe(
      String(created[2].response.treenode_id),
    );
    await real.saved(saved);
    expect((await ui.selected()).id).toBe(
      BigInt(created[2].response.treenode_id),
    );
    await real.visibleCurrentSegments();
  });

  test("Undo and Redo of a new root, its children and a move recreate them under new CATMAID IDs", async ({
    real,
  }) => {
    const { ui, transport } = real;
    await real.open();
    const held = transport.hold("treenode/create");
    const root = await ui.createRoot();
    await held.reached;
    const middle = await ui.addChild();
    const leaf = await ui.addChild();
    const moved = await ui.moveSelected();
    const preview = model([root, middle, moved]);
    held.release();
    await ui.waitSaved();
    const created = transport.mutations.filter(
      (record) => record.endpoint === "treenode/create",
    );
    let saved = preview;
    [root, middle, leaf].forEach((node, index) => {
      saved = remap(
        saved,
        node.id,
        BigInt(created[index].response.treenode_id),
      );
    });
    await real.saved(saved);
    const beforeMove = change(saved, BigInt(created[2].response.treenode_id), {
      position: leaf.position,
    });
    const undoSteps = [
      beforeMove,
      beforeMove.filter(
        (node) => node.id !== BigInt(created[2].response.treenode_id),
      ),
      beforeMove.filter(
        (node) => node.id === BigInt(created[0].response.treenode_id),
      ),
      [],
    ];
    for (const expected of undoSteps) {
      const heldUndo =
        expected === undoSteps[0]
          ? undefined
          : transport.hold("treenode/delete", { phase: "afterResponse" });
      await ui.undo();
      if (heldUndo) {
        await heldUndo.reached;
        await real.pending(expected);
        heldUndo.release();
      }
      await real.saved(expected);
    }
    let redone = beforeMove;
    for (let index = 0; index < 3; ++index) {
      await ui.redo();
      await ui.waitSaved();
      const id = BigInt(transport.mutations.at(-1)!.response.treenode_id);
      redone = remap(redone, BigInt(created[index].response.treenode_id), id);
      const remainingIds = created
        .slice(index + 1)
        .map((record) => BigInt(record.response.treenode_id));
      await real.persisted(
        redone.filter((node) => !remainingIds.includes(node.id)),
      );
    }
    await ui.redo();
    await ui.waitSaved();
    const recreated = transport.mutations
      .filter((record) => record.endpoint === "treenode/create")
      .slice(-3);
    let restored = saved;
    created.forEach((record, index) => {
      expect(recreated[index].response.treenode_id).not.toBe(
        record.response.treenode_id,
      );
      restored = remap(
        restored,
        BigInt(record.response.treenode_id),
        BigInt(recreated[index].response.treenode_id),
      );
    });
    await real.persisted(restored);
    await real.visibleCurrentSegments();
  });

  test("Undo of a reroot at a new child restores the new root's confidence, repeatedly", async ({
    real,
  }) => {
    const { ui, transport } = real;
    await real.open();
    const { saved, rootId, childId } = await createSavedRootAndChild(real);
    const rerooted = change(
      change(saved, childId, { parentId: null, confidence: 100 }),
      rootId,
      { parentId: childId },
    );
    const gate = transport.hold("skeleton/reroot");
    await ui.reroot(childId);
    await gate.reached;
    await real.pending(rerooted);
    await real.persisted(saved, { checkViewer: false });
    gate.release();
    await real.saved(rerooted);
    for (let cycle = 0; cycle < 2; ++cycle) {
      const confidenceGate = transport.hold(`treenodes/${rootId}/confidence`);
      await ui.undo();
      await confidenceGate.reached;
      await real.pending(saved);
      await real.persisted(change(saved, rootId, { confidence: 100 }), {
        checkViewer: false,
      });
      confidenceGate.release();
      await real.saved(saved);
      if (cycle === 0) {
        await ui.redo();
        await real.saved(rerooted);
      }
    }
  });

  test("Undo of a non-root Merge into a new skeleton restores its root's confidence, repeatedly", async ({
    real,
  }) => {
    const { ui, transport } = real;
    await real.open();
    const { saved, rootId, childId } = await createSavedRootAndChild(real);
    await ui.createRoot({ offset: [-100, 80] });
    await ui.waitSaved();
    const source = await ui.selected();
    const separate = [...saved, ...model([source])];
    const beforeMerge = await real.saved(separate);
    let previousSegment = beforeMerge.find(
      (node) => node.id === rootId,
    )!.skeletonId;
    const merged = change(
      change(separate, childId, { parentId: source.id, confidence: 100 }),
      rootId,
      { parentId: childId },
    );
    const gate = transport.hold("skeleton/join");
    await ui.merge(source.id, childId);
    await gate.reached;
    await real.pending(merged);
    await real.persisted(separate, { checkViewer: false });
    gate.release();
    await real.saved(merged);
    for (let cycle = 0; cycle < 2; ++cycle) {
      const confidenceGate = transport.hold(`treenodes/${rootId}/confidence`);
      await ui.undo();
      await confidenceGate.reached;
      await real.pending(separate);
      await real.persisted(change(separate, rootId, { confidence: 100 }), {
        checkViewer: false,
      });
      confidenceGate.release();
      const savedNodes = await real.saved(separate);
      const currentSegment = savedNodes.find(
        (node) => node.id === rootId,
      )!.skeletonId;
      expect(currentSegment).not.toBe(previousSegment);
      previousSegment = currentSegment;
      await real.visibleCurrentSegments({ hiddenSkeletonsOf: [childId] });
      if (cycle === 0) {
        await ui.redo();
        await real.saved(merged);
      }
    }
  });

  test("a drag that starts before a new root is saved moves the saved node", async ({
    real,
  }) => {
    const { ui, transport } = real;
    await real.open();
    const creation = transport.hold("treenode/create", {
      phase: "afterResponse",
    });
    const provisional = await ui.createRoot({ offset: [-100, -80] });
    const acknowledgement = await creation.reached;
    const permanentId = BigInt(acknowledgement.response.treenode_id);
    // Creating the root centers the viewport on its provisional preview.
    const start = await ui.panelCenter();
    const dragPosition = (id: bigint) =>
      ui.page.evaluate((id) => {
        const layer = (
          window as unknown as { viewer: Viewer }
        ).viewer.layerManager.getLayerByName("Skeletons")!
          .layer as SegmentationUserLayer;
        return Array.from(
          layer.spatialSkeletonEditSession.editTool.getDraggedPosition(id) ??
            [],
        );
      }, id);
    await ui.page.mouse.move(start.x, start.y);
    await ui.page.mouse.down();
    await ui.page.mouse.move(start.x + 20, start.y + 15, { steps: 4 });
    const firstPosition = await dragPosition(provisional.id);
    expect(firstPosition).toHaveLength(3);
    expect(firstPosition).not.toEqual(provisional.position);
    creation.release();
    await ui.waitSaved();
    expect((await ui.selected()).id).toBe(permanentId);
    expect(await dragPosition(permanentId)).toEqual(firstPosition);
    await ui.page.mouse.move(start.x + 40, start.y + 30, { steps: 4 });
    const finalPosition = await dragPosition(permanentId);
    expect(finalPosition).toHaveLength(3);
    expect(finalPosition).not.toEqual(firstPosition);
    const moveGate = transport.hold("node/update");
    await ui.runEdit(() => ui.page.mouse.up());
    const move = await moveGate.reached;
    expect(move.body["t[0][0]"]).toBe(String(permanentId));
    expect(transport.mutations.map((record) => record.endpoint)).toEqual([
      "treenode/create",
      "node/update",
    ]);
    const created = remap(model([provisional]), provisional.id, permanentId);
    const moved = change(created, permanentId, { position: finalPosition });
    await real.pending(moved);
    await real.persisted(created, { checkViewer: false });
    moveGate.release();
    await real.saved(moved);
    await ui.undo();
    await real.saved(created);
    await ui.undo();
    await real.saved([]);
    await ui.redo();
    await ui.waitSaved();
    const replacementId = (await ui.selected()).id;
    expect(replacementId).not.toBe(permanentId);
    await real.saved(remap(created, permanentId, replacementId));
    await ui.redo();
    await real.saved(remap(moved, permanentId, replacementId));
    expect(transport.mutations.at(-1)!.body["t[0][0]"]).toBe(
      String(replacementId),
    );
    await real.visibleCurrentSegments();
  });

  test("a Description draft survives a new root receiving its CATMAID ID", async ({
    real,
  }) => {
    const { ui, transport } = real;
    await real.open();
    const creation = transport.hold("treenode/create", {
      phase: "afterResponse",
    });
    const provisional = await ui.createRoot({ offset: [100, -80] });
    const acknowledgement = await creation.reached;
    const permanentId = BigInt(acknowledgement.response.treenode_id);
    await real.pending(model([provisional]));
    await ui.page
      .getByRole("textbox", { name: "Enter node ID or description" })
      .fill("");
    await ui.page
      .locator('.neuroglancer-skeleton-tree-row[role="button"]')
      .filter({
        has: ui.page.locator(".neuroglancer-skeleton-node-id", {
          hasText: new RegExp(`^${provisional.id}$`),
        }),
      })
      .click();
    const input = ui.page.getByRole("textbox", {
      name: "Description",
      exact: true,
    });
    await input.focus();
    await ui.page.keyboard.insertText("unfinished α\nβ description");
    await input.press("Home");
    await input.press("ArrowRight");
    const caret = () =>
      input.evaluate((element: HTMLTextAreaElement) => ({
        start: element.selectionStart,
        end: element.selectionEnd,
        direction: element.selectionDirection,
      }));
    const beforeCaret = await caret();
    const editor = await input.elementHandle();
    creation.release();
    const created = remap(model([provisional]), provisional.id, permanentId);
    await real.saved(created);
    expect((await ui.selected()).id).toBe(permanentId);
    expect(transport.mutations).toHaveLength(1);
    await expect(input).toBeFocused();
    await expect(input).toHaveValue("unfinished α\nβ description");
    expect(await caret()).toEqual(beforeCaret);
    expect(
      await editor!.evaluate((element) => element === document.activeElement),
    ).toBe(true);
    await input.press("ControlOrMeta+z");
    await expect(input).not.toHaveValue("unfinished α\nβ description");
    await input.press("ControlOrMeta+Shift+z");
    await expect(input).toHaveValue("unfinished α\nβ description");
  });

  test("a Description draft saves before its node is deleted, and Undo and Redo recreate the node under new CATMAID IDs", async ({
    real,
  }) => {
    const { ui, transport } = real;
    await real.open();
    const creation = transport.hold("treenode/create", {
      phase: "afterResponse",
    });
    const provisional = await ui.createRoot({ offset: [100, -80] });
    const acknowledgement = await creation.reached;
    const permanentId = BigInt(acknowledgement.response.treenode_id);
    await ui.page
      .getByRole("textbox", { name: "Enter node ID or description" })
      .fill("");
    await ui.page
      .locator('.neuroglancer-skeleton-tree-row[role="button"]')
      .filter({
        has: ui.page.locator(".neuroglancer-skeleton-node-id", {
          hasText: new RegExp(`^${provisional.id}$`),
        }),
      })
      .click();
    const input = ui.page.getByRole("textbox", {
      name: "Description",
      exact: true,
    });
    await input.focus();
    await ui.page.keyboard.insertText("unfinished α\nβ description");
    creation.release();
    const created = remap(model([provisional]), provisional.id, permanentId);
    await real.saved(created);
    // Release the click only after its blur has saved the draft and redrawn the details.
    await ui.page
      .locator(
        '.neuroglancer-selection-details-skeleton-action[title="Delete node"]',
      )
      .hover();
    await ui.runEdit(async () => {
      await ui.page.mouse.down();
      await expect.poll(() => transport.mutations.length).toBe(2);
      await ui.page.mouse.up();
    });
    const described = change(created, permanentId, {
      description: "unfinished α\nβ description",
    });
    await expect.poll(() => transport.mutations.length).toBe(3);
    await real.saved([]);
    expect(
      transport.mutations.slice(1).map((record) => record.endpoint),
    ).toEqual([`label/treenode/${permanentId}/update`, "treenode/delete"]);
    expect(transport.mutations.at(-1)!.body.treenode_id).toBe(
      String(permanentId),
    );
    await ui.undo();
    await ui.waitSaved();
    const replacementId = BigInt(
      transport.mutations
        .filter((record) => record.endpoint === "treenode/create")
        .at(-1)!.response.treenode_id,
    );
    expect(replacementId).not.toBe(permanentId);
    const recreated = remap(created, permanentId, replacementId);
    const recreatedDescription = remap(described, permanentId, replacementId);
    await real.saved(recreatedDescription);
    await ui.undo();
    await real.saved(recreated);
    await ui.redo();
    await real.saved(recreatedDescription);
    await ui.redo();
    await real.saved([]);
    expect(transport.mutations.at(-1)!.body.treenode_id).toBe(
      String(replacementId),
    );
    await ui.undo();
    await ui.waitSaved();
    const finalId = BigInt(
      transport.mutations
        .filter((record) => record.endpoint === "treenode/create")
        .at(-1)!.response.treenode_id,
    );
    expect(finalId).not.toBe(replacementId);
    const restored = remap(described, permanentId, finalId);
    await real.saved(restored);
    await real.reload(restored);
  });
});

test("adding children branches an existing tree without changing its original nodes", async ({
  real,
}) => {
  const { ui, ids, original, transport } = real;
  await real.open();
  let expected = original;
  for (const offsetY of [25, -25]) {
    const gate = transport.hold("treenode/create");
    const preview = await ui.addChild({
      parentId: ids.Amiddle,
      offset: [30, offsetY],
    });
    expect(preview.parentId).toBe(ids.Amiddle);
    await gate.reached;
    const next = [...expected, ...model([preview])];
    await real.pending(next);
    await real.persisted(expected, { checkViewer: false });
    gate.release();
    await ui.waitSaved();
    const id = BigInt(transport.mutations.at(-1)!.response.treenode_id);
    expected = remap(next, preview.id, id);
    await real.saved(expected);
    expect((await ui.selected()).id).toBe(id);
  }
  await ui.undo();
  await ui.waitSaved();
  await real.persisted(expected.slice(0, -1));
  await ui.undo();
  await real.saved(original);
  await ui.redo();
  await ui.waitSaved();
  const firstChild = expected.find(
    (node) => !original.some((originalNode) => originalNode.id === node.id),
  )!;
  expected = remap(
    expected,
    firstChild.id,
    BigInt(transport.mutations.at(-1)!.response.treenode_id),
  );
  const secondChild = expected.find(
    (node) =>
      node.id !== BigInt(transport.mutations.at(-1)!.response.treenode_id) &&
      !original.some((originalNode) => originalNode.id === node.id),
  )!;
  await real.persisted(expected.filter((node) => node.id !== secondChild.id));
  await ui.redo();
  await ui.waitSaved();
  const oldId = secondChild.id;
  expected = remap(
    expected,
    oldId,
    BigInt(transport.mutations.at(-1)!.response.treenode_id),
  );
  await real.persisted(expected);
  await real.visibleCurrentSegments();
  await real.reload(expected);
});

const deletions = [
  { name: "an internal chain node", preset: "chain", target: "Amiddle" },
  { name: "a branch node", preset: "branch", target: "Amiddle" },
  { name: "a singleton", preset: "singleton", target: "Aroot" },
] as const;
for (const item of deletions)
  test.describe(item.name, () => {
    test.use({
      preset: item.preset,
      seedOverrides: {
        [item.target]: {
          radius: 140,
          confidence: 75,
          description: "restore, détails",
          isTrueEnd: item.name === "a singleton",
        },
      },
    });
    test(`Undo of deleting ${item.name} restores it with its properties under a new ID`, async ({
      real,
    }) => {
      const { ui, original, ids, transport } = real;
      const id = ids[item.target];
      const deleted = original.find((node) => node.id === id)!;
      const after = original
        .filter((node) => node.id !== id)
        .map((node) => ({
          ...node,
          parentId: node.parentId === id ? deleted.parentId : node.parentId,
        }));
      await real.open();
      const forward = transport.hold("treenode/delete");
      await ui.deleteNode(id);
      await forward.reached;
      await real.pending(after);
      await real.persisted(original, { checkViewer: false });
      forward.release();
      await real.saved(after);
      const restoreEndpoint = original.some((node) => node.parentId === id)
        ? "treenode/insert"
        : "treenode/create";
      // The restored node's ID is not known until CATMAID replies.
      const restore = transport.hold(restoreEndpoint, {
        phase: "afterResponse",
      });
      await ui.undo();
      const creation = await restore.reached;
      const restoredId = BigInt(creation.response.treenode_id);
      expect(restoredId).not.toBe(id);
      // Until CATMAID replies, the restored node has a provisional ID.
      const selected = await ui.selected();
      const preview = await readGraph(
        ui.page,
        [...real.knownIds, selected.id],
        { completeComponents: true },
      );
      const provisional = preview.find(
        (node) => !after.some((existing) => existing.id === node.id),
      );
      expect(provisional).toBeDefined();
      await real.pending(remap(original, id, provisional!.id));
      restore.release();
      const restored = remap(original, id, restoredId);
      await real.saved(restored);
      expect((await ui.selected()).id).toBe(restoredId);
      expect(
        transport.mutations.some(
          (record) => record.endpoint === restoreEndpoint,
        ),
      ).toBe(true);
      if (item.name === "a singleton") {
        await expect
          .poll(() => readRenderedNodeIds(ui.page))
          .toEqual([restoredId]);
      }
      const deletion = transport.hold("treenode/delete");
      await ui.redo();
      await deletion.reached;
      await real.pending(after);
      if (item.name === "a singleton") {
        await expect.poll(() => readRenderedNodeIds(ui.page)).toEqual([]);
      }
      deletion.release();
      await real.saved(after);
      if (item.name === "a singleton") {
        await expect.poll(() => readRenderedNodeIds(ui.page)).toEqual([]);
      }
      expect(transport.mutations.at(-1)!.body.treenode_id).toBe(
        String(restoredId),
      );
    });

    test(`Undo after Redo of deleting ${item.name} restores it again under another new ID`, async ({
      real,
    }) => {
      const { ui, original, ids, transport } = real;
      const id = ids[item.target];
      const deleted = original.find((node) => node.id === id)!;
      const after = original
        .filter((node) => node.id !== id)
        .map((node) => ({
          ...node,
          parentId: node.parentId === id ? deleted.parentId : node.parentId,
        }));
      await real.open();
      await ui.deleteNode(id);
      await real.saved(after);
      const restoreEndpoint = original.some((node) => node.parentId === id)
        ? "treenode/insert"
        : "treenode/create";
      await ui.undo();
      await ui.waitSaved();
      await ui.redo();
      await real.saved(after);
      await ui.undo();
      await ui.waitSaved();
      const nextId = BigInt(
        transport.mutations
          .filter((record) => record.endpoint === restoreEndpoint)
          .at(-1)!.response.treenode_id,
      );
      await real.persisted(remap(original, id, nextId));
      await real.visibleCurrentSegments();
      await real.reload(remap(original, id, nextId));
    });
  });

test.describe("root with one child", () => {
  test.use({
    preset: "rootChild",
    seedOverrides: {
      Aroot: { radius: 140, description: "original root, détails" },
      Amiddle: { confidence: 75 },
    },
  });
  test("reroot then delete the former root and restore the original tree", async ({
    real,
  }) => {
    const { ui, original, ids, transport } = real;
    await real.open();
    await ui.selectNode(ids.Aroot);
    await expect(
      ui.page
        .getByTitle(
          "Reroot the skeleton manually before deleting the current root node.",
          { exact: true },
        )
        .filter({ has: ui.page.locator("svg") })
        .first(),
    ).toBeDisabled();
    const rerooted = change(
      change(original, ids.Aroot, { parentId: ids.Amiddle, confidence: 75 }),
      ids.Amiddle,
      { parentId: null, confidence: 100 },
    );
    await ui.reroot(ids.Amiddle);
    await real.saved(rerooted);
    const deleted = rerooted.filter((node) => node.id !== ids.Aroot);
    const forward = transport.hold("treenode/delete");
    await ui.deleteNode(ids.Aroot);
    await forward.reached;
    await real.pending(deleted);
    await real.persisted(rerooted, { checkViewer: false });
    forward.release();
    await real.saved(deleted);
    const restore = transport.hold("treenode/create", {
      phase: "afterResponse",
    });
    await ui.undo();
    const request = await restore.reached;
    const temporary = (await ui.selected()).id;
    await real.pending(remap(rerooted, ids.Aroot, temporary));
    restore.release();
    const replacement = BigInt(request.response.treenode_id);
    expect(replacement).not.toBe(ids.Aroot);
    await real.saved(remap(rerooted, ids.Aroot, replacement));
    await ui.undo();
    await real.saved(remap(original, ids.Aroot, replacement));
    await ui.redo();
    await real.saved(remap(rerooted, ids.Aroot, replacement));
    await ui.redo();
    await real.saved(deleted);
    expect(transport.mutations.at(-1)!.body.treenode_id).toBe(
      String(replacement),
    );
    await ui.undo();
    await ui.waitSaved();
    const next = BigInt(
      transport.mutations.findLast(
        (record) => record.endpoint === "treenode/create",
      )!.response.treenode_id,
    );
    await real.saved(remap(rerooted, ids.Aroot, next));
    await ui.undo();
    await real.saved(remap(original, ids.Aroot, next));
    await real.visibleCurrentSegments();
    await real.reload(remap(original, ids.Aroot, next));
  });
});
