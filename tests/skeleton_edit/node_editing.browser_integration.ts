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
import { test } from "./harness/fixtures.js";
import {
  readGraph,
  readQueue,
  SkeletonEditPage,
} from "./harness/skeleton_edit_page.js";

test("Delete survives a panel redraw from a description blur during a mouse press", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const input = page.getByRole("textbox", { name: "Description", exact: true });
  await ui.selectNode(102n);
  await input.fill("saved before deleting");
  // A real press spans frames, so blur must save without replacing the pressed Delete button.
  await ui.runEdit(() =>
    page
      .locator(
        '.neuroglancer-selection-details-skeleton-action[title="Delete node"]',
      )
      .click({ delay: 150 }),
  );
  await expect
    .poll(() => catmaidServer.mutations.map(({ path }) => path))
    .toEqual(["label/treenode/102/update", "treenode/delete"]);
  await ui.waitSaved();
  expect(await readGraph(page, [102n])).toEqual([]);
  expect(catmaidServer.snapshot().some(({ id }) => id === 102)).toBe(false);
  expect((await readQueue(page)).recent.map(({ status }) => status)).toEqual([
    "saved",
    "saved",
  ]);
});

test("Delete survives a panel redraw from a save acknowledgement during a mouse press", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const input = page.getByRole("textbox", { name: "Description", exact: true });
  const held = catmaidServer.holdNextMutation("node/update");
  await ui.move(102n, 15, 15);
  await held.received;
  await input.focus();
  held.release();
  await ui.waitSaved();
  await expect(input).toBeFocused();
  await ui.runEdit(() =>
    page
      .locator(
        '.neuroglancer-selection-details-skeleton-action[title="Delete node"]',
      )
      .click({ delay: 150 }),
  );
  await expect
    .poll(() => catmaidServer.mutations.map(({ path }) => path))
    .toEqual(["node/update", "treenode/delete"]);
  await ui.waitSaved();
  expect(await readGraph(page, [102n])).toEqual([]);
  expect(catmaidServer.snapshot().some(({ id }) => id === 102)).toBe(false);
  expect((await readQueue(page)).recent.map(({ status }) => status)).toEqual([
    "saved",
    "saved",
  ]);
});

test("Delete survives CATMAID confirming a Move during a press without a focused editor", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const held = catmaidServer.holdNextMutation("node/update");
  await ui.move(102n, 15, 15);
  await held.received;
  await expect(
    page.getByRole("textbox", { name: "Description", exact: true }),
  ).not.toBeFocused();
  const button = page.locator(
    '.neuroglancer-selection-details-skeleton-action[title="Delete node"]',
  );
  await ui.runEdit(async () => {
    await button.hover();
    await page.mouse.down();
    try {
      held.release();
      await ui.waitSaved();
      // Let the acknowledgement's queued redraw run before releasing Delete.
      await page.evaluate(
        () =>
          new Promise<void>((resolve) =>
            requestAnimationFrame(() => resolve()),
          ),
      );
    } finally {
      await page.mouse.up();
    }
  });
  await ui.waitSaved();
  expect(catmaidServer.mutations.map(({ path }) => path)).toEqual([
    "node/update",
    "treenode/delete",
  ]);
  expect(await readGraph(page, [102n])).toEqual([]);
  expect(catmaidServer.snapshot().some(({ id }) => id === 102)).toBe(false);
  expect((await readQueue(page)).recent.map(({ status }) => status)).toEqual([
    "saved",
    "saved",
  ]);
});

test("Confidence keeps keyboard focus when CATMAID confirms a Move", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const held = catmaidServer.holdNextMutation("node/update");
  await ui.move(102n, 15, 15);
  await held.received;
  // Finish rendering the initial Move preview before entering Confidence.
  const redraw = () =>
    page.evaluate(
      () =>
        new Promise<void>((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
        ),
    );
  await redraw();
  const radius = page.getByRole("spinbutton");
  const confidence = page.locator(
    "select.neuroglancer-selection-details-skeleton-properties-input",
  );
  await radius.focus();
  await radius.press("Tab");
  await expect(confidence).toBeFocused();
  const editor = await confidence.elementHandle();
  held.release();
  await ui.waitSaved();
  await redraw();
  expect(await editor!.evaluate((element) => element.isConnected)).toBe(true);
  await expect(confidence).toBeFocused();
  // Arrow keys open the list on macOS instead of changing the value.
  await ui.runEdit(async () => {
    await confidence.selectOption("75");
  });
  await ui.waitSaved();
  expect((await readGraph(page, [102n]))[0].confidence).toBe(75);
  expect(
    catmaidServer.snapshot().find(({ id }) => id === 102)?.confidence,
  ).toBe(4);
  expect(catmaidServer.mutations.map(({ path }) => path)).toEqual([
    "node/update",
    "treenodes/102/confidence",
  ]);
  expect((await readQueue(page)).recent.map(({ status }) => status)).toEqual([
    "saved",
    "saved",
  ]);
});

test("Description can return to its original value while switching between property editors", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.selectNode(102n);
  const [original] = await readGraph(page, [102n]);
  const description = page.getByRole("textbox", {
    name: "Description",
    exact: true,
  });
  const radius = page.getByRole("spinbutton");
  const editor = await description.elementHandle();
  await ui.runEdit(async () => {
    await description.fill("Checked");
    // Keep the view alive in another protected editor across the save.
    await radius.click();
  });
  await ui.waitSaved();
  await expect(radius).toBeFocused();
  expect((await readGraph(page, [102n]))[0].description).toBe("Checked");

  await ui.runEdit(async () => {
    await description.click();
    await description.fill(original.description ?? "");
    await radius.click();
  });
  await ui.waitSaved();
  expect(await editor!.evaluate((element) => element.isConnected)).toBe(true);
  expect((await readGraph(page, [102n]))[0].description).toBe(
    original.description,
  );
  expect(
    catmaidServer.mutations.map(({ path, body }) => [
      path,
      body.tags ?? body.tag,
    ]),
  ).toEqual([
    ["label/treenode/102/update", "Checked"],
    ["label/treenode/102/remove", "Checked"],
  ]);

  // A third edit also becomes the comparison value for an unchanged blur.
  await ui.runEdit(async () => {
    await description.click();
    await description.fill("Checked again");
    await radius.click();
  });
  await ui.waitSaved();
  await description.click();
  await radius.click();
  expect((await readQueue(page)).entries).toHaveLength(3);
  expect(catmaidServer.mutations).toHaveLength(3);

  await ui.undo();
  await ui.waitSaved();
  expect((await readGraph(page, [102n]))[0].description).toBe(
    original.description,
  );
  await ui.redo();
  await ui.waitSaved();
  expect((await readGraph(page, [102n]))[0].description).toBe("Checked again");
});

test("a rejected Radius can be retried while switching between property editors", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.selectNode(102n);
  const [original] = await readGraph(page, [102n]);
  const description = page.getByRole("textbox", {
    name: "Description",
    exact: true,
  });
  const radius = page.getByRole("spinbutton");
  const editor = await radius.elementHandle();
  const blocked = Promise.withResolvers<void>();
  const intercepted = Promise.withResolvers<void>();
  // Reject before applying the mutation, then let the retry reach the mock server.
  await page.route(
    "**/treenode/102/radius",
    async (route) => {
      intercepted.resolve();
      await blocked.promise;
      await route.fulfill({
        status: 409,
        contentType: "application/json",
        body: JSON.stringify({ error: "Radius rejected for recovery test" }),
      });
    },
    { times: 1 },
  );
  try {
    await ui.runEdit(async () => {
      await radius.fill("80");
      await description.click();
    });
    await intercepted.promise;
    await expect(description).toBeFocused();
    await expect(radius).toBeEnabled();
    expect((await readGraph(page, [102n]))[0].radius).toBe(80);
  } finally {
    blocked.resolve();
  }
  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);
  expect((await readGraph(page, [102n]))[0].radius).toBe(original.radius);
  expect((await readQueue(page)).recent[0].status).toBe("not-saved");
  expect(catmaidServer.mutations).toHaveLength(0);

  await ui.runEdit(async () => {
    await radius.click();
    await radius.fill("81");
    await radius.fill("80");
    await description.click();
  });
  await ui.waitSaved();
  expect(await editor!.evaluate((element) => element.isConnected)).toBe(true);
  expect((await readGraph(page, [102n]))[0].radius).toBe(80);
  expect(catmaidServer.snapshot().find(({ id }) => id === 102)?.radius).toBe(
    80,
  );
  expect(catmaidServer.mutations.map(({ path }) => path)).toEqual([
    "treenode/102/radius",
  ]);
  expect((await readQueue(page)).recent.map(({ status }) => status)).toEqual([
    "saved",
    "not-saved",
  ]);
  await ui.undo();
  await ui.waitSaved();
  expect((await readGraph(page, [102n]))[0].radius).toBe(original.radius);
});

test("choosing the saved Confidence after rejection preserves Redo", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.selectNode(103n);
  const [original] = await readGraph(page, [103n]);
  const description = page.getByRole("textbox", {
    name: "Description",
    exact: true,
  });
  const radius = page.getByRole("spinbutton");
  const confidence = page.locator(
    "select.neuroglancer-selection-details-skeleton-properties-input",
  );
  const changeProperty = async () => {
    await confidence.selectOption("75");
  };
  const redraw = () =>
    page.evaluate(
      () =>
        new Promise<void>((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
        ),
    );
  await expect(
    page.getByRole("button", { name: "Nothing to undo.", exact: true }),
  ).toBeDisabled();
  await expect(
    page.getByRole("button", { name: "Nothing to redo.", exact: true }),
  ).toBeDisabled();
  await ui.runEdit(async () => {
    await description.fill("keep this Redo");
    await description.press("Tab");
  });
  await ui.waitSaved();
  await ui.undo();
  await ui.waitSaved();
  const redo = page.getByRole("button", {
    name: "Redo Edit node description",
    exact: true,
  });
  await expect(redo).toBeEnabled();

  const blocked = Promise.withResolvers<void>();
  const intercepted = Promise.withResolvers<void>();
  // Intercept before applying the request so recovery must preserve Redo.
  await page.route(
    "**/treenodes/103/confidence",
    async (route) => {
      intercepted.resolve();
      await blocked.promise;
      await route.fulfill({
        status: 409,
        contentType: "application/json",
        body: JSON.stringify({
          error: "Confidence rejected for recovery test",
        }),
      });
    },
    { times: 1 },
  );
  try {
    await ui.runEdit(changeProperty);
    await intercepted.promise;
    await expect(confidence).toBeEnabled();
    await radius.focus();
    await radius.press("Tab");
    await expect(confidence).toBeFocused();
    expect((await readGraph(page, [103n]))[0].confidence).toBe(75);
  } finally {
    blocked.resolve();
  }
  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);
  await redraw();
  await expect(confidence).toBeFocused();
  expect((await readGraph(page, [103n]))[0].confidence).toBe(
    original.confidence,
  );
  expect((await readQueue(page)).canRedo).toBe(true);

  // Return the preserved control to the value rollback already restored.
  await expect(confidence).toHaveValue("75");
  await confidence.selectOption("100");
  await redraw();
  const queue = await readQueue(page);
  expect(queue.canRedo).toBe(true);
  expect(queue.entries).toHaveLength(3);
  expect(queue.recent.map(({ status }) => status)).toEqual([
    "not-saved",
    "saved",
    "saved",
  ]);
  expect(catmaidServer.mutations.map(({ path }) => path)).toEqual([
    "label/treenode/103/update",
    "label/treenode/103/remove",
  ]);
  await expect(redo).toBeEnabled();
  await ui.redo();
  await ui.waitSaved();
  expect((await readGraph(page, [103n]))[0].description).toBe("keep this Redo");

  // The previously rejected value remains a valid new edit and Undo target.
  await ui.runEdit(changeProperty);
  await ui.waitSaved();
  expect((await readGraph(page, [103n]))[0].confidence).toBe(75);
  const saved = catmaidServer.snapshot().find(({ id }) => id === 103)!;
  expect(saved.confidence).toBe(4);
  await ui.undo();
  await ui.waitSaved();
  expect((await readGraph(page, [103n]))[0].confidence).toBe(
    original.confidence,
  );
});

test("a rejected move cancels its child and preserves Undo of a saved description", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.selectNode(102n);
  const [original] = await readGraph(page, [102n]);
  await ui.runEdit(async () => {
    const description = page.getByRole("textbox", {
      name: "Description",
      exact: true,
    });
    await description.fill("checked");
    await description.press("Tab");
  });
  await ui.waitSaved();

  let release!: () => void;
  const blocked = new Promise<void>((resolve) => {
    release = resolve;
  });
  let received!: () => void;
  const intercepted = new Promise<void>((resolve) => {
    received = resolve;
  });
  // The mock's response hold applies the mutation first, so it cannot simulate a rejection.
  await page.route(
    "**/node/update",
    async (route) => {
      received();
      await blocked;
      await route.fulfill({
        status: 409,
        contentType: "application/json",
        body: JSON.stringify({ error: "Move rejected for recovery test" }),
      });
    },
    { times: 1 },
  );
  try {
    await ui.move(102n, 24, 16);
    await intercepted;
    expect((await readGraph(page, [102n]))[0].position).not.toEqual(
      original.position,
    );
    const center = await ui.panelCenter();
    await ui.runEdit(async () => {
      await page.keyboard.down("Shift");
      try {
        await page.mouse.click(center.x + 60, center.y + 40);
      } finally {
        await page.keyboard.up("Shift");
      }
    });
    await expect
      .poll(
        async () =>
          (await readGraph(page, [102n], { completeComponents: true })).length,
      )
      .toBe(4);
    expect(catmaidServer.mutations).toHaveLength(1);
  } finally {
    release();
  }
  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);
  expect((await readGraph(page, [102n]))[0]).toMatchObject({
    position: original.position,
    description: "checked",
  });
  expect(
    await readGraph(page, [102n], { completeComponents: true }),
  ).toHaveLength(3);
  expect((await readQueue(page)).recent.map(({ status }) => status)).toEqual([
    "not-saved",
    "not-saved",
    "saved",
  ]);
  expect((await readQueue(page)).canUndo).toBe(true);
  expect((await readQueue(page)).canRedo).toBe(false);
  expect(catmaidServer.mutations).toHaveLength(1);
  await ui.showQueue();
  await expect(page.getByText("Not saved", { exact: true })).toHaveCount(2);
  await ui.showSkeleton();
  await ui.undo();
  await ui.waitSaved();
  expect((await readGraph(page, [102n]))[0].description).toBe(
    original.description,
  );
  await ui.move(102n, 12, 8);
  await ui.waitSaved();
  const [saved] = await readGraph(page, [102n]);
  expect(saved.position).not.toEqual(original.position);
  expect(catmaidServer.mutations).toHaveLength(3);
  await page.reload();
  await ui.inspect(10n);
  expect((await readGraph(page, [102n]))[0]).toMatchObject({
    position: saved.position,
    description: original.description,
  });
});

test("a move shows at once, and Undo before the move is sent cancels it until Redo", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const [originalA, originalB] = await readGraph(page, [102n, 202n]);
  const held = catmaidServer.holdNextMutation("node/update");
  await ui.move(102n, 24, 16);
  await held.received;
  const [movedA] = await readGraph(page, [102n]);
  expect(movedA.position).not.toEqual(originalA.position);
  expect((await readQueue(page)).pending).toBe(true);

  await ui.move(202n, 18, 12);
  const [movedB] = await readGraph(page, [202n]);
  expect(movedB.position).not.toEqual(originalB.position);
  expect(catmaidServer.mutations).toHaveLength(1);
  expect(
    catmaidServer.snapshot().find((node) => node.id === 202),
  ).toMatchObject({
    x: originalB.position[0],
    y: originalB.position[1],
    z: originalB.position[2],
  });
  await ui.showQueue();
  await expect(page.getByText("Saving", { exact: true })).toBeVisible();
  await expect(page.getByText("Queued", { exact: true })).toBeVisible();
  await ui.showSkeleton();
  await ui.undo();
  await expect
    .poll(async () => (await readGraph(page, [202n]))[0].position)
    .toEqual(originalB.position);
  expect(catmaidServer.mutations).toHaveLength(1);
  held.release();
  await expect.poll(async () => (await readQueue(page)).pending).toBe(false);
  expect(catmaidServer.mutations).toHaveLength(1);

  await ui.redo();
  await ui.waitSaved();
  await expect.poll(() => catmaidServer.mutations.length).toBe(2);
  expect((await readGraph(page, [202n]))[0].position).toEqual(movedB.position);
  expect(
    catmaidServer.snapshot().find((node) => node.id === 102),
  ).toMatchObject({
    x: movedA.position[0],
    y: movedA.position[1],
    z: movedA.position[2],
  });
  expect(
    catmaidServer.snapshot().find((node) => node.id === 202),
  ).toMatchObject({
    x: movedB.position[0],
    y: movedB.position[1],
    z: movedB.position[2],
  });
  expect(
    catmaidServer.mutations.map((mutation) => mutation.body["t[0][0]"]),
  ).toEqual(["102", "202"]);
});

test("Undo of a saving move shows the old position at once and sends it after CATMAID confirms the move", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const [original] = await readGraph(page, [102n]);
  const held = catmaidServer.holdNextMutation("node/update");
  await ui.move(102n, 30, 20);
  await held.received;
  const [moved] = await readGraph(page, [102n]);
  expect(moved.position).not.toEqual(original.position);

  await ui.undo();
  await expect
    .poll(async () => (await readGraph(page, [102n]))[0].position)
    .toEqual(original.position);
  expect((await readQueue(page)).pending).toBe(true);
  expect(catmaidServer.mutations).toHaveLength(1);
  expect(
    catmaidServer.snapshot().find((node) => node.id === 102),
  ).toMatchObject({
    x: moved.position[0],
    y: moved.position[1],
    z: moved.position[2],
  });
  held.release();
  await ui.waitSaved();
  expect(catmaidServer.mutations).toHaveLength(2);
  expect(
    catmaidServer.snapshot().find((node) => node.id === 102),
  ).toMatchObject({
    x: original.position[0],
    y: original.position[1],
    z: original.position[2],
  });
  await ui.redo();
  await ui.waitSaved();
  expect(catmaidServer.mutations).toHaveLength(3);
  expect((await readGraph(page, [102n]))[0].position).toEqual(moved.position);
  expect(catmaidServer.mutations.map((mutation) => mutation.path)).toEqual([
    "node/update",
    "node/update",
    "node/update",
  ]);
});

for (const { field, nextValue, path, edit } of [
  {
    field: "radius",
    nextValue: 80,
    path: "treenode/102/radius",
    edit: (ui: SkeletonEditPage) => ui.radius(102n, 80),
  },
  {
    field: "confidence",
    nextValue: 75,
    path: "treenodes/102/confidence",
    edit: (ui: SkeletonEditPage) =>
      ui.runEdit(async () => {
        await ui.page
          .locator(
            "select.neuroglancer-selection-details-skeleton-properties-input",
          )
          .selectOption("75");
      }),
  },
  {
    field: "description",
    nextValue: "Browser queue QA",
    path: "label/treenode/102/update",
    edit: (ui: SkeletonEditPage) =>
      ui.runEdit(async () => {
        const input = ui.page.getByRole("textbox", {
          name: "Description",
          exact: true,
        });
        await input.fill("Browser queue QA");
        await input.press("Tab");
      }),
  },
] as const) {
  test(`${field} edit, Undo, and Redo preserve the final value after reload`, async ({
    page,
    catmaidServer,
  }) => {
    const ui = new SkeletonEditPage(page);
    await ui.open(catmaidServer.sourceUrl);
    await ui.selectNode(102n);
    const [original] = await readGraph(page, [102n]);
    const held = catmaidServer.holdNextMutation(path);
    await edit(ui);
    await held.received;
    await expect
      .poll(async () => (await readGraph(page, [102n]))[0][field])
      .toBe(nextValue);
    expect((await readQueue(page)).pending).toBe(true);
    held.release();
    await ui.waitSaved();
    expect(catmaidServer.mutations).toHaveLength(1);

    await ui.undo();
    await ui.waitSaved();
    await expect
      .poll(async () => (await readGraph(page, [102n]))[0][field])
      .toBe(original[field]);
    expect(catmaidServer.mutations).toHaveLength(2);
    await ui.redo();
    await ui.waitSaved();
    await expect
      .poll(async () => (await readGraph(page, [102n]))[0][field])
      .toBe(nextValue);
    expect(catmaidServer.mutations).toHaveLength(3);

    await page.reload();
    await ui.inspect(10n);
    await expect
      .poll(async () => (await readGraph(page, [102n]))[0][field])
      .toBe(nextValue);
    expect((await readQueue(page)).canUndo).toBe(false);
    expect((await readQueue(page)).canRedo).toBe(false);
  });
}

test("true-end labels survive Undo, Redo, and a fresh inspection", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.selectNode(103n);
  await ui.runEdit(() =>
    page.getByRole("button", { name: /^(\S+ )?True end$/ }).click(),
  );
  await expect
    .poll(async () => (await readGraph(page, [103n]))[0].isTrueEnd)
    .toBe(true);
  await ui.waitSaved();
  expect(catmaidServer.mutations).toHaveLength(1);
  await ui.undo();
  await ui.waitSaved();
  expect((await readGraph(page, [103n]))[0].isTrueEnd).toBe(false);
  expect(catmaidServer.mutations).toHaveLength(2);
  await ui.redo();
  await ui.waitSaved();
  expect((await readGraph(page, [103n]))[0].isTrueEnd).toBe(true);
  expect(catmaidServer.mutations).toHaveLength(3);
  await page.reload();
  await ui.inspect(10n);
  expect((await readGraph(page, [103n]))[0].isTrueEnd).toBe(true);
  expect(
    catmaidServer.snapshot().find((node) => node.id === 103)?.labels,
  ).toContain("ends");
});

test("deleting a leaf restores its parent and position under a fresh ID on Undo", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.selectNode(103n);
  const [original] = await readGraph(page, [103n]);
  const held = catmaidServer.holdNextMutation("treenode/delete");
  await ui.runEdit(() =>
    page
      .locator(
        '.neuroglancer-selection-details-skeleton-action[title="Delete node"]',
      )
      .click(),
  );
  await held.received;
  expect(await readGraph(page, [103n])).toEqual([]);
  held.release();
  await ui.waitSaved();
  expect(catmaidServer.mutations).toHaveLength(1);
  await ui.undo();
  await ui.waitSaved();
  const restored = catmaidServer.snapshot().find((node) => node.id > 1000)!;
  expect(restored).toMatchObject({
    parentId: Number(original.parentId),
    skeletonId: Number(original.skeletonId),
    x: original.position[0],
    y: original.position[1],
    z: original.position[2],
  });
  expect((await readGraph(page, [BigInt(restored.id)]))[0]).toMatchObject({
    id: BigInt(restored.id),
    parentId: original.parentId,
    skeletonId: original.skeletonId,
    position: original.position,
  });
  expect(catmaidServer.snapshot()).toHaveLength(6);
  expect(catmaidServer.mutations.map((mutation) => mutation.path)).toEqual([
    "treenode/delete",
    "treenode/create",
    "treenode/1001/radius",
    "treenodes/1001/confidence",
  ]);
  expect(restored.radius).toBe(original.radius);
  expect(restored.confidence).toBe(5);
  expect((await readGraph(page, [BigInt(restored.id)]))[0]).toMatchObject({
    radius: original.radius,
    confidence: original.confidence,
  });
  await ui.redo();
  await ui.waitSaved();
  expect(catmaidServer.mutations).toHaveLength(5);
  expect(catmaidServer.mutations[4].body.treenode_id).toBe(String(restored.id));
  expect(catmaidServer.snapshot()).toHaveLength(5);
  expect(await readGraph(page, [103n, BigInt(restored.id)])).toEqual([]);
});

test("two layers on the same CATMAID project show previews independently, while their saves go one at a time in order", async ({
  page,
  catmaidServer,
}) => {
  const first = new SkeletonEditPage(page);
  const second = new SkeletonEditPage(page, "Second");
  await first.open(catmaidServer.sourceUrl, { secondLayer: true });
  await second.inspect(20n);
  const held = catmaidServer.holdNextMutation("treenode/101/radius");
  await first.radius(101n, 80);
  await held.received;
  await second.radius(201n, 120);
  expect((await readGraph(page, [101n]))[0].radius).toBe(80);
  expect(
    (await readGraph(page, [201n], { layerName: "Second" }))[0].radius,
  ).toBe(120);
  expect((await readQueue(page)).pending).toBe(true);
  expect((await readQueue(page, "Second")).pending).toBe(true);
  expect(catmaidServer.mutations).toHaveLength(1);
  expect(catmaidServer.snapshot().find((node) => node.id === 201)?.radius).toBe(
    40,
  );
  await second.showQueue();
  await expect(page.getByText("Queued", { exact: true })).toBeVisible();
  held.release();
  await Promise.all([first.waitSaved(), second.waitSaved()]);
  expect(catmaidServer.mutations.map((mutation) => mutation.path)).toEqual([
    "treenode/101/radius",
    "treenode/201/radius",
  ]);
  expect(catmaidServer.mutations[1].startedAt).toBeGreaterThanOrEqual(
    catmaidServer.mutations[0].completedAt!,
  );
  expect(catmaidServer.snapshot().find((node) => node.id === 101)?.radius).toBe(
    80,
  );
  expect(catmaidServer.snapshot().find((node) => node.id === 201)?.radius).toBe(
    120,
  );
});

test("children and a move added while a new root is saving use CATMAID's IDs", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  const center = await ui.panelCenter();
  const selectedNode = async () => {
    const id = await page.evaluate(() => {
      const viewer = (window as unknown as { viewer: Viewer }).viewer;
      const layer = viewer.layerManager.getLayerByName("Skeletons")!
        .layer as SegmentationUserLayer;
      return layer.skeletonNodeSelection.selected.value?.nodeId;
    });
    expect(id).toBeDefined();
    const [node] = await readGraph(page, [id!]);
    expect(node).toBeDefined();
    return node;
  };
  const held = catmaidServer.holdNextMutation("treenode/create");
  await page.mouse.move(center.x, center.y);
  await ui.runEdit(async () => {
    await page.keyboard.down("n");
    try {
      await page.mouse.click(center.x, center.y);
    } finally {
      await page.keyboard.up("n");
    }
  });
  await held.received;
  const previewRoot = await selectedNode();
  expect(previewRoot.parentId).toBeNull();
  expect([10n, 20n]).not.toContain(previewRoot.skeletonId);
  const childPoint = { x: center.x + 40, y: center.y + 30 };
  await ui.runEdit(async () => {
    await page.keyboard.down("Shift");
    try {
      await page.mouse.click(childPoint.x, childPoint.y);
    } finally {
      await page.keyboard.up("Shift");
    }
  });
  const previewChild = await selectedNode();
  expect(previewChild.parentId).toBe(previewRoot.id);
  expect(previewChild.skeletonId).toBe(previewRoot.skeletonId);
  expect(catmaidServer.mutations).toHaveLength(1);
  // Adding a child centers the camera and opens its selection details.
  const childCenter = await ui.panelCenter();
  await page.mouse.move(childCenter.x, childCenter.y);
  await ui.runEdit(async () => {
    await page.mouse.down();
    await page.mouse.move(childCenter.x + 25, childCenter.y + 15, {
      steps: 4,
    });
    await page.mouse.up();
  });
  const movedPreviewChild = await selectedNode();
  expect(movedPreviewChild.position).not.toEqual(previewChild.position);
  expect(movedPreviewChild.parentId).toBe(previewRoot.id);
  expect(catmaidServer.mutations).toHaveLength(1);
  held.release();
  await ui.waitSaved();
  expect(catmaidServer.mutations.map((mutation) => mutation.path)).toEqual([
    "treenode/create",
    "treenode/create",
    "node/update",
  ]);
  const originalRoot = catmaidServer
    .snapshot()
    .find((node) => node.id === 1001)!;
  const originalChild = catmaidServer
    .snapshot()
    .find((node) => node.id === 1002)!;
  expect(originalRoot.parentId).toBeNull();
  expect(originalChild.parentId).toBe(originalRoot.id);
  expect(catmaidServer.mutations[1].body.parent_id).toBe(
    String(originalRoot.id),
  );
  expect(catmaidServer.mutations[2].body["t[0][0]"]).toBe(
    String(originalChild.id),
  );
  expect(
    (await readGraph(page, [BigInt(originalChild.id)]))[0].position,
  ).toEqual(movedPreviewChild.position);
  expect(await readGraph(page, [previewRoot.id, previewChild.id])).toEqual([]);
});

test("Undo and Redo of a new root, its child and the child's move recreate them under new CATMAID IDs", async ({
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
      await page.mouse.click(center.x, center.y);
    } finally {
      await page.keyboard.up("n");
    }
  });
  await ui.runEdit(async () => {
    await page.keyboard.down("Shift");
    try {
      await page.mouse.click(center.x + 40, center.y + 30);
    } finally {
      await page.keyboard.up("Shift");
    }
  });
  // Adding a child centers the camera on it.
  await page.mouse.move(center.x, center.y);
  await ui.runEdit(async () => {
    await page.mouse.down();
    await page.mouse.move(center.x + 25, center.y + 15, { steps: 4 });
    await page.mouse.up();
  });
  await ui.waitSaved();
  const originalRoot = catmaidServer
    .snapshot()
    .find((node) => node.id === 1001)!;
  const originalChild = catmaidServer
    .snapshot()
    .find((node) => node.id === 1002)!;
  expect(catmaidServer.mutations.map(({ path }) => path)).toEqual([
    "treenode/create",
    "treenode/create",
    "node/update",
  ]);

  for (let step = 0; step < 3; ++step) {
    await ui.undo();
    await ui.waitSaved();
  }
  expect(catmaidServer.snapshot()).toHaveLength(6);
  expect(await readGraph(page, [1001n, 1002n])).toEqual([]);
  for (let step = 0; step < 3; ++step) {
    await ui.redo();
    await ui.waitSaved();
  }

  expect(catmaidServer.mutations).toHaveLength(9);
  const restoredRoot = catmaidServer
    .snapshot()
    .find((node) => node.id === 1003)!;
  const restoredChild = catmaidServer
    .snapshot()
    .find((node) => node.id === 1004)!;
  expect(restoredRoot).toMatchObject({
    parentId: null,
    x: originalRoot.x,
    y: originalRoot.y,
    z: originalRoot.z,
  });
  expect(restoredRoot.skeletonId).not.toBe(originalRoot.skeletonId);
  expect(restoredChild).toMatchObject({
    parentId: 1003,
    skeletonId: restoredRoot.skeletonId,
    x: originalChild.x,
    y: originalChild.y,
    z: originalChild.z,
  });
  expect(catmaidServer.mutations[8].body["t[0][0]"]).toBe("1004");
  expect(catmaidServer.snapshot()).toHaveLength(8);
  expect((await readGraph(page, [1004n]))[0]).toMatchObject({
    parentId: 1003n,
    skeletonId: BigInt(restoredRoot.skeletonId),
    position: [originalChild.x, originalChild.y, originalChild.z],
  });
});

test("inserting a node previews the edge and persists through Undo, Redo, and reload", async ({
  page,
  catmaidServer,
}) => {
  const ui = new SkeletonEditPage(page);
  await ui.open(catmaidServer.sourceUrl);
  await ui.selectNode(101n);
  const [parent, child] = await readGraph(page, [101n, 102n]);
  const center = await ui.panelCenter();
  const scale = await page.evaluate(
    () =>
      (window as unknown as { viewer: Viewer }).viewer.crossSectionScale.value,
  );
  const held = catmaidServer.holdNextMutation("treenode/insert");
  await page.mouse.move(center.x, center.y);
  await ui.runEdit(async () => {
    await page.keyboard.down("i");
    try {
      await page.mouse.click(center.x, center.y);
      await page.mouse.click(
        center.x + (child.position[0] - parent.position[0]) / scale,
        center.y + (child.position[1] - parent.position[1]) / scale,
      );
    } finally {
      await page.keyboard.up("i");
    }
  });
  await held.received;
  const provisional = (
    await readGraph(page, [101n], {
      layerName: ui.layerName,
      completeComponents: true,
    })
  ).find((node) => node.id >= 1_000_000_000n)!;
  expect(provisional.parentId).toBe(101n);
  expect((await readGraph(page, [102n]))[0].parentId).toBe(provisional.id);
  held.release();
  await ui.waitSaved();
  const inserted = catmaidServer
    .snapshot()
    .find(
      (node) =>
        node.id !== 101 &&
        node.id !== 102 &&
        node.parentId === 101 &&
        catmaidServer.snapshot().find((child) => child.id === 102)?.parentId ===
          node.id,
    )!;
  expect(inserted).toBeDefined();
  await ui.undo();
  await ui.waitSaved();
  expect(
    catmaidServer.snapshot().find((node) => node.id === 102)?.parentId,
  ).toBe(101);
  await ui.redo();
  await ui.waitSaved();
  const replacementId = catmaidServer
    .snapshot()
    .find((node) => node.id === 102)!.parentId!;
  expect(replacementId).not.toBe(inserted.id);
  await page.reload();
  await ui.inspect(parent.skeletonId);
  expect((await readGraph(page, [102n]))[0].parentId).toBe(
    BigInt(replacementId),
  );
});
