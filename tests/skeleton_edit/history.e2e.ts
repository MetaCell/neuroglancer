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
import { test, change, remap } from "./harness/real_test.js";
import { readQueue } from "./harness/skeleton_edit_page.js";

test("older Undo and Redo steps follow a node that CATMAID recreated under a new ID", async ({
  real,
}) => {
  const { ui, ids, original, transport } = real;
  await real.open();
  const resized = change(original, ids.Aleaf, { radius: 175 });
  await ui.radius(ids.Aleaf, 175);
  await real.saved(resized);
  const split = change(resized, ids.Amiddle, { parentId: null });
  await ui.split(ids.Amiddle);
  await real.saved(split);
  const deleted = split.filter((node) => node.id !== ids.Aleaf);
  await ui.deleteNode(ids.Aleaf);
  await real.saved(deleted);
  await ui.undo();
  await ui.waitSaved();
  const replacement = BigInt(
    transport.mutations.findLast(
      (record) => record.endpoint === "treenode/create",
    )!.response.treenode_id,
  );
  expect(replacement).not.toBe(ids.Aleaf);
  const splitRestored = remap(split, ids.Aleaf, replacement);
  const resizedRestored = remap(resized, ids.Aleaf, replacement);
  const originalRestored = remap(original, ids.Aleaf, replacement);
  await real.saved(splitRestored);
  await ui.undo();
  await real.saved(resizedRestored);
  await ui.undo();
  await real.saved(originalRestored);
  await ui.redo();
  await real.saved(resizedRestored);
  await ui.redo();
  await real.saved(splitRestored);
  await ui.redo();
  await real.saved(deleted);
  expect(transport.mutations.at(-1)!.body.treenode_id).toBe(
    String(replacement),
  );
  await real.reload(deleted, { hiddenSkeletonsOf: [ids.Amiddle] });
});

test("a new edit after Undo clears Redo", async ({ real }) => {
  const { ui, ids, original, transport } = real;
  await real.open();
  await ui.deleteNode(ids.Aleaf);
  await real.saved(original.filter((node) => node.id !== ids.Aleaf));
  await ui.undo();
  await ui.waitSaved();
  const replacement = BigInt(
    transport.mutations.findLast(
      (record) => record.endpoint === "treenode/create",
    )!.response.treenode_id,
  );
  const restored = remap(original, ids.Aleaf, replacement);
  await real.saved(restored);
  expect((await readQueue(ui.page)).canRedo).toBe(true);
  await ui.description(replacement, "new history branch");
  const branched = change(restored, replacement, {
    description: "new history branch",
  });
  await real.saved(branched);
  expect((await readQueue(ui.page)).canRedo).toBe(false);
  await expect(
    ui.page.getByRole("button", { name: "Nothing to redo.", exact: true }),
  ).toBeDisabled();
  await real.reload(branched);
});
