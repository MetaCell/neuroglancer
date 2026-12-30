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
import type {
  CatmaidMockServer,
  TestNode,
} from "./harness/catmaid_mock_server.js";
import { makeCatmaidTestNodes } from "./harness/catmaid_mock_server.js";
import { test } from "./harness/fixtures.js";

const SEGMENT_INPUT =
  "enter→toggle-listed, shift+enter→hide-listed, control+enter→hide-all, escape→cancel";

function makeLabelledNodes(labels: Record<number, string[]>): TestNode[] {
  const nodes = makeCatmaidTestNodes();
  // Skeleton 10 then has two leaves: 103 and 104.
  nodes.push({ ...nodes[1], id: 104, parentId: 102, y: 1500, labels: [] });
  for (const node of nodes) node.labels = labels[node.id] ?? [];
  return nodes;
}

async function openSkeleton(
  page: Page,
  catmaidServer: CatmaidMockServer,
  segmentId: number,
) {
  const state = catmaidServer.makeViewerState({
    segments: [String(segmentId)],
    tab: "segments",
  });
  await page.goto(`/#!${encodeURIComponent(JSON.stringify(state))}`);
  await page
    .getByRole("textbox", { name: SEGMENT_INPUT, exact: true })
    .fill(String(segmentId));
  await page
    .locator(".neuroglancer-segment-list")
    .getByText(String(segmentId), { exact: true })
    .first()
    .click({ button: "right", modifiers: ["Control"] });
  await page.getByText("Skeleton", { exact: true }).click();
}

async function filterNodes(page: Page, label: string, query = "") {
  await page
    .getByRole("textbox", { name: "Enter node ID or description" })
    .fill(query);
  await page
    .getByRole("combobox", { name: "Filter loaded nodes by node type" })
    .selectOption({ label });
}

function listedNodeIds(page: Page) {
  return page.locator(
    ".neuroglancer-skeleton-tree-row[data-node-type] .neuroglancer-skeleton-node-id",
  );
}

test("lists every node of a CATMAID skeleton in the Skeleton tab", async ({
  page,
  catmaidServer,
}) => {
  catmaidServer.reset();
  await openSkeleton(page, catmaidServer, 10);
  await filterNodes(page, "None");

  await expect(listedNodeIds(page)).toHaveText(["101", "102", "103"]);
});

test("separates CATMAID true ends from virtual ends", async ({
  page,
  catmaidServer,
}) => {
  catmaidServer.reset(makeLabelledNodes({ 103: ["ends"] }));
  await openSkeleton(page, catmaidServer, 10);

  await filterNodes(page, "True end");
  await expect(listedNodeIds(page)).toHaveText(["103"]);
  await filterNodes(page, "Virtual end");
  await expect(listedNodeIds(page)).toHaveText(["104"]);
  await expect(
    page.locator(".neuroglancer-skeleton-node-type").getByTitle("Virtual end"),
  ).toHaveCount(1);
});

test("finds CATMAID nodes by their description", async ({
  page,
  catmaidServer,
}) => {
  catmaidServer.reset(makeLabelledNodes({ 102: ["check synapse"] }));
  await openSkeleton(page, catmaidServer, 10);

  await filterNodes(page, "Has description");
  await expect(listedNodeIds(page)).toHaveText(["102"]);
  await filterNodes(page, "None", "synapse");
  await expect(listedNodeIds(page)).toHaveText(["102"]);
  await expect(page.getByText("check synapse", { exact: true })).toBeVisible();
});
