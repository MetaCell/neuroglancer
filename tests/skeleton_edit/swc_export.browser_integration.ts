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

import { readFile } from "node:fs/promises";
import { expect, type Page } from "@playwright/test";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import type { Viewer } from "#src/viewer.js";
import {
  makeCatmaidTestNodes,
  startCatmaidMockServer,
} from "./harness/catmaid_mock_server.js";
import { test } from "./harness/fixtures.js";
import { readGraph, SkeletonEditPage } from "./harness/skeleton_edit_page.js";

function rows(text: string): number[][] {
  return text
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line && !line.startsWith("#"))
    .map((line) => {
      const fields = line.split(/\s+/).map(Number);
      expect(fields).toHaveLength(7);
      return fields;
    });
}

function exportButton(page: Page) {
  return page.getByRole("button", { name: "Export SWC", exact: true });
}

async function downloadSwc(page: Page) {
  await expect(exportButton(page)).toBeEnabled();
  const event = page.waitForEvent("download");
  await exportButton(page).click();
  const download = await event;
  expect(download.suggestedFilename()).toBe("skeleton-10.swc");
  return readFile(await download.path(), "utf8");
}

for (const query of ["", "103"]) {
  test(`exports all three local nodes during a pending move despite filters (${query || "collapsed"})`, async ({
    page,
  }) => {
    const backend = await startCatmaidMockServer();
    const held = backend.holdNextMutation("node/update");
    try {
      const ui = new SkeletonEditPage(page);
      await ui.open(backend.sourceUrl, [10n]);
      await ui.move(102n, 15, 15);
      await held.received;
      const [moved] = await readGraph(page, [102n]);
      await page
        .getByRole("textbox", { name: "Enter node ID or description" })
        .fill(query);
      await page
        .getByRole("combobox", { name: "Filter loaded nodes by node type" })
        .selectOption({ label: "Default" });
      await expect(
        page.locator(
          ".neuroglancer-skeleton-tree-row[data-node-type] .neuroglancer-skeleton-node-id",
        ),
      ).toHaveText(query ? ["103"] : ["101", "103"]);
      const data = rows(await downloadSwc(page));
      expect(data).toHaveLength(3);
      expect(data[1]).toEqual([
        2,
        0,
        ...moved.position.map((x) => x / 1000),
        0.04,
        1,
      ]);
      expect(backend.mutations).toHaveLength(1);
    } finally {
      held.release();
      await backend.close();
    }
  });
}

async function openViewer(page: Page, source: string | object) {
  const state = {
    dimensions: { x: [1e-9, "m"], y: [1e-9, "m"], z: [1e-9, "m"] },
    position: [2000, 2000, 1000],
    crossSectionScale: 10,
    projectionScale: 10000,
    layers: [
      {
        type: "segmentation",
        name: "Skeletons",
        source,
        segments: ["10"],
        tab: "skeleton",
      },
    ],
    selectedLayer: { layer: "Skeletons", visible: true },
  };
  await page.goto(`/#!${encodeURIComponent(JSON.stringify(state))}`);
  await expect(page.getByText("Skeleton", { exact: true })).toBeVisible();
}

async function pinSegment(page: Page) {
  await page.getByText("Seg.", { exact: true }).click();
  await page.getByRole("textbox", { name: /enter→toggle-listed/ }).fill("10");
  await page
    .locator(".neuroglancer-segment-list")
    .getByText("10", { exact: true })
    .first()
    .click({ button: "right", modifiers: ["Control"] });
  await page.getByText("Skeleton", { exact: true }).click();
}

test("enables export on selection even with read-only CATMAID", async ({
  page,
}) => {
  const backend = await startCatmaidMockServer();
  try {
    await page.route("**/stack/1/info*", async (route) => {
      const response = await route.fetch();
      const json = await response.json();
      json.metadata.read_only = true;
      await route.fulfill({ response, json });
    });
    await openViewer(page, backend.sourceUrl);
    await expect(exportButton(page)).toBeDisabled();
    await expect(exportButton(page)).toHaveAttribute(
      "title",
      "Select a skeleton to export.",
    );
    await pinSegment(page);
    expect(rows(await downloadSwc(page))).toHaveLength(3);
    const editReason = await page.evaluate(() => {
      const viewer = (window as unknown as { viewer: Viewer }).viewer;
      const layer = viewer.layerManager.getLayerByName("Skeletons")!
        .layer as SegmentationUserLayer;
      return layer.skeletonSourceConnection.getActionsDisabledReason();
    });
    expect(editReason).toMatch(/read-only/);
    expect(backend.mutations).toHaveLength(0);
  } finally {
    await backend.close();
  }
});

test("a client can inherit CATMAID compartments without writing tags to SWC", async ({
  page,
}) => {
  const backend = await startCatmaidMockServer();
  try {
    const nodes = makeCatmaidTestNodes();
    nodes.find((node) => node.id === 101)!.labels = ["soma"];
    nodes.find((node) => node.id === 102)!.labels = ["reviewed", "axon"];
    backend.reset(nodes);
    await openViewer(page, backend.sourceUrl);
    await pinSegment(page);
    const plain = await downloadSwc(page);
    const enriched = await page.evaluate(() => {
      const viewer = (window as unknown as { viewer: Viewer }).viewer;
      const layer = viewer.layerManager.getLayerByName("Skeletons")!
        .layer as SegmentationUserLayer;
      return layer.exportSkeletonAsSwc(10n, {
        resolveNodeAttributes({ node, parent }) {
          if (node.labels?.includes("soma")) return { type: 1 };
          if (node.labels?.includes("axon")) return { type: 2 };
          return { type: parent?.type };
        },
      });
    });
    expect(rows(plain).map((row) => row[1])).toEqual([0, 0, 0]);
    expect(rows(enriched).map((row) => row[1])).toEqual([1, 2, 2]);
    expect(plain + enriched).not.toMatch(/soma|reviewed|axon/);
    expect(backend.mutations).toHaveLength(0);
  } finally {
    await backend.close();
  }
});

async function openPrecomputed(
  page: Page,
  appServer: string,
  variant: "standalone" | "attached" | "loop",
) {
  const base = `${appServer}/${variant}`;
  const edges = variant === "loop" ? [0, 1, 1, 2, 2, 0] : [0, 1, 1, 2];
  const body = Buffer.concat([
    Buffer.from(new Uint32Array([3, edges.length / 2]).buffer),
    Buffer.from(
      new Float32Array([100, 200, 300, 150, 200, 300, 150, 250, 300]).buffer,
    ),
    Buffer.from(new Uint32Array(edges).buffer),
    Buffer.from(new Float32Array([125, 50, 25]).buffer),
  ]);
  await page.route(`${base}/skeletons/10`, (route) =>
    route.fulfill({ body, contentType: "application/octet-stream" }),
  );
  await page.route(`${base}/skeletons/info`, (route) =>
    route.fulfill({
      json: {
        "@type": "neuroglancer_skeletons",
        transform: [2, 0, 0, 800, 0, 2, 0, 1600, 0, 0, 2, 2400],
        vertex_attributes: [
          { id: "radius", data_type: "float32", num_components: 1 },
        ],
      },
    }),
  );
  if (variant === "attached") {
    await page.route(`${base}/info`, (route) =>
      route.fulfill({
        json: {
          "@type": "neuroglancer_multiscale_volume",
          type: "segmentation",
          data_type: "uint64",
          num_channels: 1,
          skeletons: "skeletons",
          scales: [
            {
              key: "0",
              resolution: [4, 4, 40],
              size: [1024, 1024, 128],
              chunk_sizes: [[64, 64, 64]],
              encoding: "raw",
            },
          ],
        },
      }),
    );
    await openViewer(page, {
      url: `precomputed://${base}`,
      enableDefaultSubsources: false,
      subsources: { skeletons: { enabled: true } },
    });
  } else {
    await openViewer(page, `precomputed://${base}/skeletons`);
  }
  await pinSegment(page);
}

test("the same read-only skeleton exports identically with or without a volume", async ({
  page,
  appServer,
}) => {
  await openPrecomputed(page, appServer, "standalone");
  const standalone = await downloadSwc(page);
  expect(standalone).toContain("# Parents inferred\n");
  expect(rows(standalone)[0]).toEqual([1, 0, 1, 2, 3, 0.25, -1]);
  await page.goto("about:blank");
  await openPrecomputed(page, appServer, "attached");
  expect(await downloadSwc(page)).toBe(standalone);
});

test("the layer API returns client attributes without saving or changing the next download", async ({
  page,
  appServer,
}) => {
  await openPrecomputed(page, appServer, "standalone");
  const standalone = await downloadSwc(page);
  const downloads: string[] = [];
  page.on("download", (download) =>
    downloads.push(download.suggestedFilename()),
  );
  const enriched = await page.evaluate(() => {
    const viewer = (window as unknown as { viewer: Viewer }).viewer;
    const layer = viewer.layerManager.getLayerByName("Skeletons")!
      .layer as SegmentationUserLayer;
    return layer.exportSkeletonAsSwc(10n, {
      resolveNodeAttributes: ({ node }) =>
        node.nodeId === 0n ? { type: 2 } : undefined,
    });
  });
  expect(rows(enriched)[0][1]).toBe(2);
  await expect(
    page.evaluate(() => {
      const viewer = (window as unknown as { viewer: Viewer }).viewer;
      const layer = viewer.layerManager.getLayerByName("Skeletons")!
        .layer as SegmentationUserLayer;
      return layer.exportSkeletonAsSwc(10n, {
        resolveNodeAttributes({ node }) {
          if (node.nodeId === 1n) throw new Error("Missing label");
          return { type: 3 };
        },
      });
    }),
  ).rejects.toThrow(/node 1: .*Missing label/);
  expect(await downloadSwc(page)).toBe(standalone);
  expect(downloads).toEqual(["skeleton-10.swc"]);
});

test("refuses a loop before any file is saved", async ({ page, appServer }) => {
  await openPrecomputed(page, appServer, "loop");
  const downloads: string[] = [];
  page.on("download", (download) =>
    downloads.push(download.suggestedFilename()),
  );
  await exportButton(page).click();
  await expect(
    page
      .locator("#neuroglancer-status-container li")
      .filter({ hasText: /loop/i }),
  ).toBeVisible();
  expect(downloads).toHaveLength(0);
});
