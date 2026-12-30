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

import "#src/datasource/precomputed/register_default.js";
import "#src/kvstore/http/register_frontend.js";
import "#layer/segmentation";
import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";

import { DisplayContext } from "#src/display_context.js";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { SkeletonNodeFilterType } from "#src/skeleton/node_attributes.js";
import { SkeletonTab } from "#src/ui/skeleton_tab.js";
import { RefCounted } from "#src/util/disposable.js";
import { Viewer } from "#src/viewer.js";
import { mswFixture } from "#tests/fixtures/msw";

const msw = mswFixture();

let resources = new RefCounted();
afterEach(() => {
  resources.dispose();
  resources = new RefCounted();
});

function makePrecomputedSkeleton(
  positions: readonly (readonly [number, number, number])[],
  edges: readonly (readonly [number, number])[],
) {
  const header = Uint32Array.of(positions.length, edges.length);
  const vertices = Float32Array.from(positions.flat());
  const indices = Uint32Array.from(edges.flat());
  return new Blob([header, vertices, indices]).arrayBuffer();
}

async function makeViewerWithSkeleton(
  segmentId: string,
  skeleton: ArrayBuffer,
) {
  (await msw()).use(
    http.get("https://skeletons.example/info", () =>
      HttpResponse.json({ "@type": "neuroglancer_skeletons" }),
    ),
    http.get(
      `https://skeletons.example/${segmentId}`,
      () => new HttpResponse(skeleton),
    ),
  );
  const container = document.createElement("div");
  container.style.width = "400px";
  container.style.height = "400px";
  document.body.appendChild(container);
  resources.registerDisposer(() => container.remove());
  const display = resources.registerDisposer(new DisplayContext(container));
  const viewer = resources.registerDisposer(new Viewer(display));
  viewer.state.restoreState({
    layout: "3d",
    layers: [
      {
        type: "segmentation",
        name: "skeletons",
        source: "precomputed://https://skeletons.example",
        segments: [segmentId],
      },
    ],
  });
  return viewer.layerManager.getLayerByName("skeletons")!
    .layer as SegmentationUserLayer;
}

async function openSkeletonTabWithSavedTrueEndFilter() {
  const layer = await makeViewerWithSkeleton(
    "7",
    await makePrecomputedSkeleton(
      [
        [0, 0, 0],
        [10, 0, 0],
        [20, 0, 0],
      ],
      [
        [0, 1],
        [1, 2],
      ],
    ),
  );
  layer.displayState.skeletonBrowse.nodeFilter.value =
    SkeletonNodeFilterType.TRUE_END;
  const nodes = await vi.waitFor(
    () => {
      const segmentNodes = layer.skeletonNodeAccess.value?.getSegmentNodes(7n);
      expect(segmentNodes).toBeDefined();
      return segmentNodes!;
    },
    { timeout: 5000 },
  );
  layer.skeletonNodeSelection.select(nodes[0].nodeId, true, nodes[0]);
  const tab = resources.registerDisposer(new SkeletonTab(layer));
  return { layer, tab };
}

describe("Skeleton tab for a source without true ends and descriptions", () => {
  it("hides the true end, virtual end and description filters", async () => {
    const { tab } = await openSkeletonTabWithSavedTrueEndFilter();

    const filterSelect = tab.element.querySelector("select")!;
    expect(
      Array.from(filterSelect.options)
        .filter((option) => option.hidden)
        .map((option) => option.textContent),
    ).toEqual(["Virtual end", "True end", "Has description"]);
  });

  it("lists nodes by the default filter and keeps a saved True end filter", async () => {
    const { layer, tab } = await openSkeletonTabWithSavedTrueEndFilter();

    expect(tab.element.textContent).toContain("1 branch, 2 nodes");
    expect(layer.displayState.skeletonBrowse.nodeFilter.value).toBe(
      SkeletonNodeFilterType.TRUE_END,
    );
  });
});

describe("Skeleton tab for a read-only source", () => {
  it("offers no Undo, Redo or Edit button and no Queue tab", async () => {
    const { layer, tab } = await openSkeletonTabWithSavedTrueEndFilter();

    document.body.appendChild(tab.element);
    resources.registerDisposer(() => tab.element.remove());
    const shownControlLabels = Array.from(
      tab.element.querySelectorAll<HTMLElement>(
        "button, .neuroglancer-tool-button",
      ),
    )
      .filter((control) => control.checkVisibility())
      .map(
        (control) =>
          control.getAttribute("aria-label") ?? control.textContent ?? "",
      );
    expect(shownControlLabels).toContain("Go to root");
    expect(
      shownControlLabels.filter((label) => /\b(Undo|Redo|Edit)\b/.test(label)),
    ).toEqual([]);
    expect(layer.tabs.options.get("skeletonQueue")!.hidden!.value).toBe(true);
  });
});
