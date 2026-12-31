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

import { expect, it } from "vitest";

import { DisplayContext } from "#src/display_context.js";
import { makeLayer } from "#src/layer/index.js";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import "#layer/segmentation";
import { WatchableValue } from "#src/trackable_value.js";
import { SkeletonNodeLimitList } from "#src/ui/skeleton_node_limit_list.js";
import { RefCounted } from "#src/util/disposable.js";
import { Viewer } from "#src/viewer.js";

function getRowIds(list: SkeletonNodeLimitList) {
  return Array.from(
    list.element.querySelectorAll<HTMLElement>("[data-id]"),
    (row) => row.dataset.id,
  );
}

it("names the skeletons over the node limit when opened, and goes away once all are loaded", async () => {
  const resources = new RefCounted();
  try {
    const display = resources.registerDisposer(
      new DisplayContext(document.createElement("div")),
    );
    const viewer = resources.registerDisposer(new Viewer(display));
    const managedLayer = resources.registerDisposer(
      makeLayer(viewer.layerSpecification, "test", { type: "segmentation" }),
    );
    const { displayState } = managedLayer.layer as SegmentationUserLayer;
    const segmentIds = new WatchableValue<readonly bigint[]>([]);
    const list = resources.registerDisposer(
      new SkeletonNodeLimitList(displayState, segmentIds),
    );
    document.body.appendChild(list.element);
    resources.registerDisposer(() => list.element.remove());
    expect(list.element.hidden).toBe(true);

    segmentIds.value = [7n, 8n];
    expect(list.element.hidden).toBe(false);
    expect(list.element.textContent).toContain("2 skeletons show less detail");
    list.element.open = true;
    await expect.poll(() => getRowIds(list)).toEqual(["7", "8"]);

    segmentIds.value = [8n];
    expect(getRowIds(list)).toEqual(["8"]);

    segmentIds.value = [];
    expect(list.element.hidden).toBe(true);
  } finally {
    resources.dispose();
  }
});
