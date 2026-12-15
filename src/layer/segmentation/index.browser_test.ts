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

import { afterEach, describe, expect, it } from "vitest";

import { DisplayContext } from "#src/display_context.js";
import { makeLayer } from "#src/layer/index.js";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import "#layer/segmentation";
import { RefCounted } from "#src/util/disposable.js";
import { Viewer } from "#src/viewer.js";

let resources = new RefCounted();
afterEach(() => {
  resources.dispose();
  resources = new RefCounted();
});

function makeSegmentationLayer() {
  const display = resources.registerDisposer(
    new DisplayContext(document.createElement("div")),
  );
  const viewer = resources.registerDisposer(new Viewer(display));
  const managedLayer = resources.registerDisposer(
    makeLayer(viewer.layerSpecification, "test", { type: "segmentation" }),
  );
  return managedLayer.layer as SegmentationUserLayer;
}

describe("segmentation layer skeleton node selection", () => {
  it("a saved node selection keeps both the node and its skeleton", () => {
    const layer = makeSegmentationLayer();
    const state: any = {};
    layer.initializeSelectionState(state);

    layer.selectionStateFromJson(state, { nodeId: "23", value: "7" });

    expect(state.nodeId).toBe(23n);
    expect(state.value).toBe(7n);
    expect(layer.selectionStateToJson(state, false)).toEqual({
      nodeId: "23",
      value: "7",
    });
  });

  it("copying a selection keeps the node and its skeleton", () => {
    const layer = makeSegmentationLayer();
    const state: any = {};
    layer.initializeSelectionState(state);
    layer.selectionStateFromJson(state, { nodeId: "23", value: "7" });
    const copiedState: any = {};
    layer.initializeSelectionState(copiedState);

    layer.copySelectionState(copiedState, state);

    expect(copiedState.nodeId).toBe(23n);
    expect(copiedState.value).toBe(7n);
  });
});
