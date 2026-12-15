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

import { describe, expect, it } from "vitest";

import { emptyInvalidCoordinateSpace } from "#src/coordinate_transform.js";
import { TrackableDataSelectionState } from "#src/layer/index.js";
import { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { SkeletonNodeSelection } from "#src/layer/segmentation/skeleton_node_selection.js";
import { WatchableValue } from "#src/trackable_value.js";
import { NullarySignal } from "#src/util/signal.js";

function makeSelectionHookLayer() {
  const renderLayer = {};
  const layer = Object.create(SegmentationUserLayer.prototype);
  const layerSelectedValues = {
    changed: new NullarySignal(),
    mouseState: { active: false },
  };
  const selectionState = new TrackableDataSelectionState(
    new WatchableValue(emptyInvalidCoordinateSpace),
    layerSelectedValues as any,
  );
  Object.defineProperties(layer, {
    localCoordinateSpace: { value: { value: { rank: 0 } } },
    localPosition: { value: { value: new Float32Array(0) } },
    renderLayers: { value: [renderLayer] },
    getValueAt: { value: () => 7n },
    manager: { value: { layerSelectedValues, root: { selectionState } } },
  });
  layer.skeletonNodeSelection = new SkeletonNodeSelection({
    layer,
    skeletonNodeAccess: new WatchableValue(undefined),
  });
  return { layer, renderLayer };
}

describe("layer/segmentation spatial skeleton selection state", () => {
  it("a saved node selection keeps both the node and its skeleton", () => {
    const { layer } = makeSelectionHookLayer();
    const state: any = {};
    layer.initializeSelectionState(state);

    layer.selectionStateFromJson(state, { nodeId: "23", value: "7" });

    expect(state.nodeId).toBe(23n);
    expect(state.value).toBe(7n);
    expect(layer.selectionStateToJson(state, false)).toEqual({
      nodeId: "23",
      value: "7",
    });
    const copiedState: any = {};
    layer.initializeSelectionState(copiedState);
    layer.copySelectionState(copiedState, state);
    expect(copiedState.nodeId).toBe(23n);
    expect(copiedState.value).toBe(7n);
  });
});
