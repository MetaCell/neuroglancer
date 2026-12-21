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

import { afterEach, describe, expect, it, vi } from "vitest";

import { DisplayContext } from "#src/display_context.js";
import { makeLayer } from "#src/layer/index.js";
import type { LoadedDataSubsource } from "#src/layer/layer_data_source.js";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import "#layer/segmentation";
import { RenderLayer } from "#src/renderlayer.js";
import { MultiscaleSpatiallyIndexedSkeletonSource } from "#src/skeleton/spatial/frontend.js";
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

  it("clicking a skeleton node selects the node and its skeleton, not the voxel below it", () => {
    const layer = makeSegmentationLayer();
    const skeletonRenderLayer = new RenderLayer();
    layer.addRenderLayer(skeletonRenderLayer);
    const state: any = {};
    layer.initializeSelectionState(state);

    layer.captureSelectionState(state, {
      active: true,
      position: new Float32Array(3),
      pickedRenderLayer: skeletonRenderLayer,
      pickedSpatialSkeleton: { nodeId: 31n, segmentId: 9n },
    } as any);

    expect(state.nodeId).toBe(31n);
    expect(state.value).toBe(9n);
  });

  it("a node picked in another layer's skeleton does not change this layer's selection", () => {
    const layer = makeSegmentationLayer();
    const state: any = {};
    layer.initializeSelectionState(state);

    layer.captureSelectionState(state, {
      active: true,
      position: new Float32Array(3),
      pickedRenderLayer: resources.registerDisposer(new RenderLayer()),
      pickedSpatialSkeleton: { nodeId: 31n, segmentId: 9n },
    } as any);

    expect(state.nodeId).toBeUndefined();
    expect(state.value).toBeUndefined();
  });
});

function makeLoadedSubsource(subsource: object) {
  return {
    subsourceEntry: { subsource },
    loadedDataSource: { dataSource: { state: undefined } },
    activated: undefined as RefCounted | undefined,
    errorMessage: undefined as string | undefined,
    activate(callback: (refCounted: RefCounted) => void) {
      this.errorMessage = undefined;
      if (this.activated !== undefined) return;
      this.activated = new RefCounted();
      callback(this.activated);
    },
    deactivate(message: string) {
      this.errorMessage = message;
      this.activated?.dispose();
      this.activated = undefined;
    },
  };
}

function makeSkeletonSubsource() {
  const spatialSkeleton = Object.create(
    MultiscaleSpatiallyIndexedSkeletonSource.prototype,
  );
  return { ...makeLoadedSubsource({ spatialSkeleton }), activate: vi.fn() };
}

describe("spatial skeleton sources of a segmentation layer", () => {
  it("shows only the first spatial skeleton source and reports the second as unsupported", () => {
    const layer = makeSegmentationLayer();
    const firstSkeleton = makeSkeletonSubsource();
    const secondSkeleton = makeSkeletonSubsource();

    layer.activateDataSubsources([
      firstSkeleton,
      secondSkeleton,
    ] as unknown as LoadedDataSubsource[]);

    expect(firstSkeleton.activate).toHaveBeenCalled();
    expect(firstSkeleton.errorMessage).toBeUndefined();
    expect(secondSkeleton.activate).not.toHaveBeenCalled();
    expect(secondSkeleton.errorMessage).toBe(
      "Only one spatially indexed skeleton source is supported",
    );
  });
});
