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

import {
  emptyValidCoordinateSpace,
  makeIdentityTransform,
} from "#src/coordinate_transform.js";
import type { DataSourceProvider } from "#src/datasource/index.js";
import { DisplayContext } from "#src/display_context.js";
import type { UserLayer } from "#src/layer/index.js";
import { makeLayer } from "#src/layer/index.js";
import type {
  LoadedDataSubsource,
  LoadedLayerDataSource,
} from "#src/layer/layer_data_source.js";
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

function makeViewerWithSkeletonSource(
  skeletonSourceLoaded: Promise<void> = Promise.resolve(),
) {
  const display = resources.registerDisposer(
    new DisplayContext(document.createElement("div")),
  );
  const viewer = resources.registerDisposer(new Viewer(display));
  const spatialSkeleton = Object.assign(
    Object.create(MultiscaleSpatiallyIndexedSkeletonSource.prototype),
    { getLevelSpecs: () => [] },
  );
  const provider: DataSourceProvider = {
    scheme: "skeletons",
    async get() {
      await skeletonSourceLoaded;
      return {
        modelTransform: makeIdentityTransform(emptyValidCoordinateSpace),
        subsources: [
          { id: "default", default: true, subsource: { spatialSkeleton } },
        ],
      };
    },
  };
  viewer.dataSourceProvider.register(provider);
  return viewer;
}

async function waitForDataSources(layer: UserLayer) {
  await vi.waitFor(() => {
    expect(
      layer.dataSources.every(
        (dataSource) => dataSource.loadState !== undefined,
      ),
    ).toBe(true);
  });
}

function getSubsourceMessages(layer: UserLayer, url: string) {
  const dataSource = layer.dataSources.find(
    (dataSource) => dataSource.spec.url === url,
  )!;
  const loadState = dataSource.loadState as LoadedLayerDataSource;
  return loadState.subsources.flatMap((subsource) =>
    Array.from(subsource.messages, ({ message }) => message),
  );
}

describe("segment equivalences on a layer with spatially indexed skeletons", () => {
  it("a layer with spatially indexed skeletons refuses new equivalences", async () => {
    const viewer = makeViewerWithSkeletonSource();
    const layer = resources.registerDisposer(
      makeLayer(viewer.layerSpecification, "test", {
        type: "segmentation",
        source: ["skeletons://test", "local://equivalences"],
      }),
    ).layer as SegmentationUserLayer;

    await waitForDataSources(layer);

    expect(
      layer.displayState.segmentationGroupState.value.graph.value,
    ).toBeUndefined();
    expect(getSubsourceMessages(layer, "local://equivalences")).toEqual([
      "Not supported on segmentation layers with spatially indexed skeletons",
    ]);
  });

  it("a saved state with equivalences on a spatial skeleton layer loads and saves them unchanged", async () => {
    const skeletonSourceLoaded = Promise.withResolvers<void>();
    const viewer = makeViewerWithSkeletonSource(skeletonSourceLoaded.promise);
    const layer = resources.registerDisposer(
      makeLayer(viewer.layerSpecification, "test", {
        type: "segmentation",
        source: "skeletons://test",
        equivalences: [["3", "5"]],
        segments: ["5"],
      }),
    ).layer as SegmentationUserLayer;

    await vi.waitFor(() => {
      expect(layer.dataSources[1].loadState).toBeDefined();
    });
    skeletonSourceLoaded.resolve();
    await waitForDataSources(layer);

    expect(
      layer.displayState.segmentationGroupState.value.segmentEquivalences.size,
    ).toBe(0);
    const savedState = layer.toJSON();
    expect(savedState.equivalences).toEqual([["3", "5"]]);
    expect(savedState.segments).toEqual(["5"]);
  });

  it("a skeleton layer linked to a group root with equivalences warns that its skeletons do not support them", async () => {
    const viewer = makeViewerWithSkeletonSource();
    viewer.layerSpecification.restoreState([
      {
        type: "segmentation",
        name: "root",
        source: [],
        equivalences: [["3", "5"]],
      },
      {
        type: "segmentation",
        name: "linked",
        source: "skeletons://test",
        linkedSegmentationGroup: "root",
      },
    ]);
    const root = viewer.layerManager.getLayerByName("root")!.layer!;
    const linked = viewer.layerManager.getLayerByName("linked")!.layer!;

    await waitForDataSources(root);
    await waitForDataSources(linked);

    await vi.waitFor(() => {
      expect(getSubsourceMessages(linked, "skeletons://test")).toEqual([
        "Segment equivalences are not supported by spatially indexed skeletons",
      ]);
    });
  });
});
