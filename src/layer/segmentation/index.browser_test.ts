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
import { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { SkeletonSourceConnection } from "#src/layer/segmentation/skeleton/source_connection.js";
import "#layer/segmentation";
import type {
  RenderLayerTransform,
  RenderLayerTransformOrError,
} from "#src/render_coordinate_transform.js";
import { SpatialSkeletonEditSession } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import { PerspectiveViewSkeletonLayer } from "#src/skeleton/frontend.js";
import type { SkeletonNodeAccess } from "#src/skeleton/navigation.js";
import { SkeletonNodeFilterType } from "#src/skeleton/node_attributes.js";
import { MultiscaleSpatiallyIndexedSkeletonSource } from "#src/skeleton/spatial/frontend.js";
import { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import { PerspectiveViewSpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { WatchableValue } from "#src/trackable_value.js";
import { SkeletonTab } from "#src/ui/skeleton_tab.js";
import { RefCounted } from "#src/util/disposable.js";
import { NullarySignal } from "#src/util/signal.js";
import { Viewer } from "#src/viewer.js";
import { WatchableVisibilityPriority } from "#src/visibility_priority/frontend.js";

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

function makeLoadedSkeletonAccess(nodeCount: number) {
  const nodes = Array.from({ length: nodeCount }, (_, index) => ({
    nodeId: BigInt(index),
    segmentId: 7n,
    position: new Float32Array([index, 0, 0]),
    parentNodeId: index === 0 ? undefined : BigInt(index - 1),
  }));
  return {
    getSegmentNodes: vi.fn(() => nodes),
    parentsInferred: true,
    nodesChanged: new NullarySignal(),
    hasPickableNodes: false,
    displayState: { transform: new WatchableValue({ error: "unavailable" }) },
  } satisfies SkeletonNodeAccess;
}

describe("segmentation layer skeleton state", () => {
  it("a saved node selection keeps the node and its skeleton, even a node id above double precision", () => {
    const layer = makeSegmentationLayer();
    const state: any = {};
    layer.initializeSelectionState(state);

    layer.selectionStateFromJson(state, {
      nodeId: "1152921504606846977",
      value: "7",
    });

    expect(state.nodeId).toBe(1152921504606846977n);
    expect(state.value).toBe(7n);
    expect(layer.selectionStateToJson(state, false)).toEqual({
      nodeId: "1152921504606846977",
      value: "7",
    });
  });

  it("a saved layer keeps the search text and filter of the Skeleton tab", () => {
    const layer = makeSegmentationLayer();
    expect(layer.toJSON().skeletonBrowse).toBeUndefined();
    const skeletonBrowse = { nodeQuery: "soma", nodeFilter: "leaf" };

    layer.restoreState({ ...layer.toJSON(), skeletonBrowse });

    const { nodeQuery, nodeFilter } = layer.displayState.skeletonBrowse;
    expect(nodeQuery.value).toBe("soma");
    expect(nodeFilter.value).toBe(SkeletonNodeFilterType.LEAF);
    expect(layer.toJSON().skeletonBrowse).toEqual(skeletonBrowse);
  });
});

describe("Skeleton tab", () => {
  it("reads no skeleton while hidden, then lists the selected one when shown", () => {
    const layer = makeSegmentationLayer();
    const skeletonAccess = makeLoadedSkeletonAccess(3);
    vi.spyOn(layer.skeletonNodeAccess, "value", "get").mockReturnValue(
      skeletonAccess,
    );
    const tab = resources.registerDisposer(new SkeletonTab(layer));
    tab.visibility.value = WatchableVisibilityPriority.IGNORED;

    layer.selectSegment(7n, true);
    layer.displayState.segmentColorHash.value += 1;
    skeletonAccess.nodesChanged.dispatch();
    expect(skeletonAccess.getSegmentNodes).not.toHaveBeenCalled();

    tab.visibility.value = WatchableVisibilityPriority.VISIBLE;
    expect(tab.element.textContent).toContain("1 branch, 2 nodes");
  });

  it("lists the new coordinates after the source transform changes", async () => {
    const layer = makeSegmentationLayer();
    const skeletonAccess = makeLoadedSkeletonAccess(3);
    const makeTranslation = (offset: number) =>
      ({
        rank: 3,
        modelToRenderLayerTransform: new Float32Array([
          1,
          0,
          0,
          0,
          0,
          1,
          0,
          0,
          0,
          0,
          1,
          0,
          offset,
          0,
          0,
          1,
        ]),
        globalToRenderLayerDimensions: [0, 1, 2],
        localToRenderLayerDimensions: [],
        layerDimensionNames: [],
        error: undefined,
      }) as unknown as RenderLayerTransform;
    const transform = new WatchableValue<RenderLayerTransformOrError>(
      makeTranslation(0),
    );
    vi.spyOn(layer.skeletonNodeAccess, "value", "get").mockReturnValue({
      ...skeletonAccess,
      displayState: { transform },
    });
    const tab = resources.registerDisposer(new SkeletonTab(layer));
    tab.element.style.height = "400px";
    document.body.appendChild(tab.element);
    layer.selectSegment(7n, true);
    const readFirstCoordinates = () =>
      Array.from(
        tab.element.querySelectorAll(
          ".neuroglancer-skeleton-node-coordinates > :first-child",
        ),
        (element) => element.textContent,
      );

    await vi.waitFor(() => expect(readFirstCoordinates()).toEqual(["0", "2"]));

    transform.value = makeTranslation(500);

    await vi.waitFor(() =>
      expect(readFirstCoordinates()).toEqual(["500", "502"]),
    );
  });

  it("explains that it cannot list nodes when the layer has two skeleton sources", () => {
    const layer = makeSegmentationLayer();
    const addSkeletonSource = () => {
      const renderLayer = Object.assign(
        Object.create(PerspectiveViewSkeletonLayer.prototype),
        {
          base: { ...makeLoadedSkeletonAccess(3) },
          layerChanged: new NullarySignal(),
          dispose() {},
        },
      );
      resources.registerDisposer(layer.addRenderLayer(renderLayer));
    };
    const tab = resources.registerDisposer(new SkeletonTab(layer));
    const queryInput = tab.element.querySelector("input")!;

    addSkeletonSource();
    expect(queryInput.disabled).toBe(false);

    addSkeletonSource();
    expect(queryInput.disabled).toBe(true);
    expect(layer.skeletonSourceConnection.getInspectionDisabledReason()).toBe(
      "Skeleton nodes cannot be listed because this layer has 2 skeleton sources. Keep only one enabled in the Source tab.",
    );
    expect(layer.tabs.options.get("skeleton")!.hidden!.value).toBe(false);
  });

  it("explains that it cannot list nodes when a precomputed source joins a spatially indexed one", () => {
    const layer = makeSegmentationLayer();
    for (const renderLayerClass of [
      PerspectiveViewSkeletonLayer,
      PerspectiveViewSpatiallyIndexedSkeletonLayer,
    ]) {
      const renderLayer = Object.assign(
        Object.create(renderLayerClass.prototype),
        {
          base: makeLoadedSkeletonAccess(3),
          layerChanged: new NullarySignal(),
          dispose() {},
        },
      );
      resources.registerDisposer(layer.addRenderLayer(renderLayer));
    }

    expect(layer.skeletonNodeAccess.value).toBeUndefined();
    expect(layer.skeletonSourceConnection.getInspectionDisabledReason()).toBe(
      "Skeleton nodes cannot be listed because this layer has 2 skeleton sources. Keep only one enabled in the Source tab.",
    );
  });

  it("scrolls the row of a newly selected node to the middle of the list", async () => {
    const layer = makeSegmentationLayer();
    vi.spyOn(layer.skeletonNodeAccess, "value", "get").mockReturnValue(
      makeLoadedSkeletonAccess(300),
    );
    layer.displayState.skeletonBrowse.nodeFilter.value =
      SkeletonNodeFilterType.NONE;
    const tab = resources.registerDisposer(new SkeletonTab(layer));
    tab.element.style.height = "400px";
    document.body.appendChild(tab.element);
    layer.selectSegment(7n, true);

    layer.skeletonNodeSelection.select(150n, { segmentId: 7n });

    await vi.waitFor(() => {
      const row = tab.element.querySelector("[data-selected=true]")!;
      expect(row.textContent).toContain("150");
      const rowRect = row.getBoundingClientRect();
      const listRect = tab.element
        .querySelector(".neuroglancer-skeleton-tree")!
        .getBoundingClientRect();
      const offsetFromMiddle =
        (rowRect.top + rowRect.bottom) / 2 -
        (listRect.top + listRect.bottom) / 2;
      expect(Math.abs(offsetFromMiddle)).toBeLessThan(40);
    });
  });
});

function makeSkeletonSourceConnection(
  spatialSkeletonEditSession: SpatialSkeletonEditSession,
) {
  return new SkeletonSourceConnection({
    spatialSkeletonEditSession,
    overlaySegments: new SkeletonOverlaySegments({
      segmentationGroupState: new WatchableValue({} as any),
      inspectedSegmentId: new WatchableValue(undefined),
      editSession: spatialSkeletonEditSession,
    }),
    skeletonNodeAccess: new WatchableValue(undefined),
    getSkeletonSourceCount: () => 0,
    spatiallyIndexedSkeletonLayer: new WatchableValue(undefined),
  });
}

function makeActivatingSegmentationLayer() {
  const spatialSkeletonEditSession = new SpatialSkeletonEditSession();
  const layer = Object.assign(Object.create(SegmentationUserLayer.prototype), {
    spatialSkeletonEditSession,
    displayState: {
      linkedSegmentationGroup: { root: { value: undefined } },
      segmentationGroupState: { value: {} },
      originalSegmentationGroupState: {
        segmentPropertyMap: new WatchableValue(undefined),
        graph: new WatchableValue(undefined),
      },
      hasVolume: new WatchableValue(false),
    },
  });
  layer.skeletonSourceConnection = makeSkeletonSourceConnection(
    spatialSkeletonEditSession,
  );
  Object.defineProperty(layer, "manager", {
    value: { chunkManager: { memoize: { getUncounted: () => undefined } } },
  });
  return { layer };
}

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

describe("layer/segmentation spatial skeleton sources", () => {
  it("shows only the first spatial skeleton source and reports the second as unsupported", () => {
    const { layer } = makeActivatingSegmentationLayer();
    const firstSkeleton = makeSkeletonSubsource();
    const secondSkeleton = makeSkeletonSubsource();

    layer.activateDataSubsources([firstSkeleton, secondSkeleton]);

    expect(firstSkeleton.activate).toHaveBeenCalled();
    expect(firstSkeleton.errorMessage).toBeUndefined();
    expect(secondSkeleton.activate).not.toHaveBeenCalled();
    expect(secondSkeleton.errorMessage).toBe(
      "Only one spatially indexed skeleton source is supported",
    );
  });
});
