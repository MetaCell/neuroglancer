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
import { SkeletonSourceConnection } from "#src/layer/segmentation/skeleton_source_connection.js";
import { SpatialSkeletonEditSession } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import { MultiscaleSpatiallyIndexedSkeletonSource } from "#src/skeleton/spatial/frontend.js";
import { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import { WatchableValue } from "#src/trackable_value.js";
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

function makeSkeletonSourceConnection(
  spatialSkeletonEditSession: SpatialSkeletonEditSession,
) {
  return new SkeletonSourceConnection({
    spatialSkeletonEditSession,
    overlaySegments: new SkeletonOverlaySegments({
      segmentationGroupState: new WatchableValue({} as any),
      editSession: spatialSkeletonEditSession,
    }),
    skeletonNodeAccess: new WatchableValue(undefined),
    spatiallyIndexedSkeletonLayer: new WatchableValue(undefined),
  });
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
