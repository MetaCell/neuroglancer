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

import { describe, expect, it, vi } from "vitest";

import { emptyInvalidCoordinateSpace } from "#src/coordinate_transform.js";
import { TrackableDataSelectionState } from "#src/layer/index.js";
import { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { SkeletonNodeSelection } from "#src/layer/segmentation/skeleton_node_selection.js";
import { SkeletonSourceConnection } from "#src/layer/segmentation/skeleton_source_connection.js";
import { SpatialSkeletonEditSession } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import { MultiscaleSpatiallyIndexedSkeletonSource } from "#src/skeleton/spatial/frontend.js";
import { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import { WatchableValue } from "#src/trackable_value.js";
import { RefCounted } from "#src/util/disposable.js";
import { NullarySignal } from "#src/util/signal.js";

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
    spatiallyIndexedSkeletonLayer: new WatchableValue(undefined),
    spatialSkeletonEditSession: new SpatialSkeletonEditSession(),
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

  it("clicking a skeleton node selects the node and its skeleton, not the voxel below it", () => {
    const { layer, renderLayer } = makeSelectionHookLayer();
    const state: any = {};
    layer.initializeSelectionState(state);

    layer.captureSelectionState(state, {
      active: true,
      position: new Float32Array(0),
      pickedRenderLayer: renderLayer,
      pickedSpatialSkeleton: { nodeId: 31n, segmentId: 9n },
    } as any);

    expect(state.nodeId).toBe(31n);
    expect(state.value).toBe(9n);
  });

  it("a node picked in another layer's skeleton leaves the voxel selection", () => {
    const { layer } = makeSelectionHookLayer();
    const state: any = {};
    layer.initializeSelectionState(state);

    layer.captureSelectionState(state, {
      active: true,
      position: new Float32Array(0),
      pickedRenderLayer: {},
      pickedSpatialSkeleton: { nodeId: 31n, segmentId: 9n },
    } as any);

    expect(state.nodeId).toBeUndefined();
    expect(state.value).toBe(7n);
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
