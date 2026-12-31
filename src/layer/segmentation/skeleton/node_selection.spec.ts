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

import { emptyInvalidCoordinateSpace } from "#src/coordinate_transform.js";
import type {
  LayerSelectedValues,
  UserLayer,
  UserLayerSelectionState,
} from "#src/layer/index.js";
import { TrackableDataSelectionState } from "#src/layer/index.js";
import { SkeletonNodeSelection } from "#src/layer/segmentation/skeleton/node_selection.js";
import type { RenderLayerTransform } from "#src/render_coordinate_transform.js";
import { VisibleSegmentEquivalencePolicy } from "#src/segmentation_graph/segment_id.js";
import type { VisibleSegmentsState } from "#src/segmentation_display_state/base.js";
import { Uint64MapEntry } from "#src/segmentation_display_state/base.js";
import { SharedDisjointUint64Sets } from "#src/shared_disjoint_sets.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import {
  SkeletonNavigation,
  type SkeletonNodeAccess,
} from "#src/skeleton/navigation.js";
import { StatusMessage } from "#src/status.js";
import { WatchableValue } from "#src/trackable_value.js";
import { Uint64OrderedSet } from "#src/uint64_ordered_set.js";
import { Uint64Set } from "#src/uint64_set.js";
import { NullarySignal } from "#src/util/signal.js";

function makeIdentityTransform() {
  return {
    rank: 3,
    modelToRenderLayerTransform: new Float32Array([
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
    ]),
    globalToRenderLayerDimensions: [0, 1, 2],
    error: undefined,
  } as unknown as RenderLayerTransform;
}

function makeSegmentationGroupState() {
  return {
    visibleSegments: new Uint64Set(),
    selectedSegments: new Uint64OrderedSet(),
    segmentEquivalences: new SharedDisjointUint64Sets(),
    temporaryVisibleSegments: new Uint64Set(),
    temporarySegmentEquivalences: new SharedDisjointUint64Sets(),
    useTemporaryVisibleSegments: new WatchableValue(false),
    useTemporarySegmentEquivalences: new WatchableValue(false),
  } as unknown as VisibleSegmentsState;
}

function makeSelectionHarness(
  options: { loadedNodes?: readonly SkeletonNode[] } = {},
) {
  const loadedNodes = options.loadedNodes ?? [];
  const layerSelectedValues = {
    changed: new NullarySignal(),
    mouseState: { active: false },
  } as unknown as LayerSelectedValues;
  const selectionState = new TrackableDataSelectionState(
    new WatchableValue(emptyInvalidCoordinateSpace),
    layerSelectedValues,
  );
  selectionState.location.visible = true;
  const setLayerPosition = vi.fn();
  const renderLayer = {};
  const layer = {
    manager: {
      layerSelectedValues,
      root: {
        selectionState,
        globalPosition: new WatchableValue(new Float32Array(3)),
      },
    },
    renderLayers: [renderLayer],
    initializeSelectionState(state: UserLayerSelectionState) {
      state.value = undefined;
      (state as { nodeId?: bigint }).nodeId = undefined;
    },
    setLayerPosition,
  } as unknown as UserLayer;
  const skeletonNodeAccess = new WatchableValue<SkeletonNodeAccess | undefined>(
    {
      getSegmentNodes: (segmentId) =>
        loadedNodes.filter((node) => node.segmentId === segmentId),
      parentsInferred: false,
      nodesChanged: new NullarySignal(),
      hasPickableNodes: false,
      displayState: {
        transform: new WatchableValue(makeIdentityTransform()),
      },
    },
  );
  const segmentationGroupState = makeSegmentationGroupState();
  const selection = new SkeletonNodeSelection({
    layer,
    skeletonNodeAccess,
    segmentationGroupState: new WatchableValue(segmentationGroupState),
  });
  const hoverSegment = (segmentId: bigint | Uint64MapEntry) => {
    selectionState.value = {
      layers: [
        { layer, state: { value: segmentId } as UserLayerSelectionState },
      ],
      coordinateSpace: emptyInvalidCoordinateSpace,
      position: undefined,
    };
  };
  return {
    selection,
    segmentationGroupState,
    selectionState,
    hoverSegment,
    setLayerPosition,
  };
}

describe("SkeletonNodeSelection", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it("moving the mouse quickly across skeletons inspects only the one it stops on", () => {
    vi.useFakeTimers();
    const { selection, selectionState, hoverSegment } = makeSelectionHarness();
    selectionState.pin.value = false;
    const inspectedSegmentIds: (bigint | undefined)[] = [];
    selection.inspectedSegmentId.changed.add(() => {
      inspectedSegmentIds.push(selection.inspectedSegmentId.value);
    });

    for (const segmentId of [1n, 2n, 3n]) {
      hoverSegment(segmentId);
      vi.advanceTimersByTime(100);
    }
    // Small movements over the same skeleton do not restart the wait.
    hoverSegment(3n);
    vi.advanceTimersByTime(100);

    expect(inspectedSegmentIds).toEqual([3n]);
  });

  it("pinning a skeleton inspects it at once", () => {
    vi.useFakeTimers();
    const { selection, selectionState, hoverSegment } = makeSelectionHarness();
    selectionState.pin.value = false;
    hoverSegment(1n);
    expect(selection.inspectedSegmentId.value).toBeUndefined();

    selectionState.pin.value = true;

    expect(selection.inspectedSegmentId.value).toBe(1n);
  });

  it("picking a merged segment inspects the skeleton of the clicked member", () => {
    const { selection, segmentationGroupState, hoverSegment } =
      makeSelectionHarness();
    segmentationGroupState.segmentEquivalences.link(3n, 7n);

    hoverSegment(new Uint64MapEntry(7n, 3n));

    expect(selection.inspectedSegmentId.value).toBe(7n);
  });

  it("picking a supervoxel inspects the root skeleton when only root skeletons are drawn", () => {
    const { selection, segmentationGroupState, hoverSegment } =
      makeSelectionHarness();
    const { segmentEquivalences } = segmentationGroupState;
    segmentEquivalences.disjointSets.visibleSegmentEquivalencePolicy.value =
      VisibleSegmentEquivalencePolicy.MAX_REPRESENTATIVE |
      VisibleSegmentEquivalencePolicy.NONREPRESENTATIVE_EXCLUDED;

    hoverSegment(3n);
    segmentEquivalences.link(3n, 7n);

    expect(selection.inspectedSegmentId.value).toBe(7n);
  });

  it("choosing a node in the Selection panel history restores that node as selected", () => {
    const { selection, selectionState } = makeSelectionHarness();
    selection.select(5n, { segmentId: 1n });
    selection.select(6n, { segmentId: 1n });

    selectionState.goBack();

    expect(selection.selected.value?.nodeId).toBe(5n);
  });

  it("navigating to a parent selects it and moves the view to it", () => {
    const { selection, setLayerPosition } = makeSelectionHarness({
      loadedNodes: [
        { nodeId: 1n, segmentId: 1n, position: new Float32Array([0, 0, 0]) },
        {
          nodeId: 2n,
          segmentId: 1n,
          parentNodeId: 1n,
          position: new Float32Array([10, 0, 0]),
        },
      ],
    });
    selection.select(2n, { segmentId: 1n });

    selection.navigate(SkeletonNavigation.PARENT);

    expect(selection.selected.value?.nodeId).toBe(1n);
    expect(setLayerPosition).toHaveBeenCalledWith(
      expect.anything(),
      new Float32Array([0, 0, 0]),
    );
  });

  it("navigating when no node is selected reports why instead of moving the view", () => {
    const { selection, setLayerPosition } = makeSelectionHarness();
    const showMessage = vi
      .spyOn(StatusMessage, "showTemporaryMessage")
      .mockReturnValue(undefined as unknown as StatusMessage);

    selection.navigate(SkeletonNavigation.PARENT);

    expect(showMessage).toHaveBeenCalledWith(
      "No segment/skeleton is selected.",
    );
    expect(setLayerPosition).not.toHaveBeenCalled();
  });

  it("a saved state with an unreadable node id restores no node", () => {
    const { selection } = makeSelectionHarness();
    const restoredState = { nodeId: 3n as bigint | undefined, value: "7" };

    selection.restoreSelectionState(restoredState, { nodeId: "not-a-node" });

    expect(restoredState.nodeId).toBeUndefined();
  });
});
