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
  MouseSelectionState,
  UserLayer,
  UserLayerSelectionState,
} from "#src/layer/index.js";
import { TrackableDataSelectionState } from "#src/layer/index.js";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import {
  getSegmentIdFromLayerSelectionValue,
  SkeletonHoverState,
  SkeletonNodeSelection,
} from "#src/layer/segmentation/skeleton_node_selection.js";
import type { RenderLayerTransform } from "#src/render_coordinate_transform.js";
import { Uint64MapEntry } from "#src/segmentation_display_state/base.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import {
  SkeletonNavigation,
  type SkeletonNodeAccess,
} from "#src/skeleton/navigation.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { StatusMessage } from "#src/status.js";
import { WatchableValue } from "#src/trackable_value.js";
import { NullarySignal } from "#src/util/signal.js";

interface HoverMouseState {
  active: boolean;
  pickedRenderLayer: unknown;
  pickedSpatialSkeleton?: { nodeId?: bigint; segmentId?: bigint };
}

function makeHoverHarness() {
  const renderLayer = {};
  const otherRenderLayer = {};
  const listeners: Array<() => void> = [];
  let mouseState: HoverMouseState = {
    active: false,
    pickedRenderLayer: null,
  };
  const layerSelectedValues = {
    changed: {
      add: (listener: () => void) => {
        listeners.push(listener);
        return () => true as boolean;
      },
    },
    get mouseState() {
      return mouseState;
    },
  };
  const hoverState = new SkeletonHoverState();
  hoverState.bindTo(
    layerSelectedValues as LayerSelectedValues,
    { renderLayers: [renderLayer] } as unknown as SegmentationUserLayer,
  );
  const moveMouse = (nextMouseState: HoverMouseState) => {
    mouseState = nextMouseState;
    for (const listener of listeners) listener();
  };
  return { hoverState, renderLayer, otherRenderLayer, moveMouse };
}

describe("segment selection", () => {
  it("looks up the skeleton of the clicked segment, not its merged representative", () => {
    expect(
      getSegmentIdFromLayerSelectionValue({
        value: new Uint64MapEntry(7n, 3n),
      }),
    ).toBe(7n);
  });

  it("reports a hovered node only once both its node id and segment id are known", () => {
    const { hoverState, renderLayer, moveMouse } = makeHoverHarness();

    moveMouse({
      active: true,
      pickedRenderLayer: renderLayer,
      pickedSpatialSkeleton: { nodeId: 31n },
    });
    expect(hoverState.value).toBeUndefined();

    moveMouse({
      active: true,
      pickedRenderLayer: renderLayer,
      pickedSpatialSkeleton: { nodeId: 31n, segmentId: 7n },
    });
    expect(hoverState.value).toEqual({ nodeId: 31n, segmentId: 7n });
    hoverState.dispose();
  });

  it("ignores a node of another layer's skeleton", () => {
    const { hoverState, otherRenderLayer, moveMouse } = makeHoverHarness();

    moveMouse({
      active: true,
      pickedRenderLayer: otherRenderLayer,
      pickedSpatialSkeleton: { nodeId: 31n, segmentId: 7n },
    });

    expect(hoverState.value).toBeUndefined();
    hoverState.dispose();
  });

  it("ignores a node under a mouse that is not over a panel", () => {
    const { hoverState, renderLayer, moveMouse } = makeHoverHarness();

    moveMouse({
      active: false,
      pickedRenderLayer: renderLayer,
      pickedSpatialSkeleton: { nodeId: 31n, segmentId: 7n },
    });

    expect(hoverState.value).toBeUndefined();
    hoverState.dispose();
  });
});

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
      recordsTrueEndsAndDescriptions: false,
      displayState: {
        transform: new WatchableValue(makeIdentityTransform()),
      },
    },
  );
  const spatiallyIndexedSkeletonLayer = new WatchableValue({
    getNode: (nodeId: bigint) =>
      loadedNodes.find((node) => node.nodeId === nodeId),
  } as unknown as SpatiallyIndexedSkeletonLayer);
  const skeletonStore = new CompleteSkeletonStore();
  const selection = new SkeletonNodeSelection({
    layer,
    skeletonNodeAccess,
    spatiallyIndexedSkeletonLayer,
    skeletonStore,
  });
  const readLayerEntry = () =>
    selectionState.value?.layers.find((entry) => entry.layer === layer)
      ?.state as (UserLayerSelectionState & { nodeId?: bigint }) | undefined;
  return {
    selection,
    selectionState,
    setLayerPosition,
    readLayerEntry,
    skeletonStore,
  };
}

function makeHints(
  hints: {
    nodeIdRemappings?: [bigint, bigint][];
    segmentIdRemappings?: [bigint, bigint][];
  } = {},
) {
  return {
    nodeIdRemappings: new Map(hints.nodeIdRemappings),
    segmentIdRemappings: new Map(hints.segmentIdRemappings),
    segmentVisibility: [],
    selectedNode: undefined,
  };
}

describe("SkeletonNodeSelection", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("a pinned node selection follows the node when the server renumbers it", () => {
    const { selection, selectionState, readLayerEntry } =
      makeSelectionHarness();
    selection.select(5n, true, { segmentId: 1n, position: [1, 2, 3] });

    selection.applyPreviewUiHints(makeHints({ nodeIdRemappings: [[5n, 9n]] }));

    expect(readLayerEntry()?.nodeId).toBe(9n);
    expect(selectionState.pin.value).toBe(true);
    expect(selection.selected.value).toEqual({
      nodeId: 9n,
      segmentId: 1n,
      position: new Float32Array([1, 2, 3]),
    });
  });

  it("a pinned node selection moves to the surviving skeleton after a merge", () => {
    const { selection, readLayerEntry } = makeSelectionHarness();
    selection.select(5n, true, { segmentId: 1n });

    selection.applyPreviewUiHints(
      makeHints({ segmentIdRemappings: [[1n, 2n]] }),
    );

    expect(readLayerEntry()?.value).toBe(2n);
    expect(selection.selected.value?.segmentId).toBe(2n);
  });

  it("the selection follows a node into a new skeleton", () => {
    const { selection, readLayerEntry, skeletonStore } = makeSelectionHarness();
    skeletonStore.replaceSegmentNodes([
      [1n, [{ nodeId: 5n, segmentId: 1n, position: [1, 2, 3] }]],
    ]);
    selection.select(5n, true);

    skeletonStore.replaceSegmentNodes([
      [1n, []],
      [2n, [{ nodeId: 5n, segmentId: 2n, position: [1, 2, 3] }]],
    ]);

    expect(readLayerEntry()?.value).toBe(2n);
    expect(selection.selected.value?.segmentId).toBe(2n);
  });

  it("selecting a node shows it in the Selection panel with its skeleton and position", () => {
    const { selection, selectionState, readLayerEntry } = makeSelectionHarness({
      loadedNodes: [
        { nodeId: 5n, segmentId: 1n, position: new Float32Array([4, 5, 6]) },
      ],
    });

    selection.select(5n, true);

    expect(readLayerEntry()).toMatchObject({ nodeId: 5n, value: 1n });
    expect(selectionState.pin.value).toBe(true);
    expect(selectionState.value?.position).toEqual(new Float32Array([4, 5, 6]));
    expect(selection.selected.value).toEqual({
      nodeId: 5n,
      segmentId: 1n,
      position: new Float32Array([4, 5, 6]),
    });
  });

  it("selecting a node that is not loaded keeps the last known position for the same node", () => {
    const { selection } = makeSelectionHarness();

    selection.select(5n, true, { segmentId: 1n, position: [1, 2, 3] });
    selection.select(5n, true, { segmentId: 1n });

    expect(selection.selected.value?.position).toEqual(
      new Float32Array([1, 2, 3]),
    );
  });

  it("clearing the selection removes the node from the Selection panel", () => {
    const { selection, readLayerEntry } = makeSelectionHarness();
    selection.select(5n, true, { segmentId: 1n });

    selection.clear(true);

    expect(readLayerEntry()?.nodeId).toBeUndefined();
    expect(selection.selected.value).toBeUndefined();
  });

  it("choosing a node in the Selection panel history restores that node as selected", () => {
    const { selection, selectionState } = makeSelectionHarness();
    selection.select(5n, true, { segmentId: 1n });
    selection.select(6n, true, { segmentId: 1n });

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
    selection.select(2n, true);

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

  it("a saved state restores the selected node, even an id above double precision", () => {
    const { selection } = makeSelectionHarness();
    const nodeIdAboveDoublePrecision = 2n ** 60n + 1n;
    const savedJson: Record<string, unknown> = {};
    selection.writeSelectionState(
      { nodeId: nodeIdAboveDoublePrecision, value: 1n },
      savedJson,
    );

    const restoredState = { nodeId: undefined, value: undefined };
    selection.restoreSelectionState(
      restoredState,
      JSON.parse(JSON.stringify(savedJson)),
    );

    expect(restoredState.nodeId).toBe(nodeIdAboveDoublePrecision);
  });

  it("a saved state with an unreadable node id restores no node", () => {
    const { selection } = makeSelectionHarness();
    const restoredState = { nodeId: 3n as bigint | undefined, value: "7" };

    selection.restoreSelectionState(restoredState, { nodeId: "not-a-node" });

    expect(restoredState.nodeId).toBeUndefined();
  });

  it("picking a node in another layer leaves this layer's selection alone", () => {
    const { selection } = makeSelectionHarness();
    const state = { nodeId: undefined, value: undefined };

    selection.captureSelectionState(state, {
      pickedRenderLayer: {},
      pickedSpatialSkeleton: { nodeId: 5n, segmentId: 1n },
    } as unknown as MouseSelectionState);

    expect(state).toEqual({ nodeId: undefined, value: undefined });
  });
});
