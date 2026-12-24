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
import type { SegmentationLayerSelectionState } from "#src/layer/segmentation/index.js";
import { SkeletonNodeSelection } from "#src/layer/segmentation/skeleton_node_selection.js";
import { SkeletonSourceConnection } from "#src/layer/segmentation/skeleton_source_connection.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import { SpatialSkeletonEditSession } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type { SkeletonNodeAccess } from "#src/skeleton/navigation.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { WatchableValue } from "#src/trackable_value.js";
import { displaySkeletonNodeSelection } from "#src/ui/skeleton_selection_details.js";
import { NullarySignal } from "#src/util/signal.js";
import { DependentViewContext } from "#src/widget/dependent_view_widget.js";

function makeNode(
  nodeId: bigint,
  options: {
    parentNodeId?: bigint;
    position?: [number, number, number];
  } = {},
): SkeletonNode {
  return {
    nodeId,
    segmentId: 5n,
    position: new Float32Array(options.position ?? [1, 2, 3]),
    parentNodeId: options.parentNodeId,
  };
}

function makeDetailsLayer(
  options: {
    layerDimensionNames?: string[];
    loadedSegmentNodes?: SkeletonNode[];
  } = {},
) {
  const skeletonStore = new CompleteSkeletonStore();
  const layerSelectedValues = {
    changed: new NullarySignal(),
    mouseState: { active: false },
  } as unknown as LayerSelectedValues;
  const selectionState = new TrackableDataSelectionState(
    new WatchableValue(emptyInvalidCoordinateSpace),
    layerSelectedValues,
  );
  const userLayer = {
    manager: {
      layerSelectedValues,
      root: {
        selectionState,
        globalPosition: new WatchableValue(new Float32Array(3)),
      },
    },
    renderLayers: [],
    initializeSelectionState(state: UserLayerSelectionState) {
      state.value = undefined;
      (state as { nodeId?: bigint }).nodeId = undefined;
    },
    setLayerPosition: vi.fn(),
  } as unknown as UserLayer;
  const transform =
    options.layerDimensionNames === undefined
      ? undefined
      : {
          rank: 3,
          modelToRenderLayerTransform: new Float32Array([
            1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
          ]),
          layerDimensionNames: options.layerDimensionNames,
        };
  const skeletonNodeAccess = new WatchableValue<SkeletonNodeAccess | undefined>(
    {
      getSegmentNodes: () => options.loadedSegmentNodes ?? [],
      parentsInferred: false,
      nodesChanged: new NullarySignal(),
      hasPickableNodes: false,
      recordsTrueEndsAndDescriptions: false,
      displayState: { transform: new WatchableValue(transform as any) },
    },
  );
  const spatiallyIndexedSkeletonLayer = new WatchableValue<
    SpatiallyIndexedSkeletonLayer | undefined
  >({
    getNode: () => undefined,
  } as unknown as SpatiallyIndexedSkeletonLayer);
  const skeletonNodeSelection = new SkeletonNodeSelection({
    layer: userLayer,
    skeletonNodeAccess,
    spatiallyIndexedSkeletonLayer,
    skeletonStore,
  });
  const spatialSkeletonEditSession = new SpatialSkeletonEditSession(
    skeletonStore,
  );
  const segmentationGroupState = new WatchableValue({} as any);
  const skeletonSourceConnection = new SkeletonSourceConnection({
    spatialSkeletonEditSession,
    selection: skeletonNodeSelection,
    overlaySegments: new SkeletonOverlaySegments({
      segmentationGroupState,
      skeletonStore,
      editDisplay: spatialSkeletonEditSession.display,
    }),
    segmentationGroupState,
    skeletonNodeAccess,
    spatiallyIndexedSkeletonLayer,
  });
  return {
    skeletonStore,
    skeletonSourceConnection,
    skeletonNodeSelection,
    skeletonNodeAccess,
  };
}

function showSelectedNode(
  layer: ReturnType<typeof makeDetailsLayer>,
  nodeId: bigint,
  segmentId?: bigint,
) {
  const parent = document.createElement("div");
  document.body.appendChild(parent);
  const context = new DependentViewContext(() => {});
  displaySkeletonNodeSelection(
    layer,
    { nodeId, value: segmentId } as SegmentationLayerSelectionState,
    parent,
    context,
  );
  return parent;
}

function getPropertyLabels(parent: HTMLElement) {
  return Array.from(
    parent.querySelectorAll(".neuroglancer-annotation-property-label"),
    (label) => label.textContent,
  );
}

afterEach(() => {
  document.body.replaceChildren();
});

describe("skeleton selection details", () => {
  it("shows the node position in the layer's own dimension names", () => {
    const layer = makeDetailsLayer({
      layerDimensionNames: ["a", "b", "c"],
    });
    layer.skeletonStore.replaceSegmentNodes([
      [5n, [makeNode(1n, { position: [10.4, 20.6, 30] })]],
    ]);
    const parent = showSelectedNode(layer, 1n);
    const coordinates = parent.querySelector<HTMLElement>(
      ".neuroglancer-selection-details-skeleton-summary-coordinates",
    )!;
    expect(coordinates.textContent).toBe("10 21 30");
    expect(coordinates.title).toBe("a: 10 b: 21 c: 30");
  });

  it("lists the node id before the node type, for a cached node and for a node only on screen", () => {
    const fullLayer = makeDetailsLayer();
    fullLayer.skeletonStore.replaceSegmentNodes([
      [5n, [makeNode(1n), makeNode(2n, { parentNodeId: 1n })]],
    ]);
    expect(
      getPropertyLabels(showSelectedNode(fullLayer, 2n)).slice(0, 2),
    ).toEqual(["Node ID", "Node type"]);

    const outlineLayer = makeDetailsLayer({
      loadedSegmentNodes: [makeNode(1n), makeNode(2n, { parentNodeId: 1n })],
    });
    expect(getPropertyLabels(showSelectedNode(outlineLayer, 2n, 5n))).toEqual([
      "Node ID",
      "Node type",
    ]);
  });

  it("explains when the selected node is not in loaded or cached skeleton data", () => {
    const layer = makeDetailsLayer();
    const parent = showSelectedNode(layer, 9n);
    expect(parent.textContent).toContain(
      "Selected node is not available in the current loaded or cached skeleton data.",
    );
  });
});
