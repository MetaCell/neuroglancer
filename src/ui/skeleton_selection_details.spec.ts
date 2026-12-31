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
import { SkeletonNodeSelection } from "#src/layer/segmentation/skeleton/node_selection.js";
import type { VisibleSegmentsState } from "#src/segmentation_display_state/base.js";
import { SharedDisjointUint64Sets } from "#src/shared_disjoint_sets.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import type { SkeletonNodeAccess } from "#src/skeleton/navigation.js";
import { WatchableValue } from "#src/trackable_value.js";
import { displaySkeletonNodeSelection } from "#src/ui/skeleton_selection_details.js";
import { Uint64OrderedSet } from "#src/uint64_ordered_set.js";
import { Uint64Set } from "#src/uint64_set.js";
import { NullarySignal } from "#src/util/signal.js";
import { DependentViewContext } from "#src/widget/dependent_view_widget.js";

function makeNode(
  nodeId: bigint,
  options: {
    parentNodeId?: bigint;
  } = {},
): SkeletonNode {
  return {
    nodeId,
    segmentId: 5n,
    position: new Float32Array([1, 2, 3]),
    parentNodeId: options.parentNodeId,
  };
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

function makeDetailsLayer(
  options: {
    loadedSegmentNodes?: SkeletonNode[];
  } = {},
) {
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
  const skeletonNodeAccess = new WatchableValue<SkeletonNodeAccess | undefined>(
    {
      getSegmentNodes: () => options.loadedSegmentNodes ?? [],
      parentsInferred: false,
      nodesChanged: new NullarySignal(),
      hasPickableNodes: false,
      displayState: { transform: new WatchableValue(undefined as any) },
    },
  );
  const skeletonNodeSelection = new SkeletonNodeSelection({
    layer: userLayer,
    skeletonNodeAccess,
    segmentationGroupState: new WatchableValue(makeSegmentationGroupState()),
  });
  return {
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

function getPropertyRows(parent: HTMLElement) {
  return Array.from(
    parent.querySelectorAll(".neuroglancer-annotation-property"),
    (row) => Array.from(row.children, (cell) => cell.textContent),
  );
}

afterEach(() => {
  document.body.replaceChildren();
});

describe("skeleton selection details", () => {
  it("lists the node id, then the node type, of a loaded node", () => {
    const outlineLayer = makeDetailsLayer({
      loadedSegmentNodes: [makeNode(1n), makeNode(2n, { parentNodeId: 1n })],
    });
    expect(getPropertyRows(showSelectedNode(outlineLayer, 2n, 5n))).toEqual([
      ["Node ID", "2"],
      ["Node type", "Leaf"],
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
