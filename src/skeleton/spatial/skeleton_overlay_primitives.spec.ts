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

import type { VisibleSegmentsState } from "#src/segmentation_display_state/base.js";
import { SpatialSkeletonEditToolState } from "#src/skeleton/edit/edit_tool_state.js";
import { SpatialSkeletonEditDisplay } from "#src/skeleton/edit/spatial_skeleton_edit_display.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import type { HighlightedSkeletonNode } from "#src/skeleton/spatial/skeleton_overlay_primitives.js";
import { SkeletonOverlayPrimitives } from "#src/skeleton/spatial/skeleton_overlay_primitives.js";
import type {
  SkeletonNodeHighlightMarker,
  SkeletonPendingEditMarker,
} from "#src/skeleton/spatial/skeleton_panel_overlay.js";
import { WatchableValue } from "#src/trackable_value.js";
import { Uint64Set } from "#src/uint64_set.js";
import { getContrastRatio, getSaturation } from "#src/util/color.js";
import { vec3 } from "#src/util/geom.js";

const ring = { diameter: 10, borderWidth: 3 };

function makeOverlayPrimitives(
  options: {
    visible?: readonly bigint[];
    hiddenObjectAlpha?: number;
    segmentColors?: ReadonlyMap<bigint, vec3>;
    toGlobalPosition?: (
      modelPosition: ArrayLike<number> | undefined,
    ) => Float32Array | undefined;
  } = {},
) {
  const state = new CompleteSkeletonStore();
  const editDisplay = new SpatialSkeletonEditDisplay(() => {});
  const editTool = new SpatialSkeletonEditToolState();
  const visibleSegments = new Uint64Set();
  visibleSegments.add([...(options.visible ?? [])]);
  const selected = new WatchableValue<HighlightedSkeletonNode | undefined>(
    undefined,
  );
  const hovered = new WatchableValue<HighlightedSkeletonNode | undefined>(
    undefined,
  );
  const overlayPrimitives = new SkeletonOverlayPrimitives({
    displayState: {
      objectAlpha: new WatchableValue(1),
      hiddenObjectAlpha: new WatchableValue(options.hiddenObjectAlpha ?? 0.5),
      segmentationGroupState: new WatchableValue({
        visibleSegments,
        temporaryVisibleSegments: new Uint64Set(),
        useTemporaryVisibleSegments: new WatchableValue(false),
      } as unknown as VisibleSegmentsState),
      segmentSelectionState: { baseValue: undefined },
    },
    nodeSelection: {
      selected,
      hovered,
      toGlobalPosition:
        options.toGlobalPosition ??
        ((modelPosition) =>
          modelPosition === undefined
            ? undefined
            : Float32Array.from(modelPosition)),
    },
    skeletonStore: state,
    editDisplay,
    editTool,
    getBaseSegmentColor: (segmentId) =>
      options.segmentColors?.get(segmentId) ?? vec3.fromValues(0.2, 0.6, 0.9),
  });
  return { overlayPrimitives, state, editDisplay, editTool, selected, hovered };
}

function makeNode(nodeId: bigint, segmentId: bigint, x = Number(nodeId)) {
  return { nodeId, segmentId, position: new Float32Array([x, 0, 0]) };
}

function getMarkers(overlayPrimitives: SkeletonOverlayPrimitives) {
  return overlayPrimitives
    .computePrimitives(ring)
    .filter(
      (primitive): primitive is SkeletonNodeHighlightMarker =>
        primitive.kind === "marker",
    );
}

function getPendingEditMarkers(overlayPrimitives: SkeletonOverlayPrimitives) {
  return overlayPrimitives
    .computePrimitives(ring)
    .filter(
      (primitive): primitive is SkeletonPendingEditMarker =>
        primitive.kind === "pendingEditMarker",
    )
    .map((marker) => [marker.position[0], marker.label]);
}

function parseColor(hexColor: string) {
  return vec3.fromValues(
    ...([1, 3, 5].map(
      (offset) => parseInt(hexColor.slice(offset, offset + 2), 16) / 255,
    ) as [number, number, number]),
  );
}

describe("SkeletonOverlayPrimitives", () => {
  it("rings the selected node and the hovered node", () => {
    const { overlayPrimitives, selected, hovered } = makeOverlayPrimitives({
      visible: [7n],
    });
    selected.value = makeNode(1n, 7n);
    hovered.value = makeNode(2n, 7n);

    expect(
      getMarkers(overlayPrimitives).map((marker) => [...marker.position]),
    ).toEqual([
      [1, 0, 0],
      [2, 0, 0],
    ]);
  });

  it("draws no ring on the selected node while its highlight is hidden", () => {
    const { overlayPrimitives, editTool, selected } = makeOverlayPrimitives({
      visible: [7n],
    });
    selected.value = makeNode(1n, 7n);

    editTool.selectedNodeHighlightHidden.value = true;

    expect(getMarkers(overlayPrimitives)).toEqual([]);
  });

  it("rings a dragged node where it is dragged", () => {
    const { overlayPrimitives, state, editTool, hovered } =
      makeOverlayPrimitives({ visible: [7n] });
    state.replaceSegmentNodes([[7n, [makeNode(1n, 7n)]]]);
    hovered.value = makeNode(1n, 7n);

    editTool.setDraggedPosition(1n, [4, 5, 6]);

    expect(
      getMarkers(overlayPrimitives).map((marker) => [...marker.position]),
    ).toEqual([[4, 5, 6]]);
  });

  it("in split mode, marks the edge between the hovered node and its parent", () => {
    const { overlayPrimitives, state, editTool, hovered } =
      makeOverlayPrimitives({ visible: [7n] });
    state.replaceSegmentNodes([
      [7n, [makeNode(1n, 7n), { ...makeNode(2n, 7n), parentNodeId: 1n }]],
    ]);
    hovered.value = makeNode(2n, 7n);
    const getCutEdges = () =>
      overlayPrimitives
        .computePrimitives(ring)
        .filter((primitive) => primitive.kind === "cutEdge")
        .map(({ from, to }) => [from[0], to[0]]);

    expect(getCutEdges()).toEqual([]);
    editTool.mode.value = "split";
    expect(getCutEdges()).toEqual([[1, 2]]);
  });

  it("shows one ring when the hovered node is also the selected node", () => {
    const { overlayPrimitives, selected, hovered } = makeOverlayPrimitives({
      visible: [7n],
    });
    selected.value = makeNode(1n, 7n);
    hovered.value = makeNode(1n, 7n);

    expect(getMarkers(overlayPrimitives)).toHaveLength(1);
  });

  it("draws no ring for a node whose skeleton is fully transparent", () => {
    const { overlayPrimitives, hovered } = makeOverlayPrimitives({
      visible: [],
      hiddenObjectAlpha: 0,
    });

    hovered.value = makeNode(1n, 7n);

    expect(getMarkers(overlayPrimitives)).toEqual([]);
  });

  it("gives the selected node's ring a colour that contrasts with its skeleton's colour", () => {
    const white = vec3.fromValues(1, 1, 1);
    const black = vec3.fromValues(0, 0, 0);
    const { overlayPrimitives, selected } = makeOverlayPrimitives({
      visible: [7n, 8n],
      segmentColors: new Map([
        [7n, white],
        [8n, black],
      ]),
    });

    selected.value = makeNode(1n, 7n);
    const onWhite = parseColor(getMarkers(overlayPrimitives)[0].color);
    selected.value = makeNode(2n, 8n);
    const onBlack = parseColor(getMarkers(overlayPrimitives)[0].color);

    expect(getContrastRatio(onWhite, white)).toBeGreaterThan(4);
    expect(getContrastRatio(onBlack, black)).toBeGreaterThan(4);
  });

  it("tints the hovered ring with its skeleton's colour, never black or white", () => {
    const red = vec3.fromValues(1, 0, 0);
    const { overlayPrimitives, hovered } = makeOverlayPrimitives({
      visible: [7n],
      segmentColors: new Map([[7n, red]]),
    });

    hovered.value = makeNode(1n, 7n);
    const color = parseColor(getMarkers(overlayPrimitives)[0].color);

    expect(getSaturation(color)).toBeGreaterThan(0);
    expect(color[0]).toBeGreaterThan(color[1]);
    expect(color[0]).toBeGreaterThan(color[2]);
  });

  it("draws the ring of a provisional skeleton in the provisional colour", () => {
    const { overlayPrimitives, editDisplay, hovered } = makeOverlayPrimitives({
      visible: [7n],
    });
    editDisplay.provisionalSegmentIds.add(7n);

    hovered.value = makeNode(1n, 7n);

    // A saturated red hovered ring is desaturated towards grey.
    const color = parseColor(getMarkers(overlayPrimitives)[0].color);
    expect(color[0]).toBeGreaterThan(0.5);
    expect(color[1]).toBeCloseTo(color[2]);
    expect(color[1]).toBeLessThan(color[0]);
  });

  it("marks a queued delete on the node it removes", () => {
    const { overlayPrimitives, state, editDisplay } = makeOverlayPrimitives({
      visible: [7n],
    });
    state.replaceSegmentNodes([[7n, [makeNode(1n, 7n)]]]);
    let redraws = 0;
    overlayPrimitives.changed.add(() => ++redraws);

    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "execute",
      descriptor: {
        operation: "delete",
        segmentIds: [7n],
        logicalNodeHandles: [],
        logicalSegmentHandles: [],
        nodeId: 1n,
        lastKnownPositions: [],
      },
    });

    expect(redraws).toBe(1);
    expect(overlayPrimitives.computePrimitives(ring)).toEqual([
      expect.objectContaining({
        kind: "pendingEditMarker",
        label: "×",
        position: new Float32Array([1, 0, 0]),
      }),
    ]);
  });

  it("marks the node that a queued Undo of a delete restores with +", () => {
    const { overlayPrimitives, editDisplay } = makeOverlayPrimitives({
      visible: [7n],
    });

    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "undo",
      descriptor: {
        operation: "delete",
        segmentIds: [7n],
        logicalNodeHandles: [],
        logicalSegmentHandles: [],
        nodeId: 1n,
        lastKnownPositions: [{ nodeId: 1n, position: [1, 0, 0] }],
      },
    });

    expect(overlayPrimitives.computePrimitives(ring)).toEqual([
      expect.objectContaining({
        kind: "pendingEditMarker",
        label: "+",
        position: new Float32Array([1, 0, 0]),
      }),
    ]);
  });

  it("pending-edit markers move when the store moves the node they mark", () => {
    const { overlayPrimitives, state, editDisplay } = makeOverlayPrimitives({
      visible: [7n],
    });
    state.replaceSegmentNodes([[7n, [makeNode(1n, 7n)]]]);
    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "execute",
      descriptor: {
        operation: "delete",
        segmentIds: [7n],
        logicalNodeHandles: [],
        logicalSegmentHandles: [],
        nodeId: 1n,
        lastKnownPositions: [],
      },
    });
    overlayPrimitives.computePrimitives(ring);

    state.replaceSegmentNodes([[7n, [makeNode(1n, 7n, 5)]]]);

    expect(overlayPrimitives.computePrimitives(ring)).toEqual([
      expect.objectContaining({
        kind: "pendingEditMarker",
        position: new Float32Array([5, 0, 0]),
      }),
    ]);
  });

  it("marks both endpoints of a queued merge and joins them", () => {
    const { overlayPrimitives, editDisplay } = makeOverlayPrimitives({
      visible: [11n, 17n],
    });

    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "execute",
      descriptor: {
        operation: "merge",
        segmentIds: [11n, 17n],
        endpointNodeIds: [101n, 202n],
        lastKnownPositions: [
          { nodeId: 101n, position: [1, 2, 3] },
          { nodeId: 202n, position: [4, 5, 6] },
        ],
      },
    });

    expect(overlayPrimitives.computePrimitives(ring)).toEqual([
      expect.objectContaining({
        kind: "pendingEditMarker",
        label: "M",
        position: new Float32Array([1, 2, 3]),
      }),
      expect.objectContaining({
        kind: "pendingEditMarker",
        label: "M",
        position: new Float32Array([4, 5, 6]),
      }),
      expect.objectContaining({
        kind: "pendingEditConnector",
        from: new Float32Array([1, 2, 3]),
        to: new Float32Array([4, 5, 6]),
      }),
    ]);
  });

  it("marks one endpoint of a queued merge and draws no connector while the other's position is unknown", () => {
    const { overlayPrimitives, editDisplay } = makeOverlayPrimitives({
      visible: [11n, 17n],
    });

    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "execute",
      descriptor: {
        operation: "merge",
        segmentIds: [11n, 17n],
        endpointNodeIds: [101n, 202n],
        lastKnownPositions: [{ nodeId: 101n, position: [1, 2, 3] }],
      },
    });

    expect(overlayPrimitives.computePrimitives(ring)).toEqual([
      expect.objectContaining({
        kind: "pendingEditMarker",
        label: "M",
        position: new Float32Array([1, 2, 3]),
      }),
    ]);
  });

  it("draws a queued split's edge from the parent to the cut node", () => {
    const { overlayPrimitives, state, editDisplay } = makeOverlayPrimitives({
      visible: [7n],
    });
    state.replaceSegmentNodes([[7n, [makeNode(1n, 7n), makeNode(2n, 7n)]]]);

    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "execute",
      descriptor: {
        operation: "split",
        segmentIds: [7n],
        logicalNodeHandles: [],
        logicalSegmentHandles: [],
        cutNodeId: 2n,
        cutParentNodeId: 1n,
      },
    });

    expect(
      overlayPrimitives
        .computePrimitives(ring)
        .filter((primitive) => primitive.kind === "pendingEditConnector"),
    ).toEqual([
      expect.objectContaining({
        from: new Float32Array([1, 0, 0]),
        to: new Float32Array([2, 0, 0]),
      }),
    ]);
  });

  it("omits a queued split's edge while the parent's position is unknown", () => {
    const { overlayPrimitives, state, editDisplay } = makeOverlayPrimitives({
      visible: [7n],
    });
    state.replaceSegmentNodes([[7n, [makeNode(2n, 7n)]]]);

    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "execute",
      descriptor: {
        operation: "split",
        segmentIds: [7n],
        logicalNodeHandles: [],
        logicalSegmentHandles: [],
        cutNodeId: 2n,
        cutParentNodeId: 1n,
      },
    });

    expect(overlayPrimitives.computePrimitives(ring)).toEqual([
      expect.objectContaining({
        kind: "pendingEditMarker",
        label: "S",
        position: new Float32Array([2, 0, 0]),
      }),
    ]);
  });

  it("prefers a node's current position to the one captured when the edit was queued", () => {
    const { overlayPrimitives, state, editDisplay } = makeOverlayPrimitives({
      visible: [7n],
    });
    state.replaceSegmentNodes([[7n, [makeNode(1n, 7n, 9)]]]);

    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "execute",
      descriptor: {
        operation: "delete",
        segmentIds: [7n],
        logicalNodeHandles: [],
        logicalSegmentHandles: [],
        nodeId: 1n,
        lastKnownPositions: [{ nodeId: 1n, position: [1, 2, 3] }],
      },
    });

    expect(overlayPrimitives.computePrimitives(ring)).toEqual([
      expect.objectContaining({
        kind: "pendingEditMarker",
        position: new Float32Array([9, 0, 0]),
      }),
    ]);
  });

  it("labels each queued edit's nodes with its operation: × delete, R reroot, S split, M merge", () => {
    const { overlayPrimitives, state, editDisplay } = makeOverlayPrimitives({
      visible: [7n],
    });
    state.replaceSegmentNodes([
      [7n, [1n, 2n, 3n, 4n, 5n, 6n, 7n].map((nodeId) => makeNode(nodeId, 7n))],
    ]);
    const common = {
      segmentIds: [7n],
      logicalNodeHandles: [],
      logicalSegmentHandles: [],
    };

    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "execute",
      descriptor: {
        ...common,
        operation: "delete",
        nodeId: 1n,
        lastKnownPositions: [],
      },
    });
    editDisplay.setPendingEdit({
      intentId: 2,
      kind: "execute",
      descriptor: {
        ...common,
        operation: "reroot",
        nodeId: 2n,
        rootNodeId: 3n,
      },
    });
    editDisplay.setPendingEdit({
      intentId: 3,
      kind: "execute",
      descriptor: {
        ...common,
        operation: "split",
        cutNodeId: 4n,
        cutParentNodeId: 5n,
      },
    });
    editDisplay.setPendingEdit({
      intentId: 4,
      kind: "execute",
      descriptor: {
        operation: "merge",
        segmentIds: [7n],
        endpointNodeIds: [6n, 7n],
      },
    });

    expect(getPendingEditMarkers(overlayPrimitives)).toEqual([
      [1, "×"],
      [2, "R"],
      [3, "R"],
      [4, "S"],
      [5, "S"],
      [6, "M"],
      [7, "M"],
    ]);
  });

  it("marks the new and the former root of a queued reroot without joining them", () => {
    const { overlayPrimitives, state, editDisplay } = makeOverlayPrimitives({
      visible: [7n],
    });
    state.replaceSegmentNodes([[7n, [makeNode(1n, 7n), makeNode(2n, 7n)]]]);

    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "execute",
      descriptor: {
        operation: "reroot",
        segmentIds: [7n],
        logicalNodeHandles: [],
        logicalSegmentHandles: [],
        nodeId: 2n,
        rootNodeId: 1n,
      },
    });

    expect(overlayPrimitives.computePrimitives(ring)).toEqual([
      expect.objectContaining({
        kind: "pendingEditMarker",
        label: "R",
        position: new Float32Array([2, 0, 0]),
      }),
      expect.objectContaining({
        kind: "pendingEditMarker",
        label: "R",
        position: new Float32Array([1, 0, 0]),
      }),
    ]);
  });

  it("draws a queued edit's ring outside the node's selection ring", () => {
    const { overlayPrimitives, editDisplay } = makeOverlayPrimitives({
      visible: [7n],
    });

    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "execute",
      descriptor: {
        operation: "delete",
        segmentIds: [7n],
        logicalNodeHandles: [],
        logicalSegmentHandles: [],
        nodeId: 1n,
        lastKnownPositions: [{ nodeId: 1n, position: [1, 0, 0] }],
      },
    });

    const [marker] = overlayPrimitives.computePrimitives({
      diameter: 10,
      borderWidth: 3,
    }) as SkeletonPendingEditMarker[];
    expect(marker.ring.diameter).toBeGreaterThan(10);
  });

  it("omits a queued edit's marker whose node has no position in the current view", () => {
    const { overlayPrimitives, editDisplay } = makeOverlayPrimitives({
      visible: [7n],
      toGlobalPosition: () => undefined,
    });

    editDisplay.setPendingEdit({
      intentId: 1,
      kind: "execute",
      descriptor: {
        operation: "delete",
        segmentIds: [7n],
        logicalNodeHandles: [],
        logicalSegmentHandles: [],
        nodeId: 1n,
        lastKnownPositions: [{ nodeId: 1n, position: [1, 0, 0] }],
      },
    });

    expect(overlayPrimitives.computePrimitives(ring)).toEqual([]);
  });
});
