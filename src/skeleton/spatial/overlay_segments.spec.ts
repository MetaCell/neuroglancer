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
import {
  SpatialSkeletonEditSession,
  SpatialSkeletonSessionPreviewTarget,
} from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import { SpatialSkeletonEditPreview } from "#src/skeleton/edit_queue/preview.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import {
  buildSpatiallyIndexedSkeletonOverlayGeometry,
  SkeletonOverlaySegments,
} from "#src/skeleton/spatial/overlay_segments.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { WatchableValue } from "#src/trackable_value.js";
import { Uint64Set } from "#src/uint64_set.js";
import { bigintCompare } from "#src/util/bigint.js";

describe("buildSpatiallyIndexedSkeletonOverlayGeometry", () => {
  it("draws each node of a skeleton once", () => {
    const geometry = buildSpatiallyIndexedSkeletonOverlayGeometry([
      [
        {
          nodeId: 1n,
          segmentId: 11n,
          position: new Float32Array([1, 2, 3]),
        },
        {
          nodeId: 2n,
          segmentId: 11n,
          position: new Float32Array([4, 5, 6]),
          parentNodeId: 1n,
        },
      ],
      [
        {
          nodeId: 2n,
          segmentId: 11n,
          position: new Float32Array([40, 50, 60]),
          parentNodeId: 1n,
        },
        {
          nodeId: 3n,
          segmentId: 13n,
          position: new Float32Array([7, 8, 9]),
        },
      ],
    ]);

    expect(geometry.numVertices).toBe(3);
    expect([...geometry.nodeIds]).toEqual([1n, 2n, 3n]);
    expect([...geometry.segmentIds]).toEqual([11n, 11n, 13n]);
    expect([...geometry.positions]).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    expect([...geometry.indices]).toEqual([1, 0]);
  });
});

function makeNode(nodeId: bigint, segmentId: bigint) {
  return { nodeId, segmentId, position: [Number(nodeId), 0, 0] };
}

function makeOverlaySegments(
  options: {
    visible?: readonly bigint[];
    skeletonLayer?: SpatiallyIndexedSkeletonLayer;
  } = {},
) {
  const session = new SpatialSkeletonEditSession(new CompleteSkeletonStore());
  const state = session.store;
  const visibleSegments = new Uint64Set();
  visibleSegments.add([...(options.visible ?? [])]);
  const overlaySegments = new SkeletonOverlaySegments({
    segmentationGroupState: new WatchableValue({
      visibleSegments,
      temporaryVisibleSegments: new Uint64Set(),
      useTemporaryVisibleSegments: new WatchableValue(false),
    } as unknown as VisibleSegmentsState),
    skeletonStore: state,
    editDisplay: session.display,
    draggedNode: session.editTool.draggedNode,
  });
  const skeletonLayer =
    options.skeletonLayer ?? ({} as SpatiallyIndexedSkeletonLayer);
  let frameNumber = 0;
  const drawFrame = () =>
    overlaySegments.updateGeometries(skeletonLayer, ++frameNumber);
  return { overlaySegments, session, state, visibleSegments, drawFrame };
}

function makeLoadingSkeletonLayer() {
  const requestedSegmentIds: bigint[] = [];
  const skeletonLayer = {
    fragmentSource: {
      async getSkeletonManifest(segmentId: bigint) {
        requestedSegmentIds.push(segmentId);
        return { fragmentKeys: [] };
      },
      async getSkeletonFragment() {
        return { nodes: [], edges: [] };
      },
    },
  } as unknown as SpatiallyIndexedSkeletonLayer;
  return { skeletonLayer, requestedSegmentIds };
}

function deleteOnlyNode(
  session: SpatialSkeletonEditSession,
  segmentId: bigint,
  nodeId: bigint,
) {
  const preview = new SpatialSkeletonEditPreview(
    new SpatialSkeletonSessionPreviewTarget(session.store, session.display),
  );
  const segment = preview.getOrCreateSegmentHandle(segmentId);
  const node = preview.getOrCreateNodeHandle(nodeId);
  preview.applyAuthoritativeRead(
    [{ segmentId, snapshot: session.store.getSnapshot(segmentId) }],
    {
      expectedGenerations: new Map([
        [segmentId, session.store.getSegmentGeneration(segmentId)],
      ]),
    },
  );
  preview.preparePreview(1, { delta: { kind: "delete", segment, node } });
  preview.stagePreview(1);
}

function getExcludedSegmentIds(overlaySegments: SkeletonOverlaySegments) {
  overlaySegments.updateBrowseExcludedSegments();
  return [...overlaySegments.browseExcludedSegments].sort(bigintCompare);
}

describe("SkeletonOverlaySegments", () => {
  it("keeps the 24 most recently edited skeletons drawn from full data, dropping the least recently edited", () => {
    const { overlaySegments } = makeOverlaySegments();
    for (let segmentId = 1n; segmentId <= 24n; ++segmentId) {
      overlaySegments.retain(segmentId);
    }
    overlaySegments.retain(1n);

    overlaySegments.retain(25n);

    const retained = overlaySegments.getRetainedSegmentIds();
    expect(retained).toHaveLength(24);
    expect(retained).toContain(1n);
    expect(retained).not.toContain(2n);
    expect(retained).toContain(25n);
  });

  it("a skeleton keeps its overlay when the server assigns its real ID", () => {
    const { overlaySegments } = makeOverlaySegments();
    overlaySegments.retain(5n);

    overlaySegments.remap(new Map([[5n, 9n]]));

    expect(overlaySegments.getRetainedSegmentIds()).toEqual([9n]);
    expect(getExcludedSegmentIds(overlaySegments)).toEqual([9n]);
  });

  it("two provisional skeletons that become one keep the newer edit's place in the pool", () => {
    const { overlaySegments } = makeOverlaySegments();
    overlaySegments.retain(1n);
    overlaySegments.retain(100n);
    overlaySegments.retain(2n);
    overlaySegments.remap(
      new Map([
        [1n, 50n],
        [2n, 50n],
      ]),
    );

    // Two skeletons and 23 more edits overflow the pool of 24 by one.
    for (let segmentId = 200n; segmentId < 223n; ++segmentId) {
      overlaySegments.retain(segmentId);
    }

    const retained = overlaySegments.getRetainedSegmentIds();
    expect(retained).toContain(50n);
    expect(retained).not.toContain(100n);
  });

  it("hides the browse copy of a skeleton that a pending edit removed", () => {
    const { overlaySegments, session, drawFrame } = makeOverlaySegments({
      visible: [23n],
    });
    session.store.replaceSegmentNodes([[23n, [makeNode(1n, 23n)]]]);

    deleteOnlyNode(session, 23n, 1n);

    expect(getExcludedSegmentIds(overlaySegments)).toEqual([23n]);
    expect(drawFrame().has(23n)).toBe(false);
  });

  it("hides the browse copy of a skeleton while its node is dragged, and shows it again on release", () => {
    const { overlaySegments } = makeOverlaySegments();

    const release = overlaySegments.beginTemporaryBrowseExclusion(7n);
    expect(getExcludedSegmentIds(overlaySegments)).toEqual([7n]);

    release();
    expect(getExcludedSegmentIds(overlaySegments)).toEqual([]);
    expect(overlaySegments.getRetainedSegmentIds()).toEqual([]);
  });

  it("hides the browse copy of a visible skeleton only once its full data is ready to draw", () => {
    const { overlaySegments, state } = makeOverlaySegments({ visible: [7n] });
    expect(getExcludedSegmentIds(overlaySegments)).toEqual([]);

    state.replaceSegmentNodes([[7n, [makeNode(1n, 7n)]]]);

    expect(getExcludedSegmentIds(overlaySegments)).toEqual([7n]);
  });

  it("rebuilds the geometry of only the skeleton whose nodes changed", () => {
    const { state, drawFrame } = makeOverlaySegments({
      visible: [11n, 17n],
    });
    state.replaceSegmentNodes([
      [11n, [makeNode(1n, 11n)]],
      [17n, [makeNode(2n, 17n)]],
    ]);
    const before = new Map(drawFrame());

    state.replaceSegmentNodes([[17n, [makeNode(3n, 17n)]]]);
    const after = drawFrame();

    expect(after.get(11n)).toBe(before.get(11n));
    expect(after.get(17n)).not.toBe(before.get(17n));
    expect([...after.get(17n)!.nodeIds]).toEqual([3n]);
  });

  it("draws a dragged node where it is dragged, and only its skeleton is redrawn", () => {
    const { session, state, drawFrame } = makeOverlaySegments({
      visible: [11n, 17n],
    });
    state.replaceSegmentNodes([
      [11n, [makeNode(1n, 11n)]],
      [17n, [makeNode(2n, 17n)]],
    ]);
    const before = new Map(drawFrame());

    session.editTool.setDraggedPosition(2n, [5, 6, 7]);
    const during = new Map(drawFrame());
    session.editTool.clearDraggedNode();
    const after = drawFrame();

    expect(during.get(11n)).toBe(before.get(11n));
    expect([...during.get(17n)!.positions]).toEqual([5, 6, 7]);
    expect(after.get(17n)).toBe(before.get(17n));
  });

  it("keeps a skeleton's last geometry while its refreshed nodes load", () => {
    const { skeletonLayer, requestedSegmentIds } = makeLoadingSkeletonLayer();
    const { state, drawFrame } = makeOverlaySegments({
      visible: [11n],
      skeletonLayer,
    });
    state.replaceSegmentNodes([[11n, [makeNode(1n, 11n)]]]);
    const drawn = drawFrame().get(11n);

    state.replaceSegmentNodes([[11n, undefined]]);

    expect(drawFrame().get(11n)).toBe(drawn);
    expect(requestedSegmentIds).toEqual([11n]);
  });

  it("asks again for a skeleton that failed to load only once it is shown again", async () => {
    const requestedSegmentIds: bigint[] = [];
    const skeletonLayer = {
      fragmentSource: {
        async getSkeletonManifest(segmentId: bigint) {
          requestedSegmentIds.push(segmentId);
          throw new Error("403 Forbidden");
        },
      },
    } as unknown as SpatiallyIndexedSkeletonLayer;
    const { visibleSegments, drawFrame } = makeOverlaySegments({
      visible: [11n],
      skeletonLayer,
    });

    for (let frame = 0; frame < 5; ++frame) {
      drawFrame();
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    expect(requestedSegmentIds).toEqual([11n]);

    visibleSegments.delete(11n);
    drawFrame();
    visibleSegments.add(11n);
    drawFrame();
    expect(requestedSegmentIds).toEqual([11n, 11n]);
  });

  it("forgets edited skeletons and their drawn geometry when the source changes", () => {
    const { overlaySegments, state, drawFrame } = makeOverlaySegments({
      visible: [11n],
    });
    overlaySegments.retain(5n);
    state.replaceSegmentNodes([[11n, [makeNode(1n, 11n)]]]);
    drawFrame();

    overlaySegments.clear();
    state.replaceSegmentNodes([[11n, undefined]]);

    expect(overlaySegments.getRetainedSegmentIds()).toEqual([]);
    expect(drawFrame().has(11n)).toBe(false);
  });

  it("drops the geometry of a skeleton that is no longer shown or edited", () => {
    const { state, visibleSegments, drawFrame } = makeOverlaySegments({
      visible: [11n],
    });
    state.replaceSegmentNodes([[11n, [makeNode(1n, 11n)]]]);
    expect(drawFrame().has(11n)).toBe(true);

    visibleSegments.delete(11n);

    expect(drawFrame().has(11n)).toBe(false);
  });
});
