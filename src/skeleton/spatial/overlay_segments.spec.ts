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
import { SkeletonEdgeDirection } from "#src/skeleton/api.js";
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
    inspected?: bigint;
    skeletonLayer?: SpatiallyIndexedSkeletonLayer;
    nodeLimit?: number;
  } = {},
) {
  const state = new CompleteSkeletonStore();
  const visibleSegments = new Uint64Set();
  visibleSegments.add([...(options.visible ?? [])]);
  const inspectedSegmentId = new WatchableValue(options.inspected);
  const overlaySegments = new SkeletonOverlaySegments({
    segmentationGroupState: new WatchableValue({
      visibleSegments,
      temporaryVisibleSegments: new Uint64Set(),
      useTemporaryVisibleSegments: new WatchableValue(false),
    } as unknown as VisibleSegmentsState),
    inspectedSegmentId,
    skeletonStore: state,
    nodeLimit: options.nodeLimit ?? 100,
  });
  const skeletonLayer =
    options.skeletonLayer ?? ({} as SpatiallyIndexedSkeletonLayer);
  let frameNumber = 0;
  const drawFrame = () =>
    overlaySegments.updateGeometries(skeletonLayer, ++frameNumber);
  return {
    overlaySegments,
    state,
    visibleSegments,
    inspectedSegmentId,
    drawFrame,
  };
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

function makeSkeletonLayerWithNodes(nodesPerSkeleton: number) {
  return {
    fragmentSource: {
      edgeDirection: SkeletonEdgeDirection.CHILD_TO_PARENT,
      async getSkeletonManifest() {
        return { fragmentKeys: ["skeleton"] };
      },
      async getSkeletonFragment(segmentId: bigint) {
        const nodes = Array.from({ length: nodesPerSkeleton }, (_, index) =>
          makeNode(segmentId * 1000n + BigInt(index + 1), segmentId),
        );
        return { nodes, edges: [] };
      },
    },
  } as unknown as SpatiallyIndexedSkeletonLayer;
}

async function drawUntilLoaded(drawFrame: () => unknown) {
  for (let frame = 0; frame < 10; ++frame) {
    drawFrame();
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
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

  it("frees a skeleton that is no longer shown, but keeps the inspected one", () => {
    const { state, visibleSegments, drawFrame } = makeOverlaySegments({
      visible: [11n, 17n],
      inspected: 17n,
    });
    state.replaceSegmentNodes([
      [11n, [makeNode(1n, 11n)]],
      [17n, [makeNode(2n, 17n)]],
    ]);

    visibleSegments.clear();
    drawFrame();

    expect(state.getSegmentNodes(11n)).toBeUndefined();
    expect(state.getSegmentNodes(17n)).toHaveLength(1);
  });

  it("stops at the node limit, names the skeletons left out, and loads one when another is hidden", async () => {
    const { overlaySegments, visibleSegments, drawFrame } = makeOverlaySegments(
      {
        visible: Array.from({ length: 20 }, (_, index) => BigInt(index + 1)),
        skeletonLayer: makeSkeletonLayerWithNodes(10),
        nodeLimit: 100,
      },
    );

    await drawUntilLoaded(drawFrame);
    const loaded = [...drawFrame().keys()];
    expect(loaded).toHaveLength(10);
    const leftOut = overlaySegments.segmentsOverNodeLimit.value;
    expect(leftOut).toHaveLength(10);
    expect(getExcludedSegmentIds(overlaySegments)).toEqual(
      loaded.sort(bigintCompare),
    );

    visibleSegments.delete(loaded[0]);
    await drawUntilLoaded(drawFrame);

    expect(drawFrame().size).toBe(10);
    expect(overlaySegments.segmentsOverNodeLimit.value).toHaveLength(9);
  });

  it("cancels a download that is still running when the node limit is reached", async () => {
    const requestedSegmentIds: bigint[] = [];
    const loading = makeSkeletonLayerWithNodes(10).fragmentSource;
    const skeletonLayer = {
      fragmentSource: {
        ...loading,
        getSkeletonManifest(segmentId: bigint, signal: AbortSignal) {
          requestedSegmentIds.push(segmentId);
          return segmentId === 1n
            ? loading.getSkeletonManifest(segmentId, signal)
            : new Promise(() => {});
        },
      },
    } as unknown as SpatiallyIndexedSkeletonLayer;
    const { overlaySegments, drawFrame } = makeOverlaySegments({
      visible: [1n, 2n],
      skeletonLayer,
      nodeLimit: 10,
    });

    await drawUntilLoaded(drawFrame);

    expect([...drawFrame().keys()]).toEqual([1n]);
    expect(overlaySegments.segmentsOverNodeLimit.value).toEqual([2n]);
    expect(requestedSegmentIds).toEqual([1n, 2n]);
  });

  it("loads an inspected skeleton at the node limit in place of the least recently used one", async () => {
    const { overlaySegments, inspectedSegmentId, drawFrame } =
      makeOverlaySegments({
        visible: [1n, 2n, 3n, 4n],
        skeletonLayer: makeSkeletonLayerWithNodes(10),
        nodeLimit: 20,
      });
    await drawUntilLoaded(drawFrame);
    const [leastRecent, mostRecent] = [...drawFrame().keys()];
    const [inspected, other] = overlaySegments.segmentsOverNodeLimit.value;

    inspectedSegmentId.value = inspected;
    await drawUntilLoaded(drawFrame);

    expect(new Set(drawFrame().keys())).toEqual(
      new Set([mostRecent, inspected]),
    );
    expect(new Set(overlaySegments.segmentsOverNodeLimit.value)).toEqual(
      new Set([leastRecent, other]),
    );
  });

  it("loads an inspected skeleton that is larger than the node limit", async () => {
    const { overlaySegments, drawFrame } = makeOverlaySegments({
      visible: [1n],
      inspected: 1n,
      skeletonLayer: makeSkeletonLayerWithNodes(30),
      nodeLimit: 20,
    });

    await drawUntilLoaded(drawFrame);

    expect(drawFrame().has(1n)).toBe(true);
    expect(overlaySegments.segmentsOverNodeLimit.value).toEqual([]);
  });
});
