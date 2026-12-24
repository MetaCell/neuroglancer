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

import { SkeletonEdgeDirection, type SkeletonNode } from "#src/skeleton/api.js";
import { SpatialSkeletonMergeTargetPrefetch } from "#src/skeleton/edit/merge_target_prefetch.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";

function makeSkeletonNode(segmentId: bigint, nodeId: bigint): SkeletonNode {
  return { nodeId, segmentId, position: [Number(nodeId), 0, 0] };
}

function makeSkeletonLayer() {
  const reads = new Map<
    bigint,
    {
      readonly deferred: PromiseWithResolvers<SkeletonNode[]>;
      readonly signal: AbortSignal;
    }
  >();
  const getSkeleton = vi.fn((segmentId: bigint, signal: AbortSignal) => {
    const deferred = Promise.withResolvers<SkeletonNode[]>();
    signal.addEventListener("abort", () => deferred.reject(signal.reason), {
      once: true,
    });
    reads.set(segmentId, { deferred, signal });
    return deferred.promise;
  });
  const skeletonLayer = {
    fragmentSource: {
      edgeDirection: SkeletonEdgeDirection.CHILD_TO_PARENT,
      getSkeletonManifest: async () => ({ fragmentKeys: ["skeleton"] }),
      getSkeletonFragment: async (
        segmentId: bigint,
        _fragmentKey: string,
        signal: AbortSignal,
      ) => ({ nodes: await getSkeleton(segmentId, signal), edges: [] }),
    },
  } as any;
  return { skeletonLayer, getSkeleton, reads };
}

function flushPromises() {
  return new Promise((resolve) => setTimeout(resolve));
}

describe("merge target prefetch", () => {
  it("keeps a target that is already loaded through an eviction in the same frame", () => {
    const store = new CompleteSkeletonStore();
    const { skeletonLayer, getSkeleton } = makeSkeletonLayer();
    const prefetch = new SpatialSkeletonMergeTargetPrefetch(store);
    store.replaceSegmentNodes([[7n, [makeSkeletonNode(7n, 70n)]]]);

    prefetch.setTarget(skeletonLayer, 7n);
    store.evictInactive([]);

    expect(store.getSegmentNodes(7n)).toBeDefined();
    expect(getSkeleton).not.toHaveBeenCalled();
  });

  it("lets a cleared target be evicted", () => {
    const store = new CompleteSkeletonStore();
    const { skeletonLayer } = makeSkeletonLayer();
    const prefetch = new SpatialSkeletonMergeTargetPrefetch(store);
    store.replaceSegmentNodes([[7n, [makeSkeletonNode(7n, 70n)]]]);
    prefetch.setTarget(skeletonLayer, 7n);

    prefetch.clear();
    store.evictInactive([]);

    expect(store.getSegmentNodes(7n)).toBeUndefined();
  });

  it("keeps a downloaded target while other skeletons are evicted", async () => {
    const store = new CompleteSkeletonStore();
    const { skeletonLayer, reads } = makeSkeletonLayer();
    const prefetch = new SpatialSkeletonMergeTargetPrefetch(store);

    prefetch.setTarget(skeletonLayer, 7n);
    await flushPromises();
    reads.get(7n)!.deferred.resolve([makeSkeletonNode(7n, 70n)]);
    await flushPromises();
    store.evictInactive([]);

    expect(store.getSegmentNodes(7n)).toBeDefined();
  });

  it("keeps the target after an edit changes it while hovered, without a second download", async () => {
    const store = new CompleteSkeletonStore();
    const { skeletonLayer, getSkeleton, reads } = makeSkeletonLayer();
    const prefetch = new SpatialSkeletonMergeTargetPrefetch(store);

    prefetch.setTarget(skeletonLayer, 7n);
    await flushPromises();
    reads.get(7n)!.deferred.resolve([makeSkeletonNode(7n, 70n)]);
    await flushPromises();
    store.replaceSegmentNodes([[7n, [makeSkeletonNode(7n, 71n)]]]);
    prefetch.setTarget(skeletonLayer, 7n);
    store.evictInactive([]);

    expect(store.getSegmentNodes(7n)?.map((node) => node.nodeId)).toEqual([
      71n,
    ]);
    expect(getSkeleton).toHaveBeenCalledTimes(1);
  });

  it("stops downloading the previous target when the pointer moves to another skeleton", async () => {
    const store = new CompleteSkeletonStore();
    const { skeletonLayer, reads } = makeSkeletonLayer();
    const prefetch = new SpatialSkeletonMergeTargetPrefetch(store);

    prefetch.setTarget(skeletonLayer, 7n);
    await flushPromises();
    expect(reads.get(7n)?.signal.aborted).toBe(false);
    prefetch.setTarget(skeletonLayer, 8n);
    await flushPromises();

    expect(reads.get(7n)!.signal.aborted).toBe(true);
    expect(reads.get(8n)!.signal.aborted).toBe(false);
  });

  it("keeps a download the display also awaits when the target changes", async () => {
    const store = new CompleteSkeletonStore();
    const { skeletonLayer, reads } = makeSkeletonLayer();
    const prefetch = new SpatialSkeletonMergeTargetPrefetch(store);

    void store.fetchSegmentNodes(skeletonLayer, 7n).catch(() => undefined);
    prefetch.setTarget(skeletonLayer, 7n);
    prefetch.setTarget(skeletonLayer, 8n);
    await flushPromises();

    expect(reads.get(7n)!.signal.aborted).toBe(false);
  });

  it("does not retry a failed download while the pointer stays on that skeleton", async () => {
    const store = new CompleteSkeletonStore();
    const { skeletonLayer, getSkeleton, reads } = makeSkeletonLayer();
    const prefetch = new SpatialSkeletonMergeTargetPrefetch(store);

    prefetch.setTarget(skeletonLayer, 7n);
    await flushPromises();
    reads.get(7n)!.deferred.reject(new Error("network"));
    await flushPromises();
    prefetch.setTarget(skeletonLayer, 7n);

    expect(getSkeleton).toHaveBeenCalledTimes(1);
  });
});
