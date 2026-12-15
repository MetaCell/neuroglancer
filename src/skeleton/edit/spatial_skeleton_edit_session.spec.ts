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

import {
  SkeletonEdgeDirection,
  type SkeletonEdge,
  type SkeletonFragment,
  type SkeletonFragmentNode,
  type SkeletonNode,
} from "#src/skeleton/api.js";
import { SpatialSkeletonEditSession } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";

function makeWholeSkeletonReads(
  getSkeleton: (
    skeletonId: bigint,
    options: { signal: AbortSignal },
  ) => unknown,
) {
  return {
    edgeDirection: SkeletonEdgeDirection.CHILD_TO_PARENT,
    getSkeletonManifest: async () => ({ fragmentKeys: ["skeleton"] }),
    getSkeletonFragment: async (
      skeletonId: bigint,
      _fragmentKey: string,
      signal: AbortSignal,
    ) => {
      const skeletonNodes = (await getSkeleton(skeletonId, {
        signal,
      })) as SkeletonNode[];
      return {
        nodes: skeletonNodes.map(({ parentNodeId: _, ...node }) => node),
        edges: skeletonNodes.flatMap(({ nodeId, parentNodeId }) =>
          parentNodeId === undefined
            ? []
            : [{ firstNodeId: nodeId, secondNodeId: parentNodeId }],
        ),
      };
    },
  };
}

function getCachedSegmentGenerations(
  state: SpatialSkeletonEditSession,
  segmentIds: Iterable<bigint>,
) {
  return new Map(
    [...segmentIds].map((segmentId) => [
      segmentId,
      state.getCachedSegmentRevision(segmentId),
    ]),
  );
}

async function flushMicrotasks() {
  for (let index = 0; index < 10; ++index) await Promise.resolve();
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function makeFragmentNode(nodeId: bigint): SkeletonFragmentNode {
  return { nodeId, segmentId: 7n, position: new Float32Array([0, 0, 0]) };
}

function makeEdge(firstNodeId: bigint, secondNodeId: bigint): SkeletonEdge {
  return { firstNodeId, secondNodeId };
}

function makeFragmentedSkeletonLayer(
  fragments: Record<string, SkeletonFragment | Error>,
  options: {
    edgeDirection?: SkeletonEdgeDirection;
    manifestReady?: Promise<void>;
  } = {},
) {
  const {
    edgeDirection = SkeletonEdgeDirection.CHILD_TO_PARENT,
    manifestReady = Promise.resolve(),
  } = options;
  const requestedFragmentKeys: string[] = [];
  const layer = {
    fragmentSource: {
      edgeDirection,
      async getSkeletonManifest() {
        await manifestReady;
        return { fragmentKeys: Object.keys(fragments) };
      },
      async getSkeletonFragment(_skeletonId: bigint, fragmentKey: string) {
        requestedFragmentKeys.push(fragmentKey);
        const fragment = fragments[fragmentKey];
        if (fragment instanceof Error) throw fragment;
        return fragment;
      },
    },
  } as any;
  return { layer, requestedFragmentKeys };
}

function makeLimiterTestLayer(itemLimit?: number) {
  const resolvers: Array<
    (
      value: Array<{
        nodeId: bigint;
        parentNodeId?: bigint;
        position: Float32Array;
        segmentId: bigint;
      }>,
    ) => void
  > = [];
  const getSkeleton = vi.fn(
    (_segmentId: bigint, options?: { signal?: AbortSignal }) =>
      new Promise<
        Array<{
          nodeId: bigint;
          parentNodeId?: bigint;
          position: Float32Array;
          segmentId: bigint;
        }>
      >((resolve, reject) => {
        resolvers.push(resolve);
        options?.signal?.addEventListener(
          "abort",
          () => reject(options.signal?.reason),
          { once: true },
        );
      }),
  );
  const skeletonLayer = {
    fragmentSource: {
      ...makeWholeSkeletonReads(getSkeleton),
    },
    ...(itemLimit === undefined
      ? {}
      : {
          chunkManager: {
            chunkQueueManager: {
              capacities: { download: { itemLimit: { value: itemLimit } } },
            },
          },
        }),
  } as any;
  return { skeletonLayer, getSkeleton, resolvers };
}

describe("skeleton edit session", () => {
  describe("cached skeletons", () => {
    it("a split moves nodes to the new skeleton in one notification, and the caller's arrays cannot change the cache later", () => {
      const state = new SpatialSkeletonEditSession();
      const originalNodes = [
        {
          nodeId: 1n,
          segmentId: 11n,
          position: new Float32Array([1, 1, 1]),
          parentNodeId: undefined,
        },
        {
          nodeId: 2n,
          segmentId: 11n,
          position: new Float32Array([2, 2, 2]),
          parentNodeId: 1n,
        },
        {
          nodeId: 3n,
          segmentId: 11n,
          position: new Float32Array([3, 3, 3]),
          parentNodeId: 2n,
        },
      ];
      state.replaceCachedSegmentSnapshots([[11n, originalNodes] as const], {
        notify: false,
      });

      // Replacement clones keep the caller's immutable input independent.
      (state.getCachedNode(2n)!.position as Float32Array)[0] = 99;
      expect(originalNodes[1].position).toEqual(new Float32Array([2, 2, 2]));

      const splitRoot = {
        ...state.getCachedNode(2n)!,
        segmentId: 999n,
        position: new Float32Array([2, 2, 2]),
        parentNodeId: undefined,
      };
      const notificationSnapshots: unknown[] = [];
      state.nodeDataVersion.changed.add(() => {
        notificationSnapshots.push({
          originalNodeIds: state
            .getCachedSegmentNodes(11n)
            ?.map((node) => node.nodeId),
          splitNodeIds: state
            .getCachedSegmentNodes(17n)
            ?.map((node) => node.nodeId),
          splitRootSegmentId: state.getCachedNode(2n)?.segmentId,
        });
      });

      expect(
        state.replaceCachedSegmentSnapshots([
          [11n, [state.getCachedNode(1n)!]] as const,
          [
            17n,
            [
              splitRoot,
              {
                ...state.getCachedNode(3n)!,
                segmentId: 999n,
              },
            ],
          ] as const,
        ]),
      ).toBe(true);

      expect(notificationSnapshots).toEqual([
        {
          originalNodeIds: [1n],
          splitNodeIds: [2n, 3n],
          splitRootSegmentId: 17n,
        },
      ]);
      expect(state.getCachedNode(3n)).toBe(
        state.getCachedSegmentNodes(17n)?.[1],
      );
      expect(state.getCachedNode(2n)?.segmentId).toBe(17n);

      // Replacement inputs are cloned and cannot mutate the live cache later.
      splitRoot.position[0] = 123;
      expect(state.getCachedNode(2n)?.position).toEqual(
        new Float32Array([2, 2, 2]),
      );

      expect(
        state.replaceCachedSegmentSnapshots([
          [11n, originalNodes] as const,
          [17n, undefined] as const,
        ]),
      ).toBe(true);
      expect(state.getCachedSegmentNodes(17n)).toBeUndefined();
      expect(state.getCachedNode(2n)?.segmentId).toBe(11n);
      expect(state.getCachedNode(2n)?.position).toEqual(
        new Float32Array([2, 2, 2]),
      );
    });

    it("a skeleton known to have no nodes differs from one that is not loaded", () => {
      const state = new SpatialSkeletonEditSession();

      expect(state.getCachedSegmentNodes(21n)).toBeUndefined();
      expect(
        state.replaceCachedSegmentSnapshots([[21n, []] as const], {
          notify: false,
        }),
      ).toBe(true);
      expect(state.getCachedSegmentNodes(21n)).toEqual([]);

      expect(
        state.replaceCachedSegmentSnapshots([[21n, undefined]], {
          notify: false,
        }),
      ).toBe(true);
      expect(state.getCachedSegmentNodes(21n)).toBeUndefined();
      expect(
        state.replaceCachedSegmentSnapshots([[21n, undefined]], {
          notify: false,
        }),
      ).toBe(false);
    });

    it("replacing one skeleton does not walk the nodes of other cached skeletons", () => {
      const state = new SpatialSkeletonEditSession();
      state.replaceCachedSegmentSnapshots(
        [
          [
            11n,
            [
              {
                nodeId: 1n,
                segmentId: 11n,
                position: new Float32Array([1, 1, 1]),
              },
            ],
          ] as const,
          [
            13n,
            [
              {
                nodeId: 2n,
                segmentId: 13n,
                position: new Float32Array([2, 2, 2]),
              },
              {
                nodeId: 3n,
                segmentId: 13n,
                position: new Float32Array([3, 3, 3]),
                parentNodeId: 2n,
              },
            ],
          ] as const,
        ],
        { notify: false },
      );
      const unaffectedNodes = state.getCachedSegmentNodes(13n)!;
      const unaffectedNode = state.getCachedNode(2n);
      const iterateUnaffected = vi.fn((): IterableIterator<SkeletonNode> => {
        throw new Error("unaffected segment was iterated");
      });
      Object.defineProperty(unaffectedNodes, Symbol.iterator, {
        configurable: true,
        value: iterateUnaffected,
      });

      expect(
        state.replaceCachedSegmentSnapshots([
          [
            11n,
            [
              {
                nodeId: 1n,
                segmentId: 11n,
                position: new Float32Array([4, 5, 6]),
              },
            ],
          ],
        ]),
      ).toBe(true);

      expect(iterateUnaffected).not.toHaveBeenCalled();
      expect(state.getCachedNode(2n)).toBe(unaffectedNode);
      expect(state.getCachedNode(3n)?.segmentId).toBe(13n);
      expect(state.getCachedNode(1n)?.position).toEqual(
        new Float32Array([4, 5, 6]),
      );
    });

    it("a cache replacement based on an outdated skeleton is refused", () => {
      const state = new SpatialSkeletonEditSession();
      state.replaceCachedSegmentSnapshots(
        [
          [
            11n,
            [
              {
                nodeId: 5n,
                segmentId: 11n,
                position: new Float32Array([1, 2, 3]),
              },
            ],
          ] as const,
        ],
        { notify: false },
      );
      const expectedGenerations = getCachedSegmentGenerations(state, [11n]);
      expect(
        state.replaceCachedSegmentSnapshots([
          [
            11n,
            [
              {
                nodeId: 5n,
                segmentId: 11n,
                position: new Float32Array([4, 5, 6]),
              },
            ],
          ],
        ]),
      ).toBe(true);
      const previewRevision = state.getCachedSegmentRevision(11n);

      expect(
        state.replaceCachedSegmentSnapshots(
          [
            [
              11n,
              [
                {
                  nodeId: 5n,
                  segmentId: 11n,
                  position: new Float32Array([7, 8, 9]),
                },
              ],
            ] as const,
          ],
          { expectedGenerations },
        ),
      ).toBe(false);
      expect(state.getCachedNode(5n)?.position).toEqual(
        new Float32Array([4, 5, 6]),
      );
      expect(state.getCachedSegmentRevision(11n)).toBe(previewRevision);
    });

    it("a source reset forgets loaded skeletons", () => {
      const state = new SpatialSkeletonEditSession();
      state.replaceCachedSegmentSnapshots(
        [
          [
            11n,
            [
              {
                nodeId: 5n,
                segmentId: 11n,
                position: new Float32Array([1, 2, 3]),
              },
            ],
          ],
        ],
        { notify: false },
      );
      const nodeDataVersion = state.nodeDataVersion.value;

      expect(state.clearRuntimeState()).toBe(true);
      expect(state.getCachedSegmentNodes(11n)).toBeUndefined();
      expect(state.getCachedNode(5n)).toBeUndefined();
      expect(state.nodeDataVersion.value).toBe(nodeDataVersion + 1);
    });
  });

  describe("skeleton downloads", () => {
    it("evicting a skeleton cancels its pending download, and a late answer is not cached", async () => {
      const state = new SpatialSkeletonEditSession();
      let receivedSignal: AbortSignal | undefined;
      let resolveFetch: ((nodes: SkeletonNode[]) => void) | undefined;
      const getSkeleton = vi.fn(
        (_segmentId: bigint, options?: { signal?: AbortSignal }) =>
          new Promise<SkeletonNode[]>((resolve) => {
            receivedSignal = options?.signal;
            resolveFetch = resolve;
          }),
      );
      const pending = state
        .getFullSegmentNodes(
          {
            fragmentSource: {
              ...makeWholeSkeletonReads(getSkeleton),
            },
          } as any,
          11n,
        )
        .catch((error) => error);
      await flushMicrotasks();

      expect(receivedSignal?.aborted).toBe(false);
      expect(state.evictInactiveSegmentNodes([])).toBe(false);
      expect(receivedSignal?.aborted).toBe(true);
      resolveFetch?.([
        {
          nodeId: 5n,
          segmentId: 11n,
          position: new Float32Array([1, 2, 3]),
        },
      ]);
      await expect(pending).resolves.toMatchObject({ name: "AbortError" });
      await flushMicrotasks();
      expect(state.getCachedSegmentNodes(11n)).toBeUndefined();
      expect(state.getCachedNode(5n)).toBeUndefined();
    });

    it.each([
      [
        "an error",
        {
          failFirstRequest: () =>
            Promise.reject(new Error("temporary read failure")),
          expectedError: { message: "temporary read failure" },
        },
      ],
      [
        "a timeout",
        {
          failFirstRequest: () => new Promise<never>(() => {}),
          expectedError: { name: "TimeoutError" },
        },
      ],
    ])(
      "a failed skeleton download can be retried: after %s",
      async (_failure, { failFirstRequest, expectedError }) => {
        vi.useFakeTimers();
        try {
          const state = new SpatialSkeletonEditSession();
          const getSkeleton = vi.fn((_segmentId: bigint) =>
            getSkeleton.mock.calls.length === 1
              ? failFirstRequest()
              : Promise.resolve([]),
          );
          const skeletonLayer = {
            fragmentSource: {
              ...makeWholeSkeletonReads(getSkeleton),
            },
          } as any;
          const failed = state
            .getFullSegmentNodes(skeletonLayer, 11n)
            .catch((error: unknown) => error);

          await vi.advanceTimersByTimeAsync(120_000);
          await expect(failed).resolves.toMatchObject(expectedError);
          expect(getSkeleton).toHaveBeenCalledTimes(1);

          await expect(
            state.getFullSegmentNodes(skeletonLayer, 11n),
          ).resolves.toEqual([]);
          expect(getSkeleton).toHaveBeenCalledTimes(2);
        } finally {
          vi.useRealTimers();
        }
      },
    );

    it("a source reset cancels pending skeleton downloads", async () => {
      const state = new SpatialSkeletonEditSession();
      let receivedSignal: AbortSignal | undefined;
      const getSkeleton = vi.fn(
        (_segmentId: bigint, options?: { signal?: AbortSignal }) =>
          new Promise<never>((_resolve, reject) => {
            receivedSignal = options?.signal;
            options?.signal?.addEventListener(
              "abort",
              () => reject(options.signal?.reason),
              { once: true },
            );
          }),
      );

      const pending = state.getFullSegmentNodes(
        {
          fragmentSource: {
            ...makeWholeSkeletonReads(getSkeleton),
          },
        } as any,
        11n,
      );
      await flushMicrotasks();

      expect(receivedSignal?.aborted).toBe(false);
      expect(state.clearRuntimeState()).toBe(true);
      expect(receivedSignal?.aborted).toBe(true);
      await expect(pending).rejects.toMatchObject({ name: "AbortError" });
      expect(state.getCachedSegmentNodes(11n)).toBeUndefined();
      expect(state.getCachedNode(11n)).toBeUndefined();
    });

    it("replacing a skeleton cancels its pending download and notifies once", async () => {
      const state = new SpatialSkeletonEditSession();
      let receivedSignal: AbortSignal | undefined;
      const getSkeleton = vi.fn(
        (_segmentId: bigint, options?: { signal?: AbortSignal }) =>
          new Promise<never>((_resolve, reject) => {
            receivedSignal = options?.signal;
            options?.signal?.addEventListener(
              "abort",
              () => reject(options.signal?.reason),
              { once: true },
            );
          }),
      );
      const pending = state.getFullSegmentNodes(
        {
          fragmentSource: {
            ...makeWholeSkeletonReads(getSkeleton),
          },
        } as any,
        11n,
      );
      let notifications = 0;
      state.nodeDataVersion.changed.add(() => {
        notifications += 1;
      });
      await flushMicrotasks();

      expect(receivedSignal?.aborted).toBe(false);
      expect(
        state.replaceCachedSegmentSnapshots([
          [
            11n,
            [
              {
                nodeId: 5n,
                segmentId: 11n,
                position: new Float32Array([1, 2, 3]),
              },
            ],
          ] as const,
        ]),
      ).toBe(true);

      expect(receivedSignal?.aborted).toBe(true);
      await expect(pending).rejects.toMatchObject({ name: "AbortError" });
      expect(
        state.getCachedSegmentNodes(11n)?.map((node) => node.nodeId),
      ).toEqual([5n]);
      expect(state.getCachedNode(5n)).toBe(
        state.getCachedSegmentNodes(11n)?.[0],
      );
      expect(notifications).toBe(1);
    });

    it("a finished download caches the skeleton's nodes and notifies once", async () => {
      const state = new SpatialSkeletonEditSession();
      const getSkeleton = vi.fn(async () => [
        {
          nodeId: 5n,
          parentNodeId: undefined,
          position: new Float32Array([1, 2, 3]),
          segmentId: 11n,
        },
      ]);
      const skeletonLayer = {
        fragmentSource: {
          ...makeWholeSkeletonReads(getSkeleton),
        },
      } as any;
      let notifications = 0;
      state.nodeDataVersion.changed.add(() => {
        notifications += 1;
      });

      await expect(
        state.getFullSegmentNodes(skeletonLayer, 11n),
      ).resolves.toEqual([
        {
          nodeId: 5n,
          segmentId: 11n,
          position: new Float32Array([1, 2, 3]),
          parentNodeId: undefined,
          description: undefined,
        },
      ]);

      expect(notifications).toBe(1);
      expect(state.getCachedNode(5n)).toEqual({
        nodeId: 5n,
        segmentId: 11n,
        position: new Float32Array([1, 2, 3]),
        parentNodeId: undefined,
        description: undefined,
      });
    });

    it.each([
      [2, "when the download limit is 2", 2],
      [8, "without a chunk manager", undefined],
    ])(
      "runs at most %i skeleton downloads at once %s",
      async (limit, _condition, itemLimit) => {
        const state = new SpatialSkeletonEditSession();
        const { skeletonLayer, getSkeleton, resolvers } =
          makeLimiterTestLayer(itemLimit);

        const pending = Array.from({ length: limit + 2 }, (_, index) =>
          state.getFullSegmentNodes(skeletonLayer, BigInt(index + 1)),
        );
        await flushMicrotasks();

        expect(getSkeleton).toHaveBeenCalledTimes(limit);
        resolvers[0]([]);
        await pending[0];
        expect(getSkeleton).toHaveBeenCalledTimes(limit + 1);
      },
    );

    it("a download that never answers fails after two minutes, is cancelled, and lets the next download start", async () => {
      vi.useFakeTimers();
      try {
        const state = new SpatialSkeletonEditSession();
        let timedOutSignal: AbortSignal | undefined;
        const getSkeleton = vi.fn(
          (segmentId: bigint, options: { signal: AbortSignal }) => {
            if (segmentId !== 11n) return Promise.resolve([]);
            timedOutSignal = options.signal;
            return new Promise<never>(() => {});
          },
        );
        const skeletonLayer = {
          fragmentSource: {
            ...makeWholeSkeletonReads(getSkeleton),
          },
          chunkManager: {
            chunkQueueManager: {
              capacities: { download: { itemLimit: { value: 1 } } },
            },
          },
        } as any;
        const firstOutcome = state
          .getFullSegmentNodes(skeletonLayer, 11n)
          .catch((error) => error);
        const second = state.getFullSegmentNodes(skeletonLayer, 12n);
        await flushMicrotasks();

        expect(getSkeleton).toHaveBeenCalledTimes(1);
        expect(timedOutSignal?.aborted).toBe(false);
        await vi.advanceTimersByTimeAsync(120_000);
        expect(timedOutSignal?.aborted).toBe(true);
        await expect(firstOutcome).resolves.toMatchObject({
          name: "TimeoutError",
        });
        await expect(second).resolves.toEqual([]);
        expect(getSkeleton).toHaveBeenCalledTimes(2);
      } finally {
        vi.useRealTimers();
      }
    });

    it("a queued download whose skeleton is evicted never starts", async () => {
      const state = new SpatialSkeletonEditSession();
      const { skeletonLayer, getSkeleton, resolvers } = makeLimiterTestLayer(1);

      const first = state.getFullSegmentNodes(skeletonLayer, 11n);
      const queued = state.getFullSegmentNodes(skeletonLayer, 12n);
      await flushMicrotasks();
      expect(getSkeleton).toHaveBeenCalledTimes(1);

      expect(state.evictInactiveSegmentNodes([11n])).toBe(false);
      await expect(queued).rejects.toMatchObject({ name: "AbortError" });

      resolvers[0]([]);
      await first;
      expect(getSkeleton).toHaveBeenCalledTimes(1);
    });

    describe("full skeleton read from a manifest", () => {
      it("returns the nodes of every fragment that the manifest lists", async () => {
        const state = new SpatialSkeletonEditSession();
        const { layer } = makeFragmentedSkeletonLayer({
          "0.0.0": {
            nodes: [makeFragmentNode(1n), makeFragmentNode(2n)],
            edges: [makeEdge(2n, 1n)],
          },
          "0.0.1": { nodes: [makeFragmentNode(3n)], edges: [makeEdge(3n, 2n)] },
        });

        const nodes = await state.getFullSegmentNodes(layer, 7n);

        expect(nodes.map((node) => node.nodeId)).toEqual([1n, 2n, 3n]);
        expect(nodes[2].parentNodeId).toBe(2n);
      });

      it("fails the whole read when one fragment fails", async () => {
        const state = new SpatialSkeletonEditSession();
        const { layer } = makeFragmentedSkeletonLayer({
          "0.0.0": { nodes: [makeFragmentNode(1n)], edges: [] },
          "0.0.1": new Error("fragment missing"),
        });

        await expect(state.getFullSegmentNodes(layer, 7n)).rejects.toThrow(
          "fragment missing",
        );
      });

      it("does not request the next fragment after one fails", async () => {
        const state = new SpatialSkeletonEditSession();
        const { layer, requestedFragmentKeys } = makeFragmentedSkeletonLayer({
          "0.0.0": new Error("fragment missing"),
          "0.0.1": { nodes: [makeFragmentNode(2n)], edges: [] },
        });

        await expect(state.getFullSegmentNodes(layer, 7n)).rejects.toThrow(
          "fragment missing",
        );
        expect(requestedFragmentKeys).toEqual(["0.0.0"]);
      });

      it("requests no fragment once the read is aborted", async () => {
        const state = new SpatialSkeletonEditSession();
        const manifestReady = deferred<void>();
        const { layer, requestedFragmentKeys } = makeFragmentedSkeletonLayer(
          { "0.0.0": { nodes: [makeFragmentNode(1n)], edges: [] } },
          { manifestReady: manifestReady.promise },
        );
        const read = state.getFullSegmentNodes(layer, 7n);
        const aborted = expect(read).rejects.toMatchObject({
          name: "AbortError",
        });
        await flushMicrotasks();

        state.clearRuntimeState();
        manifestReady.resolve();
        await aborted;
        await flushMicrotasks();

        expect(requestedFragmentKeys).toEqual([]);
      });

      it("rejects a skeleton that has one node in two fragments", async () => {
        const state = new SpatialSkeletonEditSession();
        const { layer } = makeFragmentedSkeletonLayer({
          "0.0.0": {
            nodes: [makeFragmentNode(1n), makeFragmentNode(2n)],
            edges: [],
          },
          "0.0.1": {
            nodes: [makeFragmentNode(2n), makeFragmentNode(3n)],
            edges: [],
          },
        });

        await expect(state.getFullSegmentNodes(layer, 7n)).rejects.toThrow(
          "Skeleton 7 has node 2 in more than one fragment.",
        );
      });

      it("joins a node to a parent that another fragment links to it", async () => {
        const state = new SpatialSkeletonEditSession();
        const { layer } = makeFragmentedSkeletonLayer({
          "0.0.0": { nodes: [makeFragmentNode(3n)], edges: [] },
          "0.0.1": {
            nodes: [makeFragmentNode(1n), makeFragmentNode(2n)],
            edges: [makeEdge(2n, 1n), makeEdge(3n, 2n)],
          },
        });

        const nodes = await state.getFullSegmentNodes(layer, 7n);

        expect(nodes.find((node) => node.nodeId === 3n)?.parentNodeId).toBe(2n);
      });

      it("takes the first node of each edge as the parent when the source lists edges parent to child", async () => {
        const state = new SpatialSkeletonEditSession();
        const { layer } = makeFragmentedSkeletonLayer(
          {
            skeleton: {
              nodes: [makeFragmentNode(1n), makeFragmentNode(2n)],
              edges: [makeEdge(1n, 2n)],
            },
          },
          { edgeDirection: SkeletonEdgeDirection.PARENT_TO_CHILD },
        );

        const nodes = await state.getFullSegmentNodes(layer, 7n);

        expect(nodes.map((node) => [node.nodeId, node.parentNodeId])).toEqual([
          [1n, undefined],
          [2n, 1n],
        ]);
      });

      it("rejects a directed skeleton that gives one node two parents", async () => {
        const state = new SpatialSkeletonEditSession();
        const { layer } = makeFragmentedSkeletonLayer({
          "0.0.0": {
            nodes: [makeFragmentNode(1n), makeFragmentNode(2n)],
            edges: [makeEdge(2n, 1n)],
          },
          "0.0.1": { nodes: [makeFragmentNode(3n)], edges: [makeEdge(2n, 3n)] },
        });

        await expect(state.getFullSegmentNodes(layer, 7n)).rejects.toThrow(
          "Skeleton 7 gives node 2 two parents.",
        );
      });

      it("rejects a directed edge to a node that no fragment has", async () => {
        const state = new SpatialSkeletonEditSession();
        const { layer } = makeFragmentedSkeletonLayer({
          skeleton: {
            nodes: [makeFragmentNode(2n)],
            edges: [makeEdge(2n, 1n)],
          },
        });

        await expect(state.getFullSegmentNodes(layer, 7n)).rejects.toThrow(
          "Skeleton 7 has an edge to node 1, which no fragment has.",
        );
      });

      it("infers parents from the first node of each part when the source's edges have no direction", async () => {
        const state = new SpatialSkeletonEditSession();
        const { layer } = makeFragmentedSkeletonLayer(
          {
            "0.0.0": {
              nodes: [makeFragmentNode(1n), makeFragmentNode(2n)],
              edges: [makeEdge(2n, 3n)],
            },
            "0.0.1": {
              nodes: [makeFragmentNode(3n), makeFragmentNode(4n)],
              edges: [makeEdge(1n, 3n)],
            },
          },
          { edgeDirection: SkeletonEdgeDirection.UNDIRECTED },
        );

        const nodes = await state.getFullSegmentNodes(layer, 7n);

        expect(nodes.map((node) => [node.nodeId, node.parentNodeId])).toEqual([
          [1n, undefined],
          [2n, 3n],
          [3n, 1n],
          [4n, undefined],
        ]);
      });

      it("returns no nodes for a skeleton the source does not have", async () => {
        const state = new SpatialSkeletonEditSession();
        const { layer } = makeFragmentedSkeletonLayer({});

        expect(await state.getFullSegmentNodes(layer, 7n)).toEqual([]);
      });
    });
  });
});
