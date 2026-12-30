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
import {
  CompleteSkeleton,
  mergeCompleteSkeletons,
  patchCompleteSkeleton,
} from "#src/skeleton/edit_queue/complete_skeleton.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";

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
  store: CompleteSkeletonStore,
  segmentIds: Iterable<bigint>,
) {
  return new Map(
    [...segmentIds].map((segmentId) => [
      segmentId,
      store.getSegmentGeneration(segmentId),
    ]),
  );
}

function makeChainNodes(segmentId: bigint, nodeIds: readonly bigint[]) {
  return nodeIds.map((nodeId, index) => ({
    nodeId,
    segmentId,
    position: new Float32Array([index, index, index]),
    parentNodeId: index === 0 ? undefined : nodeIds[index - 1],
  }));
}

function applyEdit(
  store: CompleteSkeletonStore,
  skeletons: ReadonlyMap<bigint, CompleteSkeleton | undefined>,
  retiredSegmentIds: ReadonlySet<bigint> = new Set(),
) {
  const staged = store.stageChanges(
    skeletons,
    retiredSegmentIds,
    getCachedSegmentGenerations(store, skeletons.keys()),
  )!;
  store.apply(staged);
}

function moveNode(
  store: CompleteSkeletonStore,
  segmentId: bigint,
  nodeId: bigint,
  position: readonly number[],
) {
  const skeleton = patchCompleteSkeleton(store.getSnapshot(segmentId)!, [
    { kind: "update", nodeId, changes: { position } },
  ]);
  applyEdit(store, new Map([[segmentId, skeleton]]));
}

function expectEveryNodeFoundInItsSkeleton(
  store: CompleteSkeletonStore,
  segmentId: bigint,
) {
  for (const node of store.getSegmentNodes(segmentId)!) {
    expect(store.getNode(node.nodeId)).toBe(node);
  }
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

function makeDeferredSkeletonRead(options: { ignoresAbort?: boolean } = {}) {
  const read: {
    signal?: AbortSignal;
    resolve?: (nodes: SkeletonNode[]) => void;
  } = {};
  const getSkeleton = vi.fn(
    (_segmentId: bigint, readOptions: { signal: AbortSignal }) =>
      new Promise<SkeletonNode[]>((resolve, reject) => {
        read.signal = readOptions.signal;
        read.resolve = resolve;
        if (options.ignoresAbort) return;
        readOptions.signal.addEventListener(
          "abort",
          () => reject(readOptions.signal.reason),
          { once: true },
        );
      }),
  );
  const skeletonLayer = {
    fragmentSource: makeWholeSkeletonReads(getSkeleton),
  } as unknown as SpatiallyIndexedSkeletonLayer;
  return { skeletonLayer, getSkeleton, read };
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

describe("complete skeleton store", () => {
  describe("cached skeletons", () => {
    it("a split moves nodes to the new skeleton in one notification, and replacing both skeletons moves them back", () => {
      const store = new CompleteSkeletonStore();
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
      store.replaceSegmentNodes([[11n, originalNodes] as const]);
      const notifications: unknown[] = [];
      store.changed.add(() => {
        notifications.push({
          originalNodeIds: store
            .getSegmentNodes(11n)
            ?.map((node) => node.nodeId),
          splitNodeIds: store.getSegmentNodes(17n)?.map((node) => node.nodeId),
          splitRootSegmentId: store.getNode(2n)?.segmentId,
        });
      });

      expect(
        store.replaceSegmentNodes([
          [11n, [store.getNode(1n)!]] as const,
          [
            17n,
            [
              {
                ...store.getNode(2n)!,
                segmentId: 999n,
                parentNodeId: undefined,
              },
              { ...store.getNode(3n)!, segmentId: 999n },
            ],
          ] as const,
        ]),
      ).toBe(true);

      expect(notifications).toEqual([
        {
          originalNodeIds: [1n],
          splitNodeIds: [2n, 3n],
          splitRootSegmentId: 17n,
        },
      ]);
      expect(store.getNode(3n)).toBe(store.getSegmentNodes(17n)?.[1]);

      expect(
        store.replaceSegmentNodes([
          [11n, originalNodes] as const,
          [17n, undefined] as const,
        ]),
      ).toBe(true);
      expect(store.getSegmentNodes(17n)).toBeUndefined();
      expect(store.getNode(2n)?.segmentId).toBe(11n);
    });

    it("a cached node ignores later writes to the caller's input and to its own fields", () => {
      const store = new CompleteSkeletonStore();
      const inputPosition = [1, 2, 3];
      store.replaceSegmentNodes([
        [11n, [{ nodeId: 1n, segmentId: 11n, position: inputPosition }]],
      ]);

      const node = store.getNode(1n)!;

      inputPosition[0] = 9;
      expect(() => {
        (node as { description?: string }).description = "changed";
      }).toThrow(TypeError);
      expect(store.getNode(1n)).toEqual({
        nodeId: 1n,
        segmentId: 11n,
        position: [1, 2, 3],
      });
    });

    it("a cached position keeps the float32 precision of a download", async () => {
      const store = new CompleteSkeletonStore();
      const skeletonLayer = {
        fragmentSource: makeWholeSkeletonReads(async () => [
          { nodeId: 5n, segmentId: 11n, position: [0.1, 0.2, 0.3] },
        ]),
      } as any;

      await store.fetchSegmentNodes(skeletonLayer, 11n);

      expect(store.getNode(5n)?.position).toEqual([
        Math.fround(0.1),
        Math.fround(0.2),
        Math.fround(0.3),
      ]);
    });

    it("replacing a skeleton with equal nodes keeps the cached node objects", () => {
      const store = new CompleteSkeletonStore();
      const makeReplacement = () =>
        [
          [
            11n,
            [
              { nodeId: 1n, segmentId: 11n, position: [1, 2, 3] },
              { nodeId: 2n, segmentId: 11n, position: [4, 5, 6] },
            ],
          ],
        ] as const;
      store.replaceSegmentNodes(makeReplacement());
      const cachedNodes = store.getSegmentNodes(11n);

      expect(store.replaceSegmentNodes(makeReplacement())).toBe(false);
      expect(store.getSegmentNodes(11n)).toBe(cachedNodes);
    });

    it("a skeleton known to have no nodes differs from one that is not loaded", () => {
      const store = new CompleteSkeletonStore();

      expect(store.getSegmentNodes(21n)).toBeUndefined();
      expect(store.replaceSegmentNodes([[21n, []] as const])).toBe(true);
      expect(store.getSegmentNodes(21n)).toEqual([]);

      expect(store.replaceSegmentNodes([[21n, undefined]])).toBe(true);
      expect(store.getSegmentNodes(21n)).toBeUndefined();
      expect(store.replaceSegmentNodes([[21n, undefined]])).toBe(false);
    });

    it("replacing one skeleton does not walk the nodes of other cached skeletons", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([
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
      ]);
      const unaffectedNodes = store.getSegmentNodes(13n)!;
      const unaffectedNode = store.getNode(2n);
      const materialize = vi.spyOn(CompleteSkeleton.prototype, "materialize");
      let materializedNodeLists: unknown[];
      try {
        expect(
          store.replaceSegmentNodes([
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
        materializedNodeLists = materialize.mock.results.map(
          (result) => result.value,
        );
      } finally {
        materialize.mockRestore();
      }

      expect(materializedNodeLists).not.toContain(unaffectedNodes);
      expect(store.getNode(2n)).toBe(unaffectedNode);
      expect(store.getNode(3n)?.segmentId).toBe(13n);
      expect(store.getNode(1n)?.position).toEqual([4, 5, 6]);
    });

    it("a replacement made against an outdated generation is refused", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([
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
      ]);
      const expectedGenerations = getCachedSegmentGenerations(store, [11n]);
      expect(
        store.replaceSegmentNodes([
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
      const currentGeneration = store.getSegmentGeneration(11n);

      expect(
        store.replaceSegmentNodes(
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
      expect(store.getNode(5n)?.position).toEqual([4, 5, 6]);
      expect(store.getSegmentGeneration(11n)).toBe(currentGeneration);
    });

    it("a replacement that puts one node in two skeletons is refused and changes nothing", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([
        [11n, [{ nodeId: 1n, segmentId: 11n, position: [1, 1, 1] }]],
        [13n, [{ nodeId: 2n, segmentId: 13n, position: [2, 2, 2] }]],
      ]);
      const nodes11 = store.getSegmentNodes(11n);
      const nodes13 = store.getSegmentNodes(13n);
      const generations = getCachedSegmentGenerations(store, [11n, 13n]);
      const notificationCount = store.changed.count;

      expect(() =>
        store.replaceSegmentNodes([
          [11n, [{ nodeId: 3n, segmentId: 11n, position: [3, 3, 3] }]],
          [13n, [{ nodeId: 3n, segmentId: 13n, position: [4, 4, 4] }]],
        ]),
      ).toThrow(/node 3 is present in both segment 11 and segment 13/);

      expect(store.getSegmentNodes(11n)).toBe(nodes11);
      expect(store.getSegmentNodes(13n)).toBe(nodes13);
      expect(store.getNode(1n)).toBe(nodes11![0]);
      expect(store.getNode(3n)).toBeUndefined();
      expect(getCachedSegmentGenerations(store, [11n, 13n])).toEqual(
        generations,
      );
      expect(store.changed.count).toBe(notificationCount);
    });

    it("a source reset forgets loaded skeletons", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([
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
      ]);
      const nodeDataVersion = store.changed.count;

      expect(store.clear()).toBe(true);
      expect(store.getSegmentNodes(11n)).toBeUndefined();
      expect(store.getNode(5n)).toBeUndefined();
      expect(store.changed.count).toBe(nodeDataVersion + 1);
    });
  });

  describe("edited skeletons", () => {
    it("moving a node on a skeleton finds the moved node and keeps every other node", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([[11n, makeChainNodes(11n, [1n, 2n, 3n])]]);

      moveNode(store, 11n, 2n, [7, 8, 9]);

      expect(store.getNode(2n)?.position).toEqual([7, 8, 9]);
      expectEveryNodeFoundInItsSkeleton(store, 11n);
    });

    it("after a run of moves, the store finds each node in its skeleton", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([[11n, makeChainNodes(11n, [1n, 2n, 3n])]]);

      for (let step = 0; step < 70; ++step) {
        moveNode(store, 11n, step % 2 === 0 ? 2n : 3n, [step, step, step]);
      }

      expect(store.getNode(3n)?.position).toEqual([69, 69, 69]);
      expectEveryNodeFoundInItsSkeleton(store, 11n);
    });

    it("restoring the skeleton from before a move finds the node where it was", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([[11n, makeChainNodes(11n, [1n, 2n, 3n])]]);
      const original = store.getSnapshot(11n)!;
      moveNode(store, 11n, 2n, [7, 8, 9]);

      applyEdit(store, new Map([[11n, original]]));

      expect(store.getNode(2n)?.position).toEqual([1, 1, 1]);
      expectEveryNodeFoundInItsSkeleton(store, 11n);
    });

    it("an edit that deletes one node and adds another updates which nodes are found", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([[11n, makeChainNodes(11n, [1n, 2n, 3n])]]);

      const skeleton = patchCompleteSkeleton(store.getSnapshot(11n)!, [
        { kind: "delete", nodeId: 3n },
        {
          kind: "insert",
          node: {
            nodeId: 4n,
            segmentId: 11n,
            position: [4, 4, 4],
            parentNodeId: 2n,
          },
        },
      ]);
      applyEdit(store, new Map([[11n, skeleton]]));

      expect(store.getNode(3n)).toBeUndefined();
      expect(store.getNode(4n)?.position).toEqual([4, 4, 4]);
      expectEveryNodeFoundInItsSkeleton(store, 11n);
    });

    it("an edit that adds a node another skeleton holds is refused", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([
        [11n, makeChainNodes(11n, [1n, 2n])],
        [13n, makeChainNodes(13n, [3n])],
      ]);

      const skeleton = patchCompleteSkeleton(store.getSnapshot(11n)!, [
        {
          kind: "insert",
          node: { nodeId: 3n, segmentId: 11n, position: [3, 3, 3] },
        },
      ]);

      expect(() => applyEdit(store, new Map([[11n, skeleton]]))).toThrow(
        "Spatial skeleton node 3 is present in both segment 13 and segment 11.",
      );
    });

    it("merging after a move finds every node in the merged skeleton", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([
        [11n, makeChainNodes(11n, [1n, 2n])],
        [13n, makeChainNodes(13n, [3n, 4n])],
      ]);
      moveNode(store, 11n, 2n, [7, 8, 9]);

      const merged = mergeCompleteSkeletons([
        { skeleton: store.getSnapshot(11n)! },
        { skeleton: store.getSnapshot(13n)!, segmentId: 11n },
      ]);
      applyEdit(
        store,
        new Map([
          [11n, merged],
          [13n, undefined],
        ]),
        new Set([13n]),
      );

      expect(store.getNode(4n)?.segmentId).toBe(11n);
      expect(store.getNode(2n)?.position).toEqual([7, 8, 9]);
      expectEveryNodeFoundInItsSkeleton(store, 11n);
    });
  });

  describe("inputs for an edit", () => {
    it("an edit reads its node from the loaded skeleton", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([
        [11n, [{ nodeId: 5n, segmentId: 11n, position: [1, 2, 3] }]],
      ]);

      const input = store.tryAcquireInputReference({
        segmentId: 11n,
        nodeId: 5n,
      });

      expect(input?.skeleton).toBe(store.getSnapshot(11n));
      expect(input?.generation).toBe(store.getSegmentGeneration(11n));
    });

    it("an edit finds nothing for a node or skeleton that is not loaded", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([
        [11n, [{ nodeId: 5n, segmentId: 11n, position: [1, 2, 3] }]],
      ]);

      expect(
        store.tryAcquireInputReference({ segmentId: 11n, nodeId: 6n }),
      ).toBeUndefined();
      expect(
        store.tryAcquireInputReference({ segmentId: 17n, nodeId: 5n }),
      ).toBeUndefined();
    });

    it("keeps a skeleton through eviction until every edit that reads it lets go", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([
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
        [
          17n,
          [
            {
              nodeId: 7n,
              segmentId: 17n,
              position: new Float32Array([4, 5, 6]),
            },
          ],
        ],
      ]);
      const requirement = { segmentId: 11n, nodeId: 5n } as const;
      const firstInput = store.tryAcquireInputReference(requirement)!;
      const secondInput = store.tryAcquireInputReference(requirement)!;

      expect(store.evictInactive([])).toBe(true);
      expect(store.getSegmentNodes(11n)).toHaveLength(1);
      expect(store.getSegmentNodes(17n)).toBeUndefined();

      firstInput.release();
      firstInput.release();
      expect(firstInput.isCurrent()).toBe(false);
      expect(store.evictInactive([])).toBe(false);
      expect(store.getSegmentNodes(11n)).toHaveLength(1);

      secondInput.release();
      expect(store.evictInactive([])).toBe(true);
      expect(store.getSegmentNodes(11n)).toBeUndefined();
    });

    it("an edit's input goes out of date when its skeleton changes and stops keeping it cached", () => {
      const store = new CompleteSkeletonStore();
      store.replaceSegmentNodes([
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
      ]);
      const input = store.tryAcquireInputReference({
        segmentId: 11n,
        nodeId: 5n,
      })!;

      store.replaceSegmentNodes([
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
      ]);
      expect(input.isCurrent()).toBe(false);
      expect(store.evictInactive([])).toBe(true);
      expect(store.getSegmentNodes(11n)).toBeUndefined();
      input.release();
    });
  });

  describe("skeleton downloads", () => {
    it("evicting a skeleton cancels its pending download, and a late answer is not cached", async () => {
      const store = new CompleteSkeletonStore();
      const { skeletonLayer, read } = makeDeferredSkeletonRead({
        ignoresAbort: true,
      });
      const pending = store
        .fetchSegmentNodes(skeletonLayer, 11n)
        .catch((error) => error);
      await flushMicrotasks();

      expect(read.signal?.aborted).toBe(false);
      expect(store.evictInactive([])).toBe(false);
      expect(read.signal?.aborted).toBe(true);
      read.resolve?.([
        {
          nodeId: 5n,
          segmentId: 11n,
          position: new Float32Array([1, 2, 3]),
        },
      ]);
      await expect(pending).resolves.toMatchObject({ name: "AbortError" });
      await flushMicrotasks();
      expect(store.getSegmentNodes(11n)).toBeUndefined();
      expect(store.getNode(5n)).toBeUndefined();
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
          const store = new CompleteSkeletonStore();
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
          const failed = store
            .fetchSegmentNodes(skeletonLayer, 11n)
            .catch((error: unknown) => error);

          await vi.advanceTimersByTimeAsync(120_000);
          await expect(failed).resolves.toMatchObject(expectedError);
          expect(getSkeleton).toHaveBeenCalledTimes(1);

          await expect(
            store.fetchSegmentNodes(skeletonLayer, 11n),
          ).resolves.toEqual([]);
          expect(getSkeleton).toHaveBeenCalledTimes(2);
        } finally {
          vi.useRealTimers();
        }
      },
    );

    it("a source reset cancels pending skeleton downloads", async () => {
      const store = new CompleteSkeletonStore();
      const { skeletonLayer, read } = makeDeferredSkeletonRead();

      const pending = store.fetchSegmentNodes(skeletonLayer, 11n);
      await flushMicrotasks();

      expect(read.signal?.aborted).toBe(false);
      expect(store.clear()).toBe(true);
      expect(read.signal?.aborted).toBe(true);
      await expect(pending).rejects.toMatchObject({ name: "AbortError" });
      expect(store.getSegmentNodes(11n)).toBeUndefined();
      expect(store.getNode(11n)).toBeUndefined();
    });

    it("replacing a skeleton cancels its pending download and notifies once", async () => {
      const store = new CompleteSkeletonStore();
      const { skeletonLayer, read } = makeDeferredSkeletonRead();
      const pending = store.fetchSegmentNodes(skeletonLayer, 11n);
      let notifications = 0;
      store.changed.add(() => {
        notifications += 1;
      });
      await flushMicrotasks();

      expect(read.signal?.aborted).toBe(false);
      expect(
        store.replaceSegmentNodes([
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

      expect(read.signal?.aborted).toBe(true);
      await expect(pending).rejects.toMatchObject({ name: "AbortError" });
      expect(store.getSegmentNodes(11n)?.map((node) => node.nodeId)).toEqual([
        5n,
      ]);
      expect(store.getNode(5n)).toBe(store.getSegmentNodes(11n)?.[0]);
      expect(notifications).toBe(1);
    });

    it("a finished download caches the skeleton's nodes and notifies once", async () => {
      const store = new CompleteSkeletonStore();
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
      store.changed.add(() => {
        notifications += 1;
      });

      await expect(
        store.fetchSegmentNodes(skeletonLayer, 11n),
      ).resolves.toEqual([
        {
          nodeId: 5n,
          segmentId: 11n,
          position: [1, 2, 3],
          parentNodeId: undefined,
          description: undefined,
        },
      ]);

      expect(notifications).toBe(1);
      expect(store.getNode(5n)).toEqual({
        nodeId: 5n,
        segmentId: 11n,
        position: [1, 2, 3],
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
        const store = new CompleteSkeletonStore();
        const { skeletonLayer, getSkeleton, resolvers } =
          makeLimiterTestLayer(itemLimit);

        const pending = Array.from({ length: limit + 2 }, (_, index) =>
          store.fetchSegmentNodes(skeletonLayer, BigInt(index + 1)),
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
        const store = new CompleteSkeletonStore();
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
        const firstOutcome = store
          .fetchSegmentNodes(skeletonLayer, 11n)
          .catch((error) => error);
        const second = store.fetchSegmentNodes(skeletonLayer, 12n);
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
      const store = new CompleteSkeletonStore();
      const { skeletonLayer, getSkeleton, resolvers } = makeLimiterTestLayer(1);

      const first = store.fetchSegmentNodes(skeletonLayer, 11n);
      const queued = store.fetchSegmentNodes(skeletonLayer, 12n);
      await flushMicrotasks();
      expect(getSkeleton).toHaveBeenCalledTimes(1);

      expect(store.evictInactive([11n])).toBe(false);
      await expect(queued).rejects.toMatchObject({ name: "AbortError" });

      resolvers[0]([]);
      await first;
      expect(getSkeleton).toHaveBeenCalledTimes(1);
    });

    it("a download that finishes after a newer edit returns its nodes but does not overwrite the edit", async () => {
      const store = new CompleteSkeletonStore();
      const { skeletonLayer, getSkeleton, read } = makeDeferredSkeletonRead();
      const pending = store.fetchSegmentNodes(skeletonLayer, 11n, {
        owner: {},
      });
      await flushMicrotasks();

      store.replaceSegmentNodes([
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
      ]);
      expect(read.signal?.aborted).toBe(false);
      expect(getSkeleton).toHaveBeenCalledTimes(1);

      read.resolve?.([
        { nodeId: 5n, segmentId: 11n, position: new Float32Array([7, 8, 9]) },
      ]);
      await expect(pending).resolves.toEqual([
        {
          nodeId: 5n,
          segmentId: 11n,
          position: new Float32Array([7, 8, 9]),
          parentNodeId: undefined,
          description: undefined,
        },
      ]);
      expect(store.getNode(5n)?.position).toEqual([4, 5, 6]);
    });

    it("an edit that stops waiting for a skeleton download cancels it, even if the source ignores cancellation", async () => {
      const store = new CompleteSkeletonStore();
      const owner = {};
      const { skeletonLayer, getSkeleton, read } = makeDeferredSkeletonRead({
        ignoresAbort: true,
      });
      const outcome = store
        .fetchSegmentNodes(skeletonLayer, 11n, { owner })
        .then(
          () => undefined,
          (error: unknown) => error,
        );
      await flushMicrotasks();

      expect(read.signal?.aborted).toBe(false);
      expect(store.releaseDownloadOwner(owner)).toBe(true);
      expect(read.signal?.aborted).toBe(true);
      await expect(outcome).resolves.toMatchObject({ name: "AbortError" });
      expect(getSkeleton).toHaveBeenCalledTimes(1);
      expect(store.releaseDownloadOwner(owner)).toBe(false);
    });

    it("a download two edits wait for continues until both stop waiting", async () => {
      const store = new CompleteSkeletonStore();
      const firstOwner = {};
      const secondOwner = {};
      const { skeletonLayer, getSkeleton, read } = makeDeferredSkeletonRead();
      const firstOutcome = store
        .fetchSegmentNodes(skeletonLayer, 11n, { owner: firstOwner })
        .catch((error) => error);
      const secondOutcome = store
        .fetchSegmentNodes(skeletonLayer, 11n, { owner: secondOwner })
        .catch((error) => error);
      await flushMicrotasks();

      expect(getSkeleton).toHaveBeenCalledTimes(1);
      expect(store.releaseDownloadOwner(firstOwner)).toBe(true);
      expect(read.signal?.aborted).toBe(false);
      expect(store.releaseDownloadOwner(secondOwner)).toBe(true);
      expect(read.signal?.aborted).toBe(true);
      await expect(firstOutcome).resolves.toMatchObject({ name: "AbortError" });
      await expect(secondOutcome).resolves.toMatchObject({
        name: "AbortError",
      });
    });

    it("a download the display also needs continues after the edit stops waiting and is cached", async () => {
      const store = new CompleteSkeletonStore();
      const owner = {};
      const { skeletonLayer, getSkeleton, read } = makeDeferredSkeletonRead();
      const editFetch = store.fetchSegmentNodes(skeletonLayer, 11n, { owner });
      const displayFetch = store.fetchSegmentNodes(skeletonLayer, 11n);
      await flushMicrotasks();

      expect(getSkeleton).toHaveBeenCalledTimes(1);
      expect(store.releaseDownloadOwner(owner)).toBe(true);
      expect(read.signal?.aborted).toBe(false);
      read.resolve?.([
        { nodeId: 5n, segmentId: 11n, position: new Float32Array([1, 2, 3]) },
      ]);

      await expect(editFetch).resolves.toHaveLength(1);
      await expect(displayFetch).resolves.toHaveLength(1);
      expect(store.getSegmentNodes(11n)).toHaveLength(1);
    });

    it("a display download that an edit joins survives eviction and serves both", async () => {
      const store = new CompleteSkeletonStore();
      const { skeletonLayer, getSkeleton, read } = makeDeferredSkeletonRead();

      const displayFetch = store.fetchSegmentNodes(skeletonLayer, 11n);
      const editFetch = store.fetchSegmentNodes(skeletonLayer, 11n, {
        owner: {},
      });
      await flushMicrotasks();

      expect(getSkeleton).toHaveBeenCalledTimes(1);
      expect(store.evictInactive([])).toBe(false);
      expect(read.signal?.aborted).toBe(false);

      read.resolve?.([
        { nodeId: 5n, segmentId: 11n, position: new Float32Array([1, 2, 3]) },
      ]);

      await expect(displayFetch).resolves.toHaveLength(1);
      await expect(editFetch).resolves.toHaveLength(1);
      expect(store.getSegmentNodes(11n)?.map((node) => node.nodeId)).toEqual([
        5n,
      ]);
    });

    it("the download of a merged-away skeleton is cancelled even while an edit awaits it", async () => {
      const store = new CompleteSkeletonStore();
      const { skeletonLayer, read } = makeDeferredSkeletonRead();
      store.replaceSegmentNodes([
        [11n, [{ nodeId: 5n, segmentId: 11n, position: [1, 2, 3] }]],
      ]);
      const pending = store
        .fetchSegmentNodes(skeletonLayer, 17n, { owner: {} })
        .catch((error) => error);
      await flushMicrotasks();

      const staged = store.stageChanges(
        new Map([
          [11n, store.getSnapshot(11n)],
          [17n, undefined],
        ]),
        new Set([17n]),
        getCachedSegmentGenerations(store, [11n, 17n]),
      )!;
      store.apply(staged);
      store.finishApply(staged);

      expect(read.signal?.aborted).toBe(true);
      await expect(pending).resolves.toMatchObject({ name: "AbortError" });
    });

    it("a download stops being kept once the edit that owned it ends, so eviction can cancel it", async () => {
      const store = new CompleteSkeletonStore();
      const { skeletonLayer, read } = makeDeferredSkeletonRead();
      const owner = {};
      const displayFetch = store
        .fetchSegmentNodes(skeletonLayer, 11n)
        .catch((error) => error);
      void store
        .fetchSegmentNodes(skeletonLayer, 11n, { owner })
        .catch(() => undefined);
      await flushMicrotasks();

      store.releaseDownloadOwner(owner);
      store.evictInactive([]);

      expect(read.signal?.aborted).toBe(true);
      await expect(displayFetch).resolves.toMatchObject({ name: "AbortError" });
    });

    it("starts queued display reads in order again once an edit stops awaiting one", async () => {
      const store = new CompleteSkeletonStore();
      const { skeletonLayer, getSkeleton, resolvers } = makeLimiterTestLayer(1);
      const downloadOwner = {};

      const first = store.fetchSegmentNodes(skeletonLayer, 11n);
      void store.fetchSegmentNodes(skeletonLayer, 12n).catch(() => undefined);
      void store.fetchSegmentNodes(skeletonLayer, 13n).catch(() => undefined);
      void store
        .fetchSegmentNodes(skeletonLayer, 13n, { owner: downloadOwner })
        .catch(() => undefined);
      store.releaseDownloadOwner(downloadOwner);
      await flushMicrotasks();

      resolvers[0]([]);
      await first;
      expect(getSkeleton).toHaveBeenCalledTimes(2);
      expect(getSkeleton.mock.calls[1][0]).toBe(12n);
    });

    describe("full skeleton read from a manifest", () => {
      it("returns the nodes of every fragment that the manifest lists", async () => {
        const store = new CompleteSkeletonStore();
        const { layer } = makeFragmentedSkeletonLayer({
          "0.0.0": {
            nodes: [makeFragmentNode(1n), makeFragmentNode(2n)],
            edges: [makeEdge(2n, 1n)],
          },
          "0.0.1": { nodes: [makeFragmentNode(3n)], edges: [makeEdge(3n, 2n)] },
        });

        const nodes = await store.fetchSegmentNodes(layer, 7n);

        expect(nodes.map((node) => node.nodeId)).toEqual([1n, 2n, 3n]);
        expect(nodes[2].parentNodeId).toBe(2n);
      });

      it("reads a skeleton of 200,000 nodes", async () => {
        const store = new CompleteSkeletonStore();
        const nodeIds = Array.from({ length: 200_000 }, (_, index) =>
          BigInt(index + 1),
        );
        const { layer } = makeFragmentedSkeletonLayer({
          "0.0.0": {
            nodes: nodeIds.map(makeFragmentNode),
            edges: nodeIds
              .slice(1)
              .map((nodeId) => makeEdge(nodeId, nodeId - 1n)),
          },
        });

        const nodes = await store.fetchSegmentNodes(layer, 7n);

        expect(nodes).toHaveLength(200_000);
        expect(nodes.at(-1)!.parentNodeId).toBe(199_999n);
      });

      it("fails the whole read when one fragment fails", async () => {
        const store = new CompleteSkeletonStore();
        const { layer } = makeFragmentedSkeletonLayer({
          "0.0.0": { nodes: [makeFragmentNode(1n)], edges: [] },
          "0.0.1": new Error("fragment missing"),
        });

        await expect(store.fetchSegmentNodes(layer, 7n)).rejects.toThrow(
          "fragment missing",
        );
      });

      it("does not request the next fragment after one fails", async () => {
        const store = new CompleteSkeletonStore();
        const { layer, requestedFragmentKeys } = makeFragmentedSkeletonLayer({
          "0.0.0": new Error("fragment missing"),
          "0.0.1": { nodes: [makeFragmentNode(2n)], edges: [] },
        });

        await expect(store.fetchSegmentNodes(layer, 7n)).rejects.toThrow(
          "fragment missing",
        );
        expect(requestedFragmentKeys).toEqual(["0.0.0"]);
      });

      it("requests no fragment once the read is aborted", async () => {
        const store = new CompleteSkeletonStore();
        const manifestReady = deferred<void>();
        const { layer, requestedFragmentKeys } = makeFragmentedSkeletonLayer(
          { "0.0.0": { nodes: [makeFragmentNode(1n)], edges: [] } },
          { manifestReady: manifestReady.promise },
        );
        const read = store.fetchSegmentNodes(layer, 7n);
        const aborted = expect(read).rejects.toMatchObject({
          name: "AbortError",
        });
        await flushMicrotasks();

        store.clear();
        manifestReady.resolve();
        await aborted;
        await flushMicrotasks();

        expect(requestedFragmentKeys).toEqual([]);
      });

      it("rejects a skeleton that has one node in two fragments", async () => {
        const store = new CompleteSkeletonStore();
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

        await expect(store.fetchSegmentNodes(layer, 7n)).rejects.toThrow(
          "Skeleton 7 has node 2 in more than one fragment.",
        );
      });

      it("joins a node to a parent that another fragment links to it", async () => {
        const store = new CompleteSkeletonStore();
        const { layer } = makeFragmentedSkeletonLayer({
          "0.0.0": { nodes: [makeFragmentNode(3n)], edges: [] },
          "0.0.1": {
            nodes: [makeFragmentNode(1n), makeFragmentNode(2n)],
            edges: [makeEdge(2n, 1n), makeEdge(3n, 2n)],
          },
        });

        const nodes = await store.fetchSegmentNodes(layer, 7n);

        expect(nodes.find((node) => node.nodeId === 3n)?.parentNodeId).toBe(2n);
      });

      it("takes the first node of each edge as the parent when the source lists edges parent to child", async () => {
        const store = new CompleteSkeletonStore();
        const { layer } = makeFragmentedSkeletonLayer(
          {
            skeleton: {
              nodes: [makeFragmentNode(1n), makeFragmentNode(2n)],
              edges: [makeEdge(1n, 2n)],
            },
          },
          { edgeDirection: SkeletonEdgeDirection.PARENT_TO_CHILD },
        );

        const nodes = await store.fetchSegmentNodes(layer, 7n);

        expect(nodes.map((node) => [node.nodeId, node.parentNodeId])).toEqual([
          [1n, undefined],
          [2n, 1n],
        ]);
      });

      it("rejects a directed skeleton that gives one node two parents", async () => {
        const store = new CompleteSkeletonStore();
        const { layer } = makeFragmentedSkeletonLayer({
          "0.0.0": {
            nodes: [makeFragmentNode(1n), makeFragmentNode(2n)],
            edges: [makeEdge(2n, 1n)],
          },
          "0.0.1": { nodes: [makeFragmentNode(3n)], edges: [makeEdge(2n, 3n)] },
        });

        await expect(store.fetchSegmentNodes(layer, 7n)).rejects.toThrow(
          "Skeleton 7 gives node 2 two parents.",
        );
      });

      it("rejects a directed edge to a node that no fragment has", async () => {
        const store = new CompleteSkeletonStore();
        const { layer } = makeFragmentedSkeletonLayer({
          skeleton: {
            nodes: [makeFragmentNode(2n)],
            edges: [makeEdge(2n, 1n)],
          },
        });

        await expect(store.fetchSegmentNodes(layer, 7n)).rejects.toThrow(
          "Skeleton 7 has an edge to node 1, which no fragment has.",
        );
      });

      it("infers parents from the first node of each part when the source's edges have no direction", async () => {
        const store = new CompleteSkeletonStore();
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

        const nodes = await store.fetchSegmentNodes(layer, 7n);

        expect(nodes.map((node) => [node.nodeId, node.parentNodeId])).toEqual([
          [1n, undefined],
          [2n, 3n],
          [3n, 1n],
          [4n, undefined],
        ]);
      });

      it("returns no nodes for a skeleton the source does not have", async () => {
        const store = new CompleteSkeletonStore();
        const { layer } = makeFragmentedSkeletonLayer({});

        expect(await store.fetchSegmentNodes(layer, 7n)).toEqual([]);
      });
    });
  });
});
