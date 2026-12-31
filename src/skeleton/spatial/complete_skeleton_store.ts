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

/**
 * @file Downloads and caches one layer's complete skeletons, and gives each a generation.
 */

import type {
  SkeletonEdge,
  SkeletonFragmentNode,
  SkeletonFragmentSource,
  SkeletonNode,
  SkeletonNodeAttributes,
} from "#src/skeleton/api.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { resolveSkeletonParents } from "#src/skeleton/topology.js";
import { bigintCompare } from "#src/util/bigint.js";
import { PromiseConcurrencyLimiter } from "#src/util/promise_concurrency_limiter.js";
import { NullarySignal } from "#src/util/signal.js";

/** `undefined` means not cached. `[]` means a skeleton known to have no nodes. */
export type SpatialSkeletonCachedSegmentNodes =
  readonly SkeletonNode[] | undefined;

async function fetchCompleteSkeleton(
  source: SkeletonFragmentSource,
  segmentId: bigint,
  signal: AbortSignal,
): Promise<SkeletonNode[]> {
  const { fragmentKeys } = await source.getSkeletonManifest(segmentId, signal);
  const nodeIds = new Set<bigint>();
  const nodes: SkeletonFragmentNode[] = [];
  const edges: SkeletonEdge[] = [];
  // One request at a time, so that a limit on concurrent skeleton reads also limits requests.
  for (const fragmentKey of fragmentKeys) {
    signal.throwIfAborted();
    const fragment = await source.getSkeletonFragment(
      segmentId,
      fragmentKey,
      signal,
    );
    for (const node of fragment.nodes) {
      if (nodeIds.has(node.nodeId)) {
        throw new Error(
          `Skeleton ${segmentId} has node ${node.nodeId} in more than one fragment.`,
        );
      }
      nodeIds.add(node.nodeId);
      nodes.push(node);
    }
    // A spread would pass each edge as an argument and overflow the stack.
    for (const edge of fragment.edges) edges.push(edge);
  }
  return resolveSkeletonParents(segmentId, nodes, edges, source.edgeDirection);
}

function requireNonzeroNodeId(nodeId: bigint) {
  if (nodeId === 0n) {
    throw new RangeError(`Invalid spatial skeleton node id: ${nodeId}`);
  }
}

function normalizeSkeletonNode(
  node: SkeletonNode,
  segmentId: bigint,
): SkeletonNode | undefined {
  const x = Number(node.position[0]);
  const y = Number(node.position[1]);
  const z = Number(node.position[2]);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return undefined;
  }
  return {
    nodeId: node.nodeId,
    segmentId,
    position: new Float32Array([x, y, z]),
    parentNodeId: node.parentNodeId,
    attributes: node.attributes,
    description:
      typeof node.description === "string" && node.description.length > 0
        ? node.description
        : undefined,
  };
}

function cloneSkeletonNode(node: SkeletonNode): SkeletonNode {
  return {
    ...node,
    position: new Float32Array(node.position),
  };
}

function skeletonNodeAttributesEqual(
  a: SkeletonNodeAttributes | undefined,
  b: SkeletonNodeAttributes | undefined,
) {
  const aIds = Object.keys(a ?? {});
  if (aIds.length !== Object.keys(b ?? {}).length) return false;
  for (const id of aIds) {
    const aValue = a![id];
    const bValue = b?.[id];
    if (bValue === undefined || aValue.length !== bValue.length) return false;
    for (let i = 0; i < aValue.length; ++i) {
      if (aValue[i] !== bValue[i]) return false;
    }
  }
  return true;
}

function cachedSkeletonNodesEqual(a: SkeletonNode, b: SkeletonNode) {
  if (
    a.nodeId !== b.nodeId ||
    a.segmentId !== b.segmentId ||
    a.parentNodeId !== b.parentNodeId ||
    a.description !== b.description ||
    !skeletonNodeAttributesEqual(a.attributes, b.attributes) ||
    a.position.length !== b.position.length
  ) {
    return false;
  }
  for (let i = 0; i < a.position.length; ++i) {
    if (a.position[i] !== b.position[i]) return false;
  }
  return true;
}

function cachedSegmentNodesEqual(
  a: readonly SkeletonNode[] | undefined,
  b: readonly SkeletonNode[] | undefined,
) {
  if (a === undefined || b === undefined) return a === b;
  return (
    a.length === b.length &&
    a.every((node, index) => cachedSkeletonNodesEqual(node, b[index]))
  );
}

interface SpatialSkeletonCachedSegmentReplacement {
  readonly nodes: readonly SkeletonNode[] | undefined;
}

// Complete skeleton downloads bypass the chunk queue, so this caps them alongside its download limit.
export const MAX_CONCURRENT_FULL_SEGMENT_NODE_FETCHES = 8;

// Without the chunk queue's timeout, a lost response would hold a download slot forever.
const FULL_SEGMENT_NODE_FETCH_TIMEOUT_MS = 120_000;

class SkeletonGenerations {
  private latestGeneration = 0;
  // Raising the floor makes every earlier generation stale, also for skeletons that are not in the map.
  private floor = 0;
  private readonly generationBySegment = new Map<bigint, number>();

  get(segmentId: bigint) {
    return Math.max(this.floor, this.generationBySegment.get(segmentId) ?? 0);
  }

  advance(segmentId: bigint) {
    this.generationBySegment.set(segmentId, ++this.latestGeneration);
  }

  advanceAll() {
    this.floor = ++this.latestGeneration;
    this.generationBySegment.clear();
  }
}

export class CompleteSkeletonStore {
  readonly changed = new NullarySignal();
  private fullSegmentNodeCache = new Map<bigint, SkeletonNode[]>();
  private readonly generations = new SkeletonGenerations();
  private pendingFullSegmentNodeFetches = new Map<
    bigint,
    {
      promise: Promise<SkeletonNode[]>;
      abortController: AbortController;
    }
  >();
  private fullSegmentNodeFetchLimitLayer:
    SpatiallyIndexedSkeletonLayer | undefined;
  private fullSegmentNodeFetchLimiter = new PromiseConcurrencyLimiter(() => {
    const itemLimit =
      this.fullSegmentNodeFetchLimitLayer?.chunkManager?.chunkQueueManager
        ?.capacities?.download?.itemLimit?.value;
    return Math.min(
      MAX_CONCURRENT_FULL_SEGMENT_NODE_FETCHES,
      itemLimit ?? Number.POSITIVE_INFINITY,
    );
  });
  private cachedNodesById = new Map<bigint, SkeletonNode>();

  private get isEmpty() {
    return (
      this.fullSegmentNodeCache.size === 0 &&
      this.pendingFullSegmentNodeFetches.size === 0 &&
      this.cachedNodesById.size === 0
    );
  }

  getSegmentNodes(segmentId: bigint) {
    return this.fullSegmentNodeCache.get(segmentId);
  }

  /** Advances when a skeleton changes or is invalidated, whether or not it is cached. */
  getSegmentGeneration(segmentId: bigint) {
    if (segmentId === 0n) {
      throw new RangeError(`Invalid spatial skeleton segment id: ${segmentId}`);
    }
    return this.generations.get(segmentId);
  }

  getNode(nodeId: bigint) {
    return this.cachedNodesById.get(nodeId);
  }

  /**
   * Replaces all of the given skeletons or none, and dispatches `changed` once if any changed.
   * Input nodes are copied and take their entry's segment id.
   * With `expectedGenerations`, nothing changes unless every given skeleton still has its expected generation.
   */
  replaceSegmentNodes(
    segmentNodes: Iterable<
      readonly [bigint, SpatialSkeletonCachedSegmentNodes]
    >,
    options: { expectedGenerations?: ReadonlyMap<bigint, number> } = {},
  ): boolean {
    const replacements = new Map<
      bigint,
      SpatialSkeletonCachedSegmentReplacement
    >();
    for (const [segmentId, inputNodes] of segmentNodes) {
      if (segmentId === 0n) {
        throw new RangeError(
          `Invalid spatial skeleton segment id: ${segmentId}`,
        );
      }
      if (inputNodes === undefined) {
        replacements.set(segmentId, { nodes: undefined });
        continue;
      }
      const clonedNodes: SkeletonNode[] = [];
      for (const node of inputNodes) {
        requireNonzeroNodeId(node.nodeId);
        clonedNodes.push(cloneSkeletonNode({ ...node, segmentId }));
      }
      replacements.set(segmentId, { nodes: clonedNodes });
    }
    return this.applyCachedSegmentNodeReplacements(replacements, options);
  }

  // Keeps the given nodes without a copy, so the caller must not change them afterwards.
  private applyCachedSegmentNodeReplacements(
    replacements: ReadonlyMap<bigint, SpatialSkeletonCachedSegmentReplacement>,
    options: {
      expectedGenerations?: ReadonlyMap<bigint, number>;
    },
  ): boolean {
    if (replacements.size === 0) return false;

    if (options.expectedGenerations !== undefined) {
      for (const segmentId of replacements.keys()) {
        if (
          options.expectedGenerations.get(segmentId) !==
          this.generations.get(segmentId)
        ) {
          return false;
        }
      }
    }

    const changedSegmentIds: bigint[] = [];
    for (const [segmentId, replacement] of replacements) {
      if (
        !cachedSegmentNodesEqual(
          this.fullSegmentNodeCache.get(segmentId),
          replacement.nodes,
        )
      ) {
        changedSegmentIds.push(segmentId);
      }
    }
    if (changedSegmentIds.length === 0) {
      return false;
    }
    const changedSegmentIdSet = new Set(changedSegmentIds);

    // The reverse index checks node ownership against unchanged skeletons without walking their nodes.
    const nextChangedNodesById = new Map<bigint, SkeletonNode>();
    for (const [segmentId, replacement] of replacements) {
      if (
        changedSegmentIdSet.has(segmentId) &&
        replacement.nodes !== undefined
      ) {
        for (const node of replacement.nodes) {
          const changedExisting = nextChangedNodesById.get(node.nodeId);
          if (changedExisting !== undefined) {
            throw new Error(
              `Spatial skeleton node ${node.nodeId} is present in both segment ${changedExisting.segmentId} and segment ${segmentId}.`,
            );
          }
          const unaffectedExisting = this.cachedNodesById.get(node.nodeId);
          if (
            unaffectedExisting !== undefined &&
            !changedSegmentIdSet.has(unaffectedExisting.segmentId)
          ) {
            throw new Error(
              `Spatial skeleton node ${node.nodeId} is present in both segment ${unaffectedExisting.segmentId} and segment ${segmentId}.`,
            );
          }
          nextChangedNodesById.set(node.nodeId, node);
        }
      }
    }

    for (const segmentId of changedSegmentIds) {
      this.abortPendingFullSegmentNodeFetch(
        segmentId,
        "complete skeleton download replaced by a local change",
      );
    }
    // The identity check keeps an entry that another skeleton owns.
    for (const segmentId of changedSegmentIds) {
      const previousNodes = this.fullSegmentNodeCache.get(segmentId);
      if (previousNodes === undefined) continue;
      for (const node of previousNodes) {
        if (this.cachedNodesById.get(node.nodeId) === node) {
          this.cachedNodesById.delete(node.nodeId);
        }
      }
    }
    for (const [segmentId, replacement] of replacements) {
      if (!changedSegmentIdSet.has(segmentId)) continue;
      if (replacement.nodes === undefined) {
        this.fullSegmentNodeCache.delete(segmentId);
      } else {
        this.fullSegmentNodeCache.set(
          segmentId,
          replacement.nodes as SkeletonNode[],
        );
      }
    }
    for (const segmentId of changedSegmentIds) {
      this.generations.advance(segmentId);
    }
    for (const [nodeId, node] of nextChangedNodesById) {
      this.cachedNodesById.set(nodeId, node);
    }
    this.changed.dispatch();
    return true;
  }

  private deleteCachedSegment(segmentId: bigint) {
    const previousSegmentNodes = this.fullSegmentNodeCache.get(segmentId);
    if (previousSegmentNodes === undefined) return false;
    for (const node of previousSegmentNodes) {
      if (this.cachedNodesById.get(node.nodeId) === node) {
        this.cachedNodesById.delete(node.nodeId);
      }
    }

    this.fullSegmentNodeCache.delete(segmentId);
    this.generations.advance(segmentId);
    return true;
  }

  private abortPendingFullSegmentNodeFetch(segmentId: bigint, message: string) {
    const pendingEntry = this.pendingFullSegmentNodeFetches.get(segmentId);
    if (pendingEntry === undefined) return false;
    pendingEntry.abortController.abort(new DOMException(message, "AbortError"));
    this.pendingFullSegmentNodeFetches.delete(segmentId);
    return true;
  }

  // Does not dispatch `changed`: evicted skeletons are not displayed.
  evictInactive(activeSegmentIds: Iterable<bigint>) {
    const activeSegmentIdSet = new Set(activeSegmentIds);
    let changed = false;
    for (const segmentId of this.fullSegmentNodeCache.keys()) {
      if (activeSegmentIdSet.has(segmentId)) continue;
      changed = this.deleteCachedSegment(segmentId) || changed;
    }
    for (const segmentId of this.pendingFullSegmentNodeFetches.keys()) {
      if (activeSegmentIdSet.has(segmentId)) continue;
      if (
        this.abortPendingFullSegmentNodeFetch(
          segmentId,
          "complete skeleton download cancelled for a hidden skeleton",
        )
      ) {
        // Eviction invalidates the download's expected generation even when nothing was cached.
        this.generations.advance(segmentId);
      }
    }
    return changed;
  }

  async fetchSegmentNodes(
    skeletonLayer: SpatiallyIndexedSkeletonLayer,
    segmentId: bigint,
  ): Promise<SkeletonNode[]> {
    const cached = this.fullSegmentNodeCache.get(segmentId);
    if (cached !== undefined) {
      return cached;
    }
    const pendingEntry = this.pendingFullSegmentNodeFetches.get(segmentId);
    if (pendingEntry !== undefined) return pendingEntry.promise;
    const skeletonSource = skeletonLayer.fragmentSource;
    if (skeletonSource === undefined) {
      throw new Error(
        "The active spatial skeleton source does not expose full skeleton inspection.",
      );
    }
    const fetchGeneration = this.getSegmentGeneration(segmentId);
    const abortController = new AbortController();
    const pendingFetch: {
      promise?: Promise<SkeletonNode[]>;
    } = {};
    this.fullSegmentNodeFetchLimitLayer = skeletonLayer;
    const fetchPromise = this.fullSegmentNodeFetchLimiter
      .run(
        async () => {
          if (abortController.signal.aborted) {
            throw (
              abortController.signal.reason ??
              new DOMException("Skeleton request aborted.", "AbortError")
            );
          }
          const timeout = setTimeout(() => {
            abortController.abort(
              new DOMException(
                `Complete skeleton ${segmentId} download timed out.`,
                "TimeoutError",
              ),
            );
          }, FULL_SEGMENT_NODE_FETCH_TIMEOUT_MS);
          let rejectAbort!: (reason: unknown) => void;
          const aborted = new Promise<never>((_resolve, reject) => {
            rejectAbort = reject;
          });
          const rejectFromAbort = () =>
            rejectAbort(
              abortController.signal.reason ??
                new DOMException("Skeleton request aborted.", "AbortError"),
            );
          abortController.signal.addEventListener("abort", rejectFromAbort, {
            once: true,
          });
          const sourceRequest = fetchCompleteSkeleton(
            skeletonSource,
            segmentId,
            abortController.signal,
          );
          // A source may ignore its signal and settle after the abort wins the race.
          void sourceRequest.catch(() => undefined);
          let fetchedNodes: SkeletonNode[];
          try {
            fetchedNodes = await Promise.race([sourceRequest, aborted]);
          } finally {
            clearTimeout(timeout);
            abortController.signal.removeEventListener(
              "abort",
              rejectFromAbort,
            );
          }
          const normalizedNodes: SkeletonNode[] = [];
          for (const fetchedNode of fetchedNodes) {
            const mappedNode = normalizeSkeletonNode(fetchedNode, segmentId);
            if (mappedNode === undefined) continue;
            requireNonzeroNodeId(mappedNode.nodeId);
            normalizedNodes.push(mappedNode);
          }
          normalizedNodes.sort((a, b) => bigintCompare(a.nodeId, b.nodeId));
          if (
            this.generations.get(segmentId) === fetchGeneration &&
            pendingFetch.promise !== undefined &&
            this.pendingFullSegmentNodeFetches.get(segmentId)?.promise ===
              pendingFetch.promise
          ) {
            this.applyCachedSegmentNodeReplacements(
              new Map([[segmentId, { nodes: normalizedNodes }]]),
              {
                expectedGenerations: new Map([[segmentId, fetchGeneration]]),
              },
            );
          }
          return normalizedNodes;
        },
        { signal: abortController.signal },
      )
      .finally(() => {
        if (
          this.pendingFullSegmentNodeFetches.get(segmentId)?.promise ===
          pendingFetch.promise
        ) {
          this.pendingFullSegmentNodeFetches.delete(segmentId);
        }
      });
    pendingFetch.promise = fetchPromise;
    this.pendingFullSegmentNodeFetches.set(segmentId, {
      promise: fetchPromise,
      abortController,
    });
    return fetchPromise;
  }

  // Dispatches `changed` only if the store held a skeleton or a download.
  clear() {
    const heldData = !this.isEmpty;
    this.generations.advanceAll();
    for (const segmentId of this.pendingFullSegmentNodeFetches.keys()) {
      this.abortPendingFullSegmentNodeFetch(
        segmentId,
        "complete skeleton download is out of date",
      );
    }
    this.fullSegmentNodeCache.clear();
    this.cachedNodesById.clear();
    if (heldData) this.changed.dispatch();
    return heldData;
  }
}
