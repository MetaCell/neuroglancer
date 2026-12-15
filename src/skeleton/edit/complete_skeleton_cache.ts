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
 * @file Downloads complete skeletons and caches them under revision fences.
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

/**
 * A cloneable snapshot of a full cached segment.  `undefined` represents an
 * uncached segment, while an empty array represents a known empty segment.
 */
export type SpatialSkeletonCachedSegmentNodes =
  | readonly SkeletonNode[]
  | undefined;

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
    edges.push(...fragment.edges);
  }
  return resolveSkeletonParents(segmentId, nodes, edges, source.edgeDirection);
}

function normalizeSkeletonNode(node: SkeletonNode): SkeletonNode | undefined {
  const x = Number(node.position[0]);
  const y = Number(node.position[1]);
  const z = Number(node.position[2]);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return undefined;
  }
  return {
    ...node,
    position: new Float32Array([x, y, z]),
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

/**
 * Full-segment skeleton fetches bypass the chunk queue manager, so they are
 * capped separately at min(this, the concurrentDownloads viewer setting).
 */
const MAX_CONCURRENT_FULL_SEGMENT_NODE_FETCHES = 8;

/**
 * Full-segment requests do not go through the chunk queue's request timeout.
 * Bound the underlying source request independently so a lost response cannot
 * retain a concurrency slot forever.
 */
const FULL_SEGMENT_NODE_FETCH_TIMEOUT_MS = 120_000;

/** Stores each finished download whose cache revision is still current. */
export interface CompleteSkeletonDownloadTarget {
  publishAuthoritativeReadSnapshots(
    snapshots: ReadonlyMap<bigint, readonly SkeletonNode[] | undefined>,
    options: { readonly expectedGenerations: ReadonlyMap<bigint, number> },
  ): boolean;
}

export class CompleteSkeletonCache {
  /** Complete node arrays for the current cached versions of skeletons. */
  private fullSegmentNodeCache = new Map<bigint, SkeletonNode[]>();
  /**
   * A monotonic revision fence for each complete segment cache entry.  The
   * floor represents a global cache invalidation without having to enumerate
   * every segment id that may have been captured by an outstanding read.
   */
  private fullSegmentNodeGenerationClock = 0;
  private fullSegmentNodeGenerationFloor = 0;
  private fullSegmentNodeGenerations = new Map<bigint, number>();
  private pendingFullSegmentNodeFetches = new Map<
    bigint,
    {
      promise: Promise<SkeletonNode[]>;
      abortController: AbortController;
    }
  >();
  private fullSegmentNodeFetchLimitLayer:
    | SpatiallyIndexedSkeletonLayer
    | undefined;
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

  constructor(
    private readonly downloadTarget: CompleteSkeletonDownloadTarget,
  ) {}

  get isEmpty() {
    return (
      this.fullSegmentNodeCache.size === 0 &&
      this.pendingFullSegmentNodeFetches.size === 0 &&
      this.cachedNodesById.size === 0
    );
  }

  getSegmentNodes(segmentId: bigint) {
    return this.fullSegmentNodeCache.get(segmentId);
  }

  /**
   * Returns the current local revision of a complete cached segment.  The
   * revision also changes when an uncached segment is explicitly invalidated,
   * allowing callers to fence asynchronous work without relying on cache
   * presence alone.
   */
  getSegmentGeneration(segmentId: bigint) {
    if (segmentId === 0n) {
      throw new RangeError(`Invalid spatial skeleton segment id: ${segmentId}`);
    }
    return this.getCurrentCachedSegmentGeneration(segmentId);
  }

  getNode(nodeId: bigint) {
    return this.cachedNodesById.get(nodeId);
  }

  /** Returns the segments whose snapshot changed. */
  replaceSegmentNodes(
    snapshots: Iterable<readonly [bigint, SpatialSkeletonCachedSegmentNodes]>,
    options: { expectedGenerations?: ReadonlyMap<bigint, number> },
  ): readonly bigint[] {
    const replacements = new Map<
      bigint,
      SpatialSkeletonCachedSegmentReplacement
    >();
    for (const [segmentId, snapshot] of snapshots) {
      if (segmentId === 0n) {
        throw new RangeError(
          `Invalid spatial skeleton segment id: ${segmentId}`,
        );
      }
      if (snapshot === undefined) {
        replacements.set(segmentId, { nodes: undefined });
        continue;
      }
      const clonedNodes: SkeletonNode[] = [];
      for (const node of snapshot) {
        if (node.nodeId === 0n) {
          throw new RangeError(
            `Invalid spatial skeleton node id: ${node.nodeId}`,
          );
        }
        clonedNodes.push(cloneSkeletonNode({ ...node, segmentId }));
      }
      replacements.set(segmentId, { nodes: clonedNodes });
    }
    return this.applyCachedSegmentNodeReplacements(replacements, options);
  }

  private applyCachedSegmentNodeReplacements(
    replacements: ReadonlyMap<bigint, SpatialSkeletonCachedSegmentReplacement>,
    options: {
      expectedGenerations?: ReadonlyMap<bigint, number>;
    },
  ): readonly bigint[] {
    if (replacements.size === 0) return [];

    if (options.expectedGenerations !== undefined) {
      for (const segmentId of replacements.keys()) {
        if (
          options.expectedGenerations.get(segmentId) !==
          this.getCurrentCachedSegmentGeneration(segmentId)
        ) {
          return [];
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
      return [];
    }
    const changedSegmentIdSet = new Set(changedSegmentIds);

    // Validate the prospective reverse-index entries before mutating either
    // cache.  The existing reverse index lets us check ownership against every
    // unaffected segment without walking or rebuilding their complete
    // snapshots.  Entries owned by changed segments are intentionally ignored:
    // those old entries are removed below before the validated replacements
    // are installed.  `nextChangedNodesById` additionally rejects duplicates
    // between (or within) the replacements themselves.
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
        "spatial skeleton full-segment inspection request replaced by atomic local cache update",
      );
    }
    // Remove only reverse-index entries belonging to snapshots that are about
    // to change.  Identity guards against deleting a newer/corrupt entry if an
    // invariant was violated elsewhere, while the validation above still
    // makes this entire publication all-or-nothing for expected input.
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
      this.advanceCachedSegmentGeneration(segmentId);
    }
    for (const [nodeId, node] of nextChangedNodesById) {
      this.cachedNodesById.set(nodeId, node);
    }
    return changedSegmentIds;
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
    this.advanceCachedSegmentGeneration(segmentId);
    return true;
  }

  private abortPendingFullSegmentNodeFetch(segmentId: bigint, message: string) {
    const pendingEntry = this.pendingFullSegmentNodeFetches.get(segmentId);
    if (pendingEntry === undefined) return false;
    pendingEntry.abortController.abort(new DOMException(message, "AbortError"));
    this.pendingFullSegmentNodeFetches.delete(segmentId);
    return true;
  }

  private getCurrentCachedSegmentGeneration(segmentId: bigint) {
    return Math.max(
      this.fullSegmentNodeGenerationFloor,
      this.fullSegmentNodeGenerations.get(segmentId) ?? 0,
    );
  }

  private advanceCachedSegmentGeneration(segmentId: bigint) {
    const revision = ++this.fullSegmentNodeGenerationClock;
    this.fullSegmentNodeGenerations.set(segmentId, revision);
    return revision;
  }

  evictInactive(activeSegmentIdSet: Set<bigint>) {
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
          "spatial skeleton full-segment inspection request evicted for inactive segment",
        )
      ) {
        // There may not have been a cache entry to delete, but eviction is
        // still an explicit invalidation of this fetch's publication fence.
        this.advanceCachedSegmentGeneration(segmentId);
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
                `Spatial skeleton ${segmentId} full-segment request timed out.`,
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
          // If abort/deadline wins the race, the source may still resolve or
          // reject later because not every implementation observes its
          // signal. Keep that detached outcome observed.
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
            const mappedNode = normalizeSkeletonNode(fetchedNode);
            if (mappedNode === undefined) continue;
            normalizedNodes.push(mappedNode);
          }
          normalizedNodes.sort((a, b) => bigintCompare(a.nodeId, b.nodeId));
          if (
            this.getCurrentCachedSegmentGeneration(segmentId) ===
              fetchGeneration &&
            pendingFetch.promise !== undefined &&
            this.pendingFullSegmentNodeFetches.get(segmentId)?.promise ===
              pendingFetch.promise
          ) {
            this.downloadTarget.publishAuthoritativeReadSnapshots(
              new Map([[segmentId, normalizedNodes]]),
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

  clear() {
    this.fullSegmentNodeGenerationFloor = ++this.fullSegmentNodeGenerationClock;
    this.fullSegmentNodeGenerations.clear();
    for (const segmentId of this.pendingFullSegmentNodeFetches.keys()) {
      this.abortPendingFullSegmentNodeFetch(
        segmentId,
        "stale spatial skeleton full-segment inspection request",
      );
    }
    this.fullSegmentNodeCache.clear();
    this.cachedNodesById.clear();
  }
}
