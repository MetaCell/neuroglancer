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
import type { CompleteSkeleton } from "#src/skeleton/edit_queue/complete_skeleton.js";
import { createCompleteSkeleton } from "#src/skeleton/edit_queue/complete_skeleton.js";
import type {
  SpatialSkeletonQueueInputRequirement,
  SpatialSkeletonQueueSegmentInput,
} from "#src/skeleton/edit_queue/queue_input.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { resolveSkeletonParents } from "#src/skeleton/topology.js";
import { bigintCompare } from "#src/util/bigint.js";
import { PromiseConcurrencyLimiter } from "#src/util/promise_concurrency_limiter.js";
import { NullarySignal } from "#src/util/signal.js";

/** `undefined` means not cached. `[]` means a skeleton known to have no nodes. */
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
    // A spread would pass each edge as an argument and overflow the stack.
    for (const edge of fragment.edges) edges.push(edge);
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
const MAX_CONCURRENT_FULL_SEGMENT_NODE_FETCHES = 8;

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

  get latest() {
    return this.latestGeneration;
  }
}

/** Routes finished downloads and eviction through an edit session. */
export interface CompleteSkeletonStoreEditHook {
  /** Stores a download only if its segment still has `expectedGeneration`. */
  showDownload(
    segmentId: bigint,
    nodes: readonly SkeletonNode[],
    expectedGeneration: number,
  ): void;
  /** Segments that eviction keeps although no view shows them. */
  retainedSegmentIds(): Iterable<bigint>;
}

/** Keeps its skeleton through eviction until it is released or the skeleton changes. */
export interface SpatialSkeletonInputReference extends SpatialSkeletonQueueSegmentInput {
  /** False once released or once the skeleton's generation advances. */
  isCurrent(): boolean;
  release(): void;
}

interface PendingSkeletonDownload {
  readonly promise: Promise<readonly SkeletonNode[]>;
  readonly abortController: AbortController;
  /** While it has an owner, the download starts first and survives eviction and replacement by a local change. */
  readonly downloadOwners: Set<object>;
  hasUnownedConsumer: boolean;
}

/** Valid while no generation has advanced since it was staged. */
export interface CompleteSkeletonStagedChanges {
  readonly expectedGenerationClock: number;
  /** `undefined` removes a skeleton. */
  readonly changedSkeletons: ReadonlyMap<bigint, CompleteSkeleton | undefined>;
  /** Their downloads are cancelled even when an edit awaits them. */
  readonly retiredSegmentIds: ReadonlySet<bigint>;
  /** Set when the only changed skeleton differs from the stored one in these nodes alone. */
  readonly changedNodeIds: ReadonlySet<bigint> | undefined;
}

export class CompleteSkeletonStore {
  readonly changed = new NullarySignal();
  private completeSkeletons = new Map<bigint, CompleteSkeleton>();
  private readonly generations = new SkeletonGenerations();
  private pendingFullSegmentNodeFetches = new Map<
    bigint,
    PendingSkeletonDownload
  >();
  private readonly inputReferences = new Map<
    bigint,
    Set<SpatialSkeletonInputReference>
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
  private editHook: CompleteSkeletonStoreEditHook | undefined;

  setEditHook(editHook: CompleteSkeletonStoreEditHook | undefined) {
    this.editHook = editHook;
  }

  private get isEmpty() {
    return (
      this.completeSkeletons.size === 0 &&
      this.pendingFullSegmentNodeFetches.size === 0 &&
      this.cachedNodesById.size === 0
    );
  }

  getSegmentNodes(segmentId: bigint): readonly SkeletonNode[] | undefined {
    return this.completeSkeletons.get(segmentId)?.materialize();
  }

  /** Advances when a skeleton changes or is invalidated, whether or not it is cached. */
  getSegmentGeneration(segmentId: bigint) {
    if (segmentId === 0n) {
      throw new RangeError(`Invalid spatial skeleton segment id: ${segmentId}`);
    }
    return this.generations.get(segmentId);
  }

  getSnapshot(segmentId: bigint): CompleteSkeleton | undefined {
    return this.completeSkeletons.get(segmentId);
  }

  getNode(nodeId: bigint) {
    return this.cachedNodesById.get(nodeId);
  }

  get generationClock() {
    return this.generations.latest;
  }

  /** Returns `undefined` if the skeleton is not loaded or lacks the required node. */
  tryAcquireInputReference(
    requirement: SpatialSkeletonQueueInputRequirement,
  ): SpatialSkeletonInputReference | undefined {
    const { segmentId, nodeId } = requirement;
    if (nodeId === 0n) {
      throw new RangeError(`Invalid spatial skeleton node id: ${nodeId}`);
    }
    const generation = this.getSegmentGeneration(segmentId);
    const skeleton = this.completeSkeletons.get(segmentId);
    if (skeleton === undefined) return undefined;
    if (nodeId !== undefined && skeleton.getNode(nodeId) === undefined) {
      return undefined;
    }
    let references = this.inputReferences.get(segmentId);
    if (references === undefined) {
      references = new Set();
      this.inputReferences.set(segmentId, references);
    }
    let released = false;
    const reference: SpatialSkeletonInputReference = Object.freeze({
      segmentId,
      skeleton,
      generation,
      isCurrent: () =>
        !released && this.generations.get(segmentId) === generation,
      release: () => {
        if (released) return;
        released = true;
        const segmentReferences = this.inputReferences.get(segmentId);
        if (
          segmentReferences?.delete(reference) &&
          segmentReferences.size === 0
        ) {
          this.inputReferences.delete(segmentId);
        }
      },
    });
    references.add(reference);
    return reference;
  }

  /** Returns `undefined` if a segment no longer has its expected generation. */
  stageChanges(
    skeletons: ReadonlyMap<bigint, CompleteSkeleton | undefined>,
    retiredSegmentIds: ReadonlySet<bigint>,
    expectedGenerations: ReadonlyMap<bigint, number>,
  ): CompleteSkeletonStagedChanges | undefined {
    for (const segmentId of skeletons.keys()) {
      if (
        expectedGenerations.get(segmentId) !== this.generations.get(segmentId)
      ) {
        return undefined;
      }
    }
    const changedSkeletons = new Map<bigint, CompleteSkeleton | undefined>();
    for (const [segmentId, skeleton] of skeletons) {
      // A retired segment advances its generation even when absent, to reject older downloads.
      if (
        retiredSegmentIds.has(segmentId) ||
        skeleton !== this.completeSkeletons.get(segmentId)
      ) {
        changedSkeletons.set(segmentId, skeleton);
      }
    }
    const changedNodeIds = this.getChangedNodeIds(
      changedSkeletons,
      retiredSegmentIds,
    );
    const nextSegmentIdByNodeId = new Map<bigint, bigint>();
    for (const [segmentId, skeleton] of changedSkeletons) {
      const nodes = skeleton?.materialize() ?? [];
      const nodesToValidate =
        changedNodeIds === undefined
          ? nodes
          : [...changedNodeIds].flatMap(
              (nodeId) => skeleton?.getNode(nodeId) ?? [],
            );
      for (const node of nodesToValidate) {
        if (node.nodeId === 0n) {
          throw new RangeError(
            `Invalid spatial skeleton node id: ${node.nodeId}`,
          );
        }
        if (node.segmentId !== segmentId) {
          throw new Error(
            `Complete skeleton for segment ${segmentId} contains node ${node.nodeId} of segment ${node.segmentId}.`,
          );
        }
        const otherSegmentId =
          nextSegmentIdByNodeId.get(node.nodeId) ??
          this.cachedNodesById.get(node.nodeId)?.segmentId;
        if (
          otherSegmentId !== undefined &&
          otherSegmentId !== segmentId &&
          (nextSegmentIdByNodeId.has(node.nodeId) ||
            !changedSkeletons.has(otherSegmentId))
        ) {
          throw new Error(
            `Spatial skeleton node ${node.nodeId} is present in both segment ${otherSegmentId} and segment ${segmentId}.`,
          );
        }
        nextSegmentIdByNodeId.set(node.nodeId, segmentId);
      }
    }
    return {
      expectedGenerationClock: this.generations.latest,
      changedSkeletons,
      retiredSegmentIds,
      changedNodeIds,
    };
  }

  private getChangedNodeIds(
    changedSkeletons: ReadonlyMap<bigint, CompleteSkeleton | undefined>,
    retiredSegmentIds: ReadonlySet<bigint>,
  ) {
    if (changedSkeletons.size !== 1) return undefined;
    const [[segmentId, skeleton]] = changedSkeletons;
    const previousSkeleton = this.completeSkeletons.get(segmentId);
    if (
      skeleton === undefined ||
      previousSkeleton === undefined ||
      retiredSegmentIds.has(segmentId)
    ) {
      return undefined;
    }
    return skeleton.getChangedNodeIds(previousSkeleton);
  }

  /** Every generation advance also advances the clock. */
  canApply(staged: CompleteSkeletonStagedChanges) {
    return this.generations.latest === staged.expectedGenerationClock;
  }

  /** Requires `canApply`. Does not dispatch `changed`. */
  apply(staged: CompleteSkeletonStagedChanges) {
    const { changedSkeletons, changedNodeIds } = staged;
    if (changedNodeIds !== undefined) {
      // Every other node is the same object in both skeletons, so its cache entry stays.
      const [[segmentId, skeleton]] = changedSkeletons;
      const previousSkeleton = this.completeSkeletons.get(segmentId)!;
      for (const nodeId of changedNodeIds) {
        const previousNode = previousSkeleton.getNode(nodeId);
        if (
          previousNode !== undefined &&
          this.cachedNodesById.get(nodeId) === previousNode
        ) {
          this.cachedNodesById.delete(nodeId);
        }
        const node = skeleton!.getNode(nodeId);
        if (node !== undefined) this.cachedNodesById.set(nodeId, node);
      }
      this.completeSkeletons.set(segmentId, skeleton!);
      this.generations.advance(segmentId);
      return;
    }
    for (const segmentId of changedSkeletons.keys()) {
      for (const node of this.getSegmentNodes(segmentId) ?? []) {
        if (this.cachedNodesById.get(node.nodeId) === node) {
          this.cachedNodesById.delete(node.nodeId);
        }
      }
    }
    for (const [segmentId, skeleton] of changedSkeletons) {
      if (skeleton === undefined) {
        this.completeSkeletons.delete(segmentId);
      } else {
        this.completeSkeletons.set(segmentId, skeleton);
        for (const node of skeleton.materialize()) {
          this.cachedNodesById.set(node.nodeId, node);
        }
      }
      this.generations.advance(segmentId);
    }
  }

  /** Aborts the downloads of the segments that applied changes replaced. */
  finishApply(staged: CompleteSkeletonStagedChanges) {
    for (const segmentId of staged.changedSkeletons.keys()) {
      const retired = staged.retiredSegmentIds.has(segmentId);
      this.abortPendingFullSegmentNodeFetch(
        segmentId,
        retired
          ? "complete skeleton download of a retired skeleton"
          : "complete skeleton download replaced by an edit",
        { keepOwned: !retired },
      );
    }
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
      const nodes: SkeletonNode[] = [];
      for (const node of inputNodes) {
        if (node.nodeId === 0n) {
          throw new RangeError(
            `Invalid spatial skeleton node id: ${node.nodeId}`,
          );
        }
        nodes.push(
          node.segmentId === segmentId ? node : { ...node, segmentId },
        );
      }
      replacements.set(segmentId, { nodes });
    }
    const changedSegmentIds = this.applyCachedSegmentNodeReplacements(
      replacements,
      options,
    );
    if (changedSegmentIds.length === 0) return false;
    this.changed.dispatch();
    return true;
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
          this.generations.get(segmentId)
        ) {
          return [];
        }
      }
    }

    const changedSegmentIds: bigint[] = [];
    for (const [segmentId, replacement] of replacements) {
      if (
        !cachedSegmentNodesEqual(
          this.getSegmentNodes(segmentId),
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

    // Validate every replacement before changing either cache.
    const nextSegmentIdByNodeId = new Map<bigint, bigint>();
    for (const segmentId of changedSegmentIds) {
      for (const node of replacements.get(segmentId)!.nodes ?? []) {
        const changedOwner = nextSegmentIdByNodeId.get(node.nodeId);
        if (changedOwner !== undefined) {
          throw new Error(
            `Spatial skeleton node ${node.nodeId} is present in both segment ${changedOwner} and segment ${segmentId}.`,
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
        nextSegmentIdByNodeId.set(node.nodeId, segmentId);
      }
    }
    const nextSkeletons = new Map<bigint, CompleteSkeleton | undefined>();
    for (const segmentId of changedSegmentIds) {
      const { nodes } = replacements.get(segmentId)!;
      nextSkeletons.set(
        segmentId,
        nodes === undefined ? undefined : createCompleteSkeleton(nodes),
      );
    }

    for (const segmentId of changedSegmentIds) {
      this.abortPendingFullSegmentNodeFetch(
        segmentId,
        "complete skeleton download replaced by a local change",
        { keepOwned: true },
      );
    }
    // Compare identity to keep a newer entry if an invariant broke elsewhere.
    for (const segmentId of changedSegmentIds) {
      for (const node of this.getSegmentNodes(segmentId) ?? []) {
        if (this.cachedNodesById.get(node.nodeId) === node) {
          this.cachedNodesById.delete(node.nodeId);
        }
      }
    }
    for (const [segmentId, skeleton] of nextSkeletons) {
      if (skeleton === undefined) {
        this.completeSkeletons.delete(segmentId);
        continue;
      }
      this.completeSkeletons.set(segmentId, skeleton);
      for (const node of skeleton.materialize()) {
        this.cachedNodesById.set(node.nodeId, node);
      }
    }
    for (const segmentId of changedSegmentIds) {
      this.generations.advance(segmentId);
    }
    return changedSegmentIds;
  }

  private deleteCachedSegment(segmentId: bigint) {
    const previousSkeleton = this.completeSkeletons.get(segmentId);
    if (previousSkeleton === undefined) return false;
    for (const node of previousSkeleton.materialize()) {
      if (this.cachedNodesById.get(node.nodeId) === node) {
        this.cachedNodesById.delete(node.nodeId);
      }
    }

    this.completeSkeletons.delete(segmentId);
    this.generations.advance(segmentId);
    return true;
  }

  private abortPendingFullSegmentNodeFetch(
    segmentId: bigint,
    message: string,
    options: { readonly keepOwned: boolean } = { keepOwned: false },
  ) {
    const pendingEntry = this.pendingFullSegmentNodeFetches.get(segmentId);
    if (
      pendingEntry === undefined ||
      (options.keepOwned && pendingEntry.downloadOwners.size !== 0)
    ) {
      return false;
    }
    pendingEntry.abortController.abort(new DOMException(message, "AbortError"));
    this.pendingFullSegmentNodeFetches.delete(segmentId);
    return true;
  }

  /** Aborts each download whose last owner this was, unless a display also awaits it. */
  releaseDownloadOwner(owner: object) {
    let released = false;
    for (const [
      segmentId,
      pendingEntry,
    ] of this.pendingFullSegmentNodeFetches) {
      if (!pendingEntry.downloadOwners.delete(owner)) continue;
      released = true;
      if (
        pendingEntry.downloadOwners.size === 0 &&
        !pendingEntry.hasUnownedConsumer
      ) {
        this.abortPendingFullSegmentNodeFetch(
          segmentId,
          "complete skeleton download no longer awaited",
        );
      }
    }
    return released;
  }

  // Does not dispatch `changed`: evicted skeletons are not displayed.
  evictInactive(activeSegmentIds: Iterable<bigint>) {
    const activeSegmentIdSet = new Set(activeSegmentIds);
    for (const segmentId of this.editHook?.retainedSegmentIds() ?? []) {
      activeSegmentIdSet.add(segmentId);
    }
    for (const [segmentId, references] of this.inputReferences) {
      for (const reference of references) {
        if (reference.isCurrent()) {
          activeSegmentIdSet.add(segmentId);
        } else {
          // A stale reference must not keep a newer skeleton.
          references.delete(reference);
        }
      }
      if (references.size === 0) this.inputReferences.delete(segmentId);
    }
    let changed = false;
    for (const segmentId of this.completeSkeletons.keys()) {
      if (activeSegmentIdSet.has(segmentId)) continue;
      changed = this.deleteCachedSegment(segmentId) || changed;
    }
    for (const [
      segmentId,
      pendingEntry,
    ] of this.pendingFullSegmentNodeFetches) {
      if (
        activeSegmentIdSet.has(segmentId) ||
        pendingEntry.downloadOwners.size !== 0
      ) {
        continue;
      }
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

  /** `owner` keeps the download, also one it joins, until `releaseDownloadOwner`. */
  async fetchSegmentNodes(
    skeletonLayer: SpatiallyIndexedSkeletonLayer,
    segmentId: bigint,
    options: { readonly owner?: object } = {},
  ): Promise<readonly SkeletonNode[]> {
    const cached = this.getSegmentNodes(segmentId);
    if (cached !== undefined) {
      return cached;
    }
    const { owner } = options;
    const pendingEntry = this.pendingFullSegmentNodeFetches.get(segmentId);
    if (pendingEntry !== undefined) {
      if (owner === undefined) {
        pendingEntry.hasUnownedConsumer = true;
      } else {
        pendingEntry.downloadOwners.add(owner);
      }
      return pendingEntry.promise;
    }
    const skeletonSource = skeletonLayer.fragmentSource;
    if (skeletonSource === undefined) {
      throw new Error(
        "The active spatial skeleton source does not expose full skeleton inspection.",
      );
    }
    const fetchGeneration = this.getSegmentGeneration(segmentId);
    const abortController = new AbortController();
    const pendingFetch: {
      promise?: Promise<readonly SkeletonNode[]>;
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
            const mappedNode = normalizeSkeletonNode(fetchedNode);
            if (mappedNode === undefined) continue;
            normalizedNodes.push(mappedNode);
          }
          normalizedNodes.sort((a, b) => bigintCompare(a.nodeId, b.nodeId));
          if (
            this.generations.get(segmentId) === fetchGeneration &&
            pendingFetch.promise !== undefined &&
            this.pendingFullSegmentNodeFetches.get(segmentId)?.promise ===
              pendingFetch.promise
          ) {
            if (this.editHook === undefined) {
              this.replaceSegmentNodes([[segmentId, normalizedNodes]], {
                expectedGenerations: new Map([[segmentId, fetchGeneration]]),
              });
            } else {
              this.editHook.showDownload(
                segmentId,
                normalizedNodes,
                fetchGeneration,
              );
            }
            return this.getSegmentNodes(segmentId) ?? normalizedNodes;
          }
          return normalizedNodes;
        },
        {
          signal: abortController.signal,
          isPrioritized: () => {
            const entry = this.pendingFullSegmentNodeFetches.get(segmentId);
            return (
              entry !== undefined &&
              entry.promise === pendingFetch.promise &&
              entry.downloadOwners.size !== 0
            );
          },
        },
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
      downloadOwners: new Set(owner === undefined ? [] : [owner]),
      hasUnownedConsumer: owner === undefined,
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
    this.completeSkeletons.clear();
    this.cachedNodesById.clear();
    this.inputReferences.clear();
    if (heldData) this.changed.dispatch();
    return heldData;
  }
}
