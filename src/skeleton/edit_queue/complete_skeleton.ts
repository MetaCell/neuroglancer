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
 * @file Stores complete skeletons as immutable values whose edits, splits,
 * merges and renumberings share nodes with their source instead of copying
 * them.
 */

import type { SkeletonNode, SkeletonVector } from "#src/skeleton/api.js";

export type CompleteSkeletonNodeChanges = Readonly<
  Partial<Omit<SkeletonNode, "nodeId">>
>;

export type CompleteSkeletonNodePatch =
  | {
      readonly kind: "update";
      readonly nodeId: bigint;
      readonly changes: CompleteSkeletonNodeChanges;
    }
  | {
      readonly kind: "insert";
      readonly node: SkeletonNode;
    }
  | {
      readonly kind: "delete";
      readonly nodeId: bigint;
    };

export interface CompleteSkeletonNodeOverride {
  readonly nodeId: bigint;
  readonly changes: CompleteSkeletonNodeChanges;
}

export interface CompleteSkeletonMergeComponent {
  readonly skeleton: CompleteSkeleton;
  /** Given to every node of this component without a patch per node. */
  readonly segmentId?: bigint;
}

export interface CompleteSkeletonSplit {
  readonly selected: CompleteSkeleton;
  readonly remainder: CompleteSkeleton;
}

interface NodeView {
  readonly nodeCount: number;
  getNode(nodeId: bigint): SkeletonNode | undefined;
  forEachNode(callback: (node: SkeletonNode) => void): void;
}

const COMPLETE_SKELETON_NODE_VIEW_REBASE_DEPTH = 64;

export interface CompleteSkeletonRemapping {
  /** Parent references are remapped too. */
  readonly nodeIds?: ReadonlyMap<bigint, bigint>;
  readonly segmentIds?: ReadonlyMap<bigint, bigint>;
}

// Not frozen: V8 boxes each coordinate of a frozen number array.
function cloneSkeletonVector(value: SkeletonVector): SkeletonVector {
  return Array.from(value);
}

function cloneNode(node: SkeletonNode): SkeletonNode {
  const copy: SkeletonNode = {
    ...node,
    position: cloneSkeletonVector(node.position),
  };
  return Object.freeze(copy);
}

function updateNode(
  node: SkeletonNode,
  changes: CompleteSkeletonNodeChanges,
): SkeletonNode {
  if (Object.hasOwn(changes, "position") && changes.position === undefined) {
    throw new Error("A complete skeleton node position cannot be undefined.");
  }
  return Object.freeze({
    ...node,
    ...changes,
    nodeId: node.nodeId,
    position:
      changes.position === undefined
        ? node.position
        : cloneSkeletonVector(changes.position),
  });
}

class FlatNodeView implements NodeView {
  readonly nodeCount: number;
  // Built on the first lookup, because most skeletons are only read in order.
  private nodeById: Map<bigint, SkeletonNode> | undefined;

  constructor(readonly nodes: readonly SkeletonNode[]) {
    this.nodeCount = nodes.length;
  }

  getNode(nodeId: bigint) {
    if (this.nodeById === undefined) {
      this.nodeById = new Map();
      for (const node of this.nodes) this.nodeById.set(node.nodeId, node);
    }
    return this.nodeById.get(nodeId);
  }

  forEachNode(callback: (node: SkeletonNode) => void) {
    for (const node of this.nodes) callback(node);
  }
}

/** Reads in order from a materialized array and looks nodes up in its source. */
class MaterializedNodeView implements NodeView {
  readonly nodeCount: number;

  constructor(
    private readonly nodes: readonly SkeletonNode[],
    readonly source: NodeView,
  ) {
    this.nodeCount = nodes.length;
  }

  getNode(nodeId: bigint) {
    return this.source.getNode(nodeId);
  }

  forEachNode(callback: (node: SkeletonNode) => void) {
    for (const node of this.nodes) callback(node);
  }
}

class PatchNodeView implements NodeView {
  readonly nodeCount: number;
  readonly patchedNodeById = new Map<bigint, SkeletonNode | undefined>();
  readonly insertedNodeIds: readonly bigint[];

  constructor(
    readonly source: NodeView,
    patches: readonly CompleteSkeletonNodePatch[],
  ) {
    const insertedNodeIds: bigint[] = [];
    const insertedNodeIdSet = new Set<bigint>();

    for (const patch of patches) {
      const nodeId = patch.kind === "insert" ? patch.node.nodeId : patch.nodeId;
      const currentNode = this.patchedNodeById.has(nodeId)
        ? this.patchedNodeById.get(nodeId)
        : source.getNode(nodeId);
      switch (patch.kind) {
        case "update":
          if (currentNode === undefined) {
            throw new Error(
              `Cannot update missing complete skeleton node ${nodeId}.`,
            );
          }
          this.patchedNodeById.set(
            nodeId,
            updateNode(currentNode, patch.changes),
          );
          break;
        case "insert":
          if (currentNode !== undefined) {
            throw new Error(
              `Cannot insert duplicate complete skeleton node ${nodeId}.`,
            );
          }
          this.patchedNodeById.set(nodeId, cloneNode(patch.node));
          if (!source.getNode(nodeId) && !insertedNodeIdSet.has(nodeId)) {
            insertedNodeIdSet.add(nodeId);
            insertedNodeIds.push(nodeId);
          }
          break;
        case "delete":
          if (currentNode === undefined) {
            throw new Error(
              `Cannot delete missing complete skeleton node ${nodeId}.`,
            );
          }
          this.patchedNodeById.set(nodeId, undefined);
          break;
      }
    }

    let nodeCount = source.nodeCount;
    for (const [nodeId, patchedNode] of this.patchedNodeById) {
      const sourceHasNode = source.getNode(nodeId) !== undefined;
      if (sourceHasNode && patchedNode === undefined) --nodeCount;
      if (!sourceHasNode && patchedNode !== undefined) ++nodeCount;
    }
    this.nodeCount = nodeCount;
    this.insertedNodeIds = Object.freeze(insertedNodeIds);
  }

  getNode(nodeId: bigint) {
    return this.patchedNodeById.has(nodeId)
      ? this.patchedNodeById.get(nodeId)
      : this.source.getNode(nodeId);
  }

  /**
   * Folds every patch layer down to the first view that is not a patch, so a
   * chain of `depth` layers costs one pass over its nodes, not `depth` passes.
   */
  forEachNode(callback: (node: SkeletonNode) => void) {
    const layers: PatchNodeView[] = [];
    let base: NodeView = this;
    while (base instanceof PatchNodeView) {
      layers.push(base);
      base = base.source;
    }
    const baseNodeOverrides = new Map<bigint, SkeletonNode | undefined>();
    // Keeps the order in which nodes absent from `base` were inserted.
    const insertedNodes = new Map<bigint, SkeletonNode>();
    for (let index = layers.length - 1; index >= 0; --index) {
      const { patchedNodeById, insertedNodeIds } = layers[index];
      const insertedHere = new Set(insertedNodeIds);
      for (const [nodeId, node] of patchedNodeById) {
        if (insertedHere.has(nodeId)) continue;
        if (!insertedNodes.has(nodeId)) {
          baseNodeOverrides.set(nodeId, node);
        } else if (node === undefined) {
          insertedNodes.delete(nodeId);
        } else {
          insertedNodes.set(nodeId, node);
        }
      }
      for (const nodeId of insertedNodeIds) {
        const node = patchedNodeById.get(nodeId);
        if (node !== undefined) insertedNodes.set(nodeId, node);
      }
    }
    base.forEachNode((baseNode) => {
      if (!baseNodeOverrides.has(baseNode.nodeId)) {
        callback(baseNode);
        return;
      }
      const patchedNode = baseNodeOverrides.get(baseNode.nodeId);
      if (patchedNode !== undefined) callback(patchedNode);
    });
    for (const node of insertedNodes.values()) callback(node);
  }
}

interface MembershipPartition {
  readonly selectedNodeIds: ReadonlySet<bigint>;
}

class MembershipNodeView implements NodeView {
  readonly nodeCount: number;

  constructor(
    private readonly source: NodeView,
    private readonly partition: MembershipPartition,
    private readonly selectMembers: boolean,
  ) {
    this.nodeCount = selectMembers
      ? partition.selectedNodeIds.size
      : source.nodeCount - partition.selectedNodeIds.size;
  }

  private includes(nodeId: bigint) {
    return this.partition.selectedNodeIds.has(nodeId) === this.selectMembers;
  }

  getNode(nodeId: bigint) {
    return this.includes(nodeId) ? this.source.getNode(nodeId) : undefined;
  }

  forEachNode(callback: (node: SkeletonNode) => void) {
    this.source.forEachNode((node) => {
      if (this.includes(node.nodeId)) callback(node);
    });
  }
}

/** Checks ids for collisions eagerly but remaps each node on first read. */
class RemapNodeView implements NodeView {
  readonly nodeCount: number;
  private readonly sourceNodeIdByRemappedNodeId = new Map<bigint, bigint>();
  private readonly remappedNodeBySourceNodeId = new Map<bigint, SkeletonNode>();
  private readonly nodeIdRemappings: ReadonlyMap<bigint, bigint>;
  private readonly segmentIdRemappings: ReadonlyMap<bigint, bigint>;

  constructor(
    private readonly source: NodeView,
    remappings: CompleteSkeletonRemapping,
  ) {
    // A caller may still mutate a Map it passed as a ReadonlyMap.
    this.nodeIdRemappings = new Map(remappings.nodeIds);
    this.segmentIdRemappings = new Map(remappings.segmentIds);
    this.nodeCount = source.nodeCount;
    for (const [sourceNodeId, remappedNodeId] of this.nodeIdRemappings) {
      if (
        sourceNodeId === remappedNodeId ||
        source.getNode(sourceNodeId) === undefined
      ) {
        continue;
      }
      const previousSourceNodeId =
        this.sourceNodeIdByRemappedNodeId.get(remappedNodeId) ??
        (source.getNode(remappedNodeId) !== undefined &&
        this.remapNodeId(remappedNodeId) === remappedNodeId
          ? remappedNodeId
          : undefined);
      if (previousSourceNodeId !== undefined) {
        throw new Error(
          `Cannot remap complete skeleton nodes ${sourceNodeId} and ${previousSourceNodeId} to duplicate node ${remappedNodeId}.`,
        );
      }
      this.sourceNodeIdByRemappedNodeId.set(remappedNodeId, sourceNodeId);
    }
  }

  /** Whether any node of `source` gets a new node id or segment id. */
  static changes(
    source: NodeView,
    getSegmentIds: () => ReadonlySet<bigint>,
    remappings: CompleteSkeletonRemapping,
  ) {
    for (const [sourceNodeId, remappedNodeId] of remappings.nodeIds ?? []) {
      if (
        sourceNodeId !== remappedNodeId &&
        source.getNode(sourceNodeId) !== undefined
      ) {
        return true;
      }
    }
    for (const [sourceSegmentId, remappedSegmentId] of remappings.segmentIds ??
      []) {
      if (
        sourceSegmentId !== remappedSegmentId &&
        getSegmentIds().has(sourceSegmentId)
      ) {
        return true;
      }
    }
    return false;
  }

  private remapNodeId(nodeId: bigint) {
    return this.nodeIdRemappings.get(nodeId) ?? nodeId;
  }

  private resolveNode(node: SkeletonNode) {
    const nodeId = this.remapNodeId(node.nodeId);
    const parentNodeId =
      node.parentNodeId === undefined
        ? undefined
        : this.remapNodeId(node.parentNodeId);
    const segmentId =
      this.segmentIdRemappings.get(node.segmentId) ?? node.segmentId;
    if (
      nodeId === node.nodeId &&
      parentNodeId === node.parentNodeId &&
      segmentId === node.segmentId
    ) {
      return node;
    }
    let remappedNode = this.remappedNodeBySourceNodeId.get(node.nodeId);
    if (remappedNode === undefined) {
      remappedNode = cloneNode({
        ...node,
        nodeId,
        parentNodeId,
        segmentId,
      });
      this.remappedNodeBySourceNodeId.set(node.nodeId, remappedNode);
    }
    return remappedNode;
  }

  getNode(nodeId: bigint) {
    const sourceNodeId =
      this.sourceNodeIdByRemappedNodeId.get(nodeId) ??
      (this.remapNodeId(nodeId) === nodeId ? nodeId : undefined);
    if (sourceNodeId === undefined) return undefined;
    const node = this.source.getNode(sourceNodeId);
    return node === undefined ? undefined : this.resolveNode(node);
  }

  forEachNode(callback: (node: SkeletonNode) => void) {
    this.source.forEachNode((node) => callback(this.resolveNode(node)));
  }
}

interface NormalizedMergeComponent {
  readonly nodeView: NodeView;
  readonly segmentId?: bigint;
  readonly remappedNodeById: Map<bigint, SkeletonNode>;
}

class MergeNodeView implements NodeView {
  readonly nodeCount: number;
  private readonly componentIndexByNodeId = new Map<bigint, number>();

  constructor(
    private readonly components: readonly NormalizedMergeComponent[],
  ) {
    let nodeCount = 0;
    components.forEach((component, componentIndex) => {
      nodeCount += component.nodeView.nodeCount;
      component.nodeView.forEachNode((node) => {
        if (this.componentIndexByNodeId.has(node.nodeId)) {
          throw new Error(
            `Cannot merge complete skeletons containing duplicate node ${node.nodeId}.`,
          );
        }
        this.componentIndexByNodeId.set(node.nodeId, componentIndex);
      });
    });
    this.nodeCount = nodeCount;
  }

  private resolveNode(component: NormalizedMergeComponent, node: SkeletonNode) {
    const { segmentId } = component;
    if (segmentId === undefined || segmentId === node.segmentId) return node;
    let remappedNode = component.remappedNodeById.get(node.nodeId);
    if (remappedNode === undefined) {
      remappedNode = Object.freeze({ ...node, segmentId });
      component.remappedNodeById.set(node.nodeId, remappedNode);
    }
    return remappedNode;
  }

  getNode(nodeId: bigint) {
    const componentIndex = this.componentIndexByNodeId.get(nodeId);
    if (componentIndex === undefined) return undefined;
    const component = this.components[componentIndex];
    const node = component.nodeView.getNode(nodeId);
    return node === undefined ? undefined : this.resolveNode(component, node);
  }

  forEachNode(callback: (node: SkeletonNode) => void) {
    for (const component of this.components) {
      component.nodeView.forEachNode((node) =>
        callback(this.resolveNode(component, node)),
      );
    }
  }
}

export class CompleteSkeleton {
  private materializedNodes: readonly SkeletonNode[] | undefined;
  private materializationBuildCountValue = 0;
  private nodeViewDepth: number;
  private segmentIdsValue: ReadonlySet<bigint> | undefined;

  private constructor(
    private nodeView: NodeView,
    nodeViewDepth: number,
    materializedNodes?: readonly SkeletonNode[],
  ) {
    this.nodeViewDepth = nodeViewDepth;
    if (materializedNodes !== undefined) {
      this.materializedNodes = materializedNodes;
      this.materializationBuildCountValue = 1;
    }
  }

  static create(nodes: readonly SkeletonNode[]) {
    const nodeIds = new Set<bigint>();
    const copiedNodes: SkeletonNode[] = [];
    for (const node of nodes) {
      if (nodeIds.has(node.nodeId)) {
        throw new Error(
          `Complete skeleton contains duplicate node ${node.nodeId}.`,
        );
      }
      nodeIds.add(node.nodeId);
      copiedNodes.push(cloneNode(node));
    }
    const frozenNodes = Object.freeze(copiedNodes);
    return new CompleteSkeleton(new FlatNodeView(frozenNodes), 0, frozenNodes);
  }

  /** Bounds view chains even if no skeleton is ever materialized. */
  private prepareForDerivation() {
    if (this.nodeViewDepth >= COMPLETE_SKELETON_NODE_VIEW_REBASE_DEPTH) {
      this.materialize();
    }
  }

  static patch(
    source: CompleteSkeleton,
    patches: readonly CompleteSkeletonNodePatch[],
  ) {
    source.prepareForDerivation();
    return new CompleteSkeleton(
      new PatchNodeView(source.nodeView, patches),
      source.nodeViewDepth + 1,
    );
  }

  static split(
    source: CompleteSkeleton,
    selectedNodeIds: Iterable<bigint>,
  ): CompleteSkeletonSplit {
    source.prepareForDerivation();
    const selectedNodeIdSet = new Set(selectedNodeIds);
    for (const nodeId of selectedNodeIdSet) {
      if (source.nodeView.getNode(nodeId) === undefined) {
        throw new Error(
          `Cannot select missing complete skeleton node ${nodeId} for a split view.`,
        );
      }
    }
    const partition: MembershipPartition = {
      selectedNodeIds: selectedNodeIdSet,
    };
    return {
      selected: new CompleteSkeleton(
        new MembershipNodeView(source.nodeView, partition, true),
        source.nodeViewDepth + 1,
      ),
      remainder: new CompleteSkeleton(
        new MembershipNodeView(source.nodeView, partition, false),
        source.nodeViewDepth + 1,
      ),
    };
  }

  static merge(
    components: readonly CompleteSkeletonMergeComponent[],
    options: {
      overrides?: readonly CompleteSkeletonNodeOverride[];
    } = {},
  ) {
    if (components.length === 0) {
      throw new Error(
        "A complete skeleton merge requires at least one component.",
      );
    }
    for (const { skeleton } of components) skeleton.prepareForDerivation();
    const normalizedComponents = components.map(({ skeleton, segmentId }) => ({
      nodeView: skeleton.nodeView,
      segmentId,
      remappedNodeById: new Map<bigint, SkeletonNode>(),
    }));
    let nodeView: NodeView = new MergeNodeView(normalizedComponents);
    const overrides = options.overrides ?? [];
    if (overrides.length !== 0) {
      nodeView = new PatchNodeView(
        nodeView,
        overrides.map(({ nodeId, changes }) => ({
          kind: "update" as const,
          nodeId,
          changes,
        })),
      );
    }
    return new CompleteSkeleton(
      nodeView,
      Math.max(...components.map(({ skeleton }) => skeleton.nodeViewDepth)) +
        1 +
        (overrides.length === 0 ? 0 : 1),
    );
  }

  /** Returns `source` itself when no id of it changes. */
  static remap(
    source: CompleteSkeleton,
    remappings: CompleteSkeletonRemapping,
  ) {
    if (
      !RemapNodeView.changes(
        source.nodeView,
        () => source.getSegmentIds(),
        remappings,
      )
    ) {
      return source;
    }
    source.prepareForDerivation();
    return new CompleteSkeleton(
      new RemapNodeView(source.nodeView, remappings),
      source.nodeViewDepth + 1,
    );
  }

  get nodeCount() {
    return this.nodeView.nodeCount;
  }

  private getSegmentIds() {
    if (this.segmentIdsValue === undefined) {
      const segmentIds = new Set<bigint>();
      this.nodeView.forEachNode(({ segmentId }) => segmentIds.add(segmentId));
      this.segmentIdsValue = segmentIds;
    }
    return this.segmentIdsValue;
  }

  /** At most 1. */
  get materializationCount() {
    return this.materializationBuildCountValue;
  }

  /** Reads without materializing. */
  getNode(nodeId: bigint) {
    return this.nodeView.getNode(nodeId);
  }

  forEachNode(callback: (node: SkeletonNode) => void) {
    this.nodeView.forEachNode(callback);
  }

  /**
   * The ids of nodes that may differ from `other`, or `undefined` unless both
   * are patches of one shared view.
   */
  getChangedNodeIds(other: CompleteSkeleton): ReadonlySet<bigint> | undefined {
    const otherPatchPath: PatchNodeView[] = [];
    const otherPatchDepthByView = new Map<NodeView, number>();
    for (let otherView = other.nodeView; ;) {
      if (otherView instanceof MaterializedNodeView) {
        otherView = otherView.source;
      }
      otherPatchDepthByView.set(otherView, otherPatchPath.length);
      if (!(otherView instanceof PatchNodeView)) break;
      otherPatchPath.push(otherView);
      otherView = otherView.source;
    }
    const patchPath: PatchNodeView[] = [];
    for (let view = this.nodeView; ;) {
      if (view instanceof MaterializedNodeView) view = view.source;
      const otherPatchDepth = otherPatchDepthByView.get(view);
      if (otherPatchDepth !== undefined) {
        patchPath.push(...otherPatchPath.slice(0, otherPatchDepth));
        const nodeIds = new Set<bigint>();
        for (const patch of patchPath) {
          for (const nodeId of patch.patchedNodeById.keys()) {
            nodeIds.add(nodeId);
          }
        }
        return nodeIds;
      }
      if (!(view instanceof PatchNodeView)) return undefined;
      patchPath.push(view);
      view = view.source;
    }
  }

  /** Every call returns the same array. */
  materialize(): readonly SkeletonNode[] {
    if (this.materializedNodes === undefined) {
      const nodes: SkeletonNode[] = [];
      this.nodeView.forEachNode((node) => nodes.push(node));
      if (nodes.length !== this.nodeView.nodeCount) {
        throw new Error(
          `Complete skeleton node view expected ${this.nodeView.nodeCount} nodes but produced ${nodes.length}.`,
        );
      }
      this.materializedNodes = Object.freeze(nodes);
      this.materializationBuildCountValue = 1;
      if (this.nodeViewDepth < COMPLETE_SKELETON_NODE_VIEW_REBASE_DEPTH) {
        this.nodeView = new MaterializedNodeView(
          this.materializedNodes,
          this.nodeView,
        );
      }
    }
    if (this.nodeViewDepth >= COMPLETE_SKELETON_NODE_VIEW_REBASE_DEPTH) {
      // The flat view reuses the returned array, so callers see no change.
      this.nodeView = new FlatNodeView(this.materializedNodes);
      this.nodeViewDepth = 0;
    }
    return this.materializedNodes;
  }
}

export function createCompleteSkeleton(nodes: readonly SkeletonNode[]) {
  return CompleteSkeleton.create(nodes);
}

export function patchCompleteSkeleton(
  source: CompleteSkeleton,
  patches: readonly CompleteSkeletonNodePatch[],
) {
  return CompleteSkeleton.patch(source, patches);
}

export function splitCompleteSkeleton(
  source: CompleteSkeleton,
  selectedNodeIds: Iterable<bigint>,
) {
  return CompleteSkeleton.split(source, selectedNodeIds);
}

export function mergeCompleteSkeletons(
  components: readonly CompleteSkeletonMergeComponent[],
  options: {
    overrides?: readonly CompleteSkeletonNodeOverride[];
  } = {},
) {
  return CompleteSkeleton.merge(components, options);
}

export function remapCompleteSkeleton(
  source: CompleteSkeleton,
  remappings: CompleteSkeletonRemapping,
) {
  return CompleteSkeleton.remap(source, remappings);
}
