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
 * @file Answers topology and list order questions about one skeleton by node ID.
 */

import type { SkeletonEdge, SkeletonNode } from "#src/skeleton/api.js";
import { isSkeletonNodeTrueEnd } from "#src/skeleton/node_attributes.js";
import { bigintCompare } from "#src/util/bigint.js";

export interface SkeletonListSummary {
  readonly matchedNodeCount: number;
  readonly branchCount: number;
}

// Siblings are listed from the lowest value to the highest.
enum ListPriority {
  END,
  BRANCH_POINT,
  REGULAR,
  ROOT,
}

const NO_LOOP_NEIGHBORS: readonly SkeletonNode[] = [];

function pickRandom<T>(items: readonly T[]): T | undefined {
  return items[Math.floor(Math.random() * items.length)];
}

function indexNodes(sourceNodes: readonly SkeletonNode[]) {
  if (sourceNodes.every((node, index) => Number(node.nodeId) === index)) {
    return { nodes: sourceNodes, indexByNodeId: undefined };
  }
  const indexByNodeId = new Map<bigint, number>();
  const nodes: SkeletonNode[] = [];
  for (const node of sourceNodes) {
    if (indexByNodeId.has(node.nodeId)) continue;
    indexByNodeId.set(node.nodeId, nodes.length);
    nodes.push(node);
  }
  return { nodes, indexByNodeId };
}

export class SkeletonNavigationGraph {
  // Without repeated IDs.
  private readonly nodes: readonly SkeletonNode[];
  // Undefined when each node ID is its own index.
  private readonly indexByNodeId: ReadonlyMap<bigint, number> | undefined;
  // -1 for a node without a parent in the skeleton.
  private readonly parentIndexByNode: Int32Array;
  private readonly childOffsets: Int32Array;
  private readonly childIndices: Int32Array;
  // Holds the node with the lowest ID if every node has a parent.
  private readonly rootIndices: readonly number[];
  private readonly loopNeighborsByNodeId: ReadonlyMap<
    bigint,
    readonly SkeletonNode[]
  >;
  private listOrder: Int32Array | undefined;

  constructor(
    sourceNodes: readonly SkeletonNode[],
    loopEdges: readonly SkeletonEdge[] = [],
  ) {
    const { nodes, indexByNodeId } = indexNodes(sourceNodes);
    this.nodes = nodes;
    this.indexByNodeId = indexByNodeId;
    this.parentIndexByNode = this.findParents();
    const { childOffsets, childIndices } = this.groupChildren();
    this.childOffsets = childOffsets;
    this.childIndices = childIndices;
    this.rootIndices = this.findRoots();
    this.loopNeighborsByNodeId = this.groupLoopNeighbors(loopEdges);
  }

  get nodeCount() {
    return this.nodes.length;
  }

  get connectedPartCount() {
    return this.rootIndices.length;
  }

  getNode(nodeId: bigint): SkeletonNode | undefined {
    return this.nodes[this.findIndex(nodeId)];
  }

  getChildCount(nodeId: bigint): number {
    return this.countChildren(this.getIndex(nodeId));
  }

  getLoopNeighbors(nodeId: bigint): readonly SkeletonNode[] {
    return this.loopNeighborsByNodeId.get(nodeId) ?? NO_LOOP_NEIGHBORS;
  }

  getRoot(): SkeletonNode {
    if (this.rootIndices.length === 0) {
      throw new Error("The loaded skeleton does not contain a root node.");
    }
    return this.nodes[this.rootIndices[0]];
  }

  getParent(nodeId: bigint): SkeletonNode | undefined {
    return this.nodes[this.parentIndexByNode[this.getIndex(nodeId)]];
  }

  getRandomChild(nodeId: bigint): SkeletonNode | undefined {
    const childIndex = pickRandom(this.getChildren(this.getIndex(nodeId)));
    return childIndex === undefined ? undefined : this.nodes[childIndex];
  }

  getBranchStart(nodeId: bigint): SkeletonNode {
    const startIndex = this.getIndex(nodeId);
    let index = startIndex;
    while (true) {
      const parentIndex = this.parentIndexByNode[index];
      if (parentIndex === -1 || parentIndex === startIndex) break;
      index = parentIndex;
      if (this.countChildren(index) > 1) break;
    }
    return this.nodes[index];
  }

  getBranchEnd(nodeId: bigint): SkeletonNode {
    const startIndex = this.getIndex(nodeId);
    const endIndices = this.getChildren(startIndex).map((childIndex) =>
      this.followOnlyChildren(
        childIndex,
        (index) => this.countChildren(index) === 1,
      ),
    );
    const forkIndices = endIndices.filter(
      (index) => this.countChildren(index) > 1,
    );
    const endIndex = pickRandom(
      forkIndices.length > 0 ? forkIndices : endIndices,
    );
    return this.nodes[endIndex ?? startIndex];
  }

  getNextLevelNode(nodeId: bigint): SkeletonNode {
    const startIndex = this.getIndex(nodeId);
    const startNode = this.nodes[startIndex];
    if (
      this.parentIndexByNode[startIndex] === -1 ||
      this.isUnbranched(startIndex)
    ) {
      return startNode;
    }
    const levelByNode = this.computeLevels();
    const level = levelByNode[startIndex];
    if (level === -1) return startNode;
    let firstNode: SkeletonNode | undefined;
    let passedStart = false;
    for (const index of this.getListOrder()) {
      if (levelByNode[index] !== level || !this.endsLevel(index)) continue;
      if (passedStart) return this.nodes[index];
      firstNode ??= this.nodes[index];
      passedStart = index === startIndex;
    }
    return firstNode ?? startNode;
  }

  /** Nearest first. */
  getOpenLeafIds(nodeId: bigint): readonly bigint[] {
    const { nodes, childOffsets, childIndices } = this;
    const startIndex = this.getIndex(nodeId);
    const distanceByNode = new Int32Array(nodes.length).fill(-1);
    distanceByNode[startIndex] = 0;
    const queue = [startIndex];
    const enqueue = (index: number, distance: number) => {
      if (index === -1 || distanceByNode[index] !== -1) return;
      distanceByNode[index] = distance;
      queue.push(index);
    };
    // The loop also visits the nodes that it adds to the queue.
    for (const index of queue) {
      const nextDistance = distanceByNode[index] + 1;
      enqueue(this.parentIndexByNode[index], nextDistance);
      for (
        let offset = childOffsets[index];
        offset < childOffsets[index + 1];
        ++offset
      ) {
        enqueue(childIndices[offset], nextDistance);
      }
    }
    return queue
      .filter(
        (index) =>
          this.countChildren(index) === 0 &&
          !isSkeletonNodeTrueEnd(nodes[index]),
      )
      .sort(
        (a, b) =>
          distanceByNode[a] - distanceByNode[b] || this.compareNodeIds(a, b),
      )
      .map((index) => nodes[index].nodeId);
  }

  /** Visits in list order and counts the nodes for which `visit` returns true. */
  visitNodes(
    visit: (
      node: SkeletonNode,
      childCount: number,
      parentInTree: boolean,
    ) => boolean,
  ): SkeletonListSummary {
    const { nodes, parentIndexByNode } = this;
    const matched = new Uint8Array(nodes.length);
    let matchedNodeCount = 0;
    for (const index of this.getListOrder()) {
      const parentInTree = parentIndexByNode[index] !== -1;
      if (visit(nodes[index], this.countChildren(index), parentInTree)) {
        matched[index] = 1;
        ++matchedNodeCount;
      }
    }
    return { matchedNodeCount, branchCount: this.countBranches(matched) };
  }

  private countBranches(matched: Uint8Array) {
    const { childOffsets, childIndices, parentIndexByNode } = this;
    let branchCount = 0;
    for (let index = 0; index < matched.length; ++index) {
      if (matched[index] === 0) continue;
      const parentIndex = parentIndexByNode[index];
      if (parentIndex === -1 || matched[parentIndex] === 0) ++branchCount;
      let matchedChildCount = 0;
      for (
        let offset = childOffsets[index];
        offset < childOffsets[index + 1];
        ++offset
      ) {
        matchedChildCount += matched[childIndices[offset]];
      }
      branchCount += Math.max(0, matchedChildCount - 1);
    }
    return branchCount;
  }

  private findIndex(nodeId: bigint): number {
    const { indexByNodeId } = this;
    if (indexByNodeId !== undefined) return indexByNodeId.get(nodeId) ?? -1;
    return nodeId >= 0n && nodeId < this.nodes.length ? Number(nodeId) : -1;
  }

  private getIndex(nodeId: bigint): number {
    const index = this.findIndex(nodeId);
    if (index === -1) {
      throw new Error(
        `Node ${nodeId} is not available in the loaded skeleton.`,
      );
    }
    return index;
  }

  private findParents() {
    const { nodes } = this;
    const parentIndexByNode = new Int32Array(nodes.length);
    for (let index = 0; index < nodes.length; ++index) {
      const { parentNodeId } = nodes[index];
      parentIndexByNode[index] =
        parentNodeId === undefined ? -1 : this.findIndex(parentNodeId);
    }
    return parentIndexByNode;
  }

  private groupChildren() {
    const { parentIndexByNode } = this;
    const nodeCount = parentIndexByNode.length;
    const childOffsets = new Int32Array(nodeCount + 1);
    for (const parentIndex of parentIndexByNode) {
      if (parentIndex !== -1) ++childOffsets[parentIndex + 1];
    }
    for (let index = 0; index < nodeCount; ++index) {
      childOffsets[index + 1] += childOffsets[index];
    }
    const childIndices = new Int32Array(childOffsets[nodeCount]);
    const nextOffsetByParent = childOffsets.slice(0, nodeCount);
    for (let index = 0; index < nodeCount; ++index) {
      const parentIndex = parentIndexByNode[index];
      if (parentIndex === -1) continue;
      childIndices[nextOffsetByParent[parentIndex]++] = index;
    }
    return { childOffsets, childIndices };
  }

  private findRoots(): number[] {
    const { nodes, parentIndexByNode } = this;
    const rootIndices: number[] = [];
    let lowestIdIndex = 0;
    for (let index = 0; index < nodes.length; ++index) {
      if (parentIndexByNode[index] === -1) rootIndices.push(index);
      if (nodes[index].nodeId < nodes[lowestIdIndex].nodeId) {
        lowestIdIndex = index;
      }
    }
    if (rootIndices.length === 0 && nodes.length > 0) return [lowestIdIndex];
    return rootIndices.sort((a, b) => this.compareNodeIds(a, b));
  }

  private groupLoopNeighbors(loopEdges: readonly SkeletonEdge[]) {
    const neighborsByNodeId = new Map<bigint, SkeletonNode[]>();
    const addNeighbor = (nodeId: bigint, neighborId: bigint) => {
      const neighbor = this.getNode(neighborId);
      if (neighbor === undefined) return;
      const neighbors = neighborsByNodeId.get(nodeId);
      if (neighbors === undefined) {
        neighborsByNodeId.set(nodeId, [neighbor]);
      } else {
        neighbors.push(neighbor);
      }
    };
    for (const { firstNodeId, secondNodeId } of loopEdges) {
      addNeighbor(firstNodeId, secondNodeId);
      addNeighbor(secondNodeId, firstNodeId);
    }
    for (const neighbors of neighborsByNodeId.values()) {
      neighbors.sort((a, b) => bigintCompare(a.nodeId, b.nodeId));
    }
    return neighborsByNodeId;
  }

  private countChildren(index: number) {
    return this.childOffsets[index + 1] - this.childOffsets[index];
  }

  private isUnbranched(index: number) {
    return (
      this.parentIndexByNode[index] !== -1 &&
      this.countChildren(index) === 1 &&
      !isSkeletonNodeTrueEnd(this.nodes[index])
    );
  }

  // In a parent cycle, a walk that stops at forks can only return to its start.
  private followOnlyChildren(
    startIndex: number,
    continuesFrom: (index: number) => boolean,
  ) {
    let index = startIndex;
    while (continuesFrom(index)) {
      const childIndex = this.childIndices[this.childOffsets[index]];
      if (childIndex === startIndex) break;
      index = childIndex;
    }
    return index;
  }

  private compareNodeIds(a: number, b: number) {
    return bigintCompare(this.nodes[a].nodeId, this.nodes[b].nodeId);
  }

  private getListPriority(index: number): ListPriority {
    const childCount = this.countChildren(index);
    if (childCount === 0 || isSkeletonNodeTrueEnd(this.nodes[index])) {
      return ListPriority.END;
    }
    if (this.parentIndexByNode[index] === -1) return ListPriority.ROOT;
    return childCount > 1 ? ListPriority.BRANCH_POINT : ListPriority.REGULAR;
  }

  private compareInList(a: number, b: number) {
    return (
      this.getListPriority(a) - this.getListPriority(b) ||
      this.compareNodeIds(a, b)
    );
  }

  private getChildren(index: number): number[] {
    return Array.from(
      this.childIndices.subarray(
        this.childOffsets[index],
        this.childOffsets[index + 1],
      ),
    );
  }

  // A branch is placed by the node that ends it, not by its first node.
  private getBranchesInListOrder(forkIndex: number): number[] {
    return this.getChildren(forkIndex)
      .map((startIndex) => ({
        startIndex,
        endIndex: this.followOnlyChildren(startIndex, (index) =>
          this.isUnbranched(index),
        ),
      }))
      .sort((a, b) => this.compareInList(a.endIndex, b.endIndex))
      .map(({ startIndex }) => startIndex);
  }

  private getListOrder(): Int32Array {
    return (this.listOrder ??= this.computeListOrder());
  }

  private computeListOrder(): Int32Array {
    const { nodes, childOffsets, childIndices } = this;
    const listOrder = new Int32Array(nodes.length);
    const listed = new Uint8Array(nodes.length);
    let listedCount = 0;
    const listFrom = (startIndex: number) => {
      const stack = [startIndex];
      while (stack.length > 0) {
        let index = stack.pop()!;
        while (listed[index] === 0) {
          listed[index] = 1;
          listOrder[listedCount++] = index;
          const childCount = this.countChildren(index);
          if (childCount > 1) {
            for (const branch of this.getBranchesInListOrder(index).reverse()) {
              stack.push(branch);
            }
          }
          if (childCount !== 1) break;
          index = childIndices[childOffsets[index]];
        }
      }
    };
    this.rootIndices.forEach(listFrom);
    if (listedCount < nodes.length) {
      // Only nodes in or below a cycle remain.
      Array.from(nodes.keys())
        .filter((index) => listed[index] === 0)
        .sort((a, b) => this.compareInList(a, b))
        .forEach(listFrom);
    }
    return listOrder;
  }

  private endsLevel(index: number) {
    // A root can be unbranched only if every node has a parent.
    return !this.isUnbranched(index) || index === this.rootIndices[0];
  }

  // Unbranched nodes have the level of the node that ends their branch.
  private computeLevels(): Int32Array {
    const { parentIndexByNode } = this;
    // -1 remains for a node that no root reaches.
    const levelByNode = new Int32Array(this.nodes.length).fill(-1);
    for (const index of this.rootIndices) levelByNode[index] = 0;
    for (const index of this.getListOrder()) {
      const parentIndex = parentIndexByNode[index];
      if (levelByNode[index] !== -1 || parentIndex === -1) continue;
      const parentLevel = levelByNode[parentIndex];
      if (parentLevel === -1) continue;
      levelByNode[index] = parentLevel + (this.endsLevel(parentIndex) ? 1 : 0);
    }
    return levelByNode;
  }
}
