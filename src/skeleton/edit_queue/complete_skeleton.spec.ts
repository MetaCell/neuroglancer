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

import type { SkeletonNode } from "#src/skeleton/api.js";
import {
  createCompleteSkeleton,
  mergeCompleteSkeletons,
  patchCompleteSkeleton,
  remapCompleteSkeleton,
  splitCompleteSkeleton,
} from "#src/skeleton/edit_queue/complete_skeleton.js";
import {
  getSkeletonNodeConfidence,
  getSkeletonNodeRadius,
} from "#src/skeleton/node_attributes.js";

function makeNode(
  nodeId: bigint,
  segmentId: bigint,
  parentNodeId?: bigint,
): SkeletonNode {
  return {
    nodeId,
    segmentId,
    parentNodeId,
    position: new Float32Array([
      Number(nodeId),
      Number(nodeId) + 1,
      Number(nodeId) + 2,
    ]),
    attributes: { confidence: [5] },
  };
}

describe("complete skeletons", () => {
  it("a skeleton does not change when the caller later edits its input array", () => {
    const input = [makeNode(1n, 10n), makeNode(2n, 10n, 1n)];
    const skeleton = createCompleteSkeleton(input);
    const first = skeleton.materialize();

    (input[0].position as Float32Array)[0] = 999;
    input[0] = { ...input[0], attributes: { confidence: [100] } };
    input.pop();

    expect(skeleton.nodeCount).toBe(2);
    expect(first).toBe(skeleton.materialize());
    expect(skeleton.materializationCount).toBe(1);
    expect(first[0].position[0]).toBe(1);
    expect(getSkeletonNodeConfidence(first[0])).toBe(5);
  });

  it("a skeleton returns the same frozen nodes from every read", () => {
    const skeleton = createCompleteSkeleton([
      makeNode(1n, 10n),
      makeNode(2n, 10n, 1n),
    ]);

    const nodes = skeleton.materialize();

    expect(Object.isFrozen(nodes)).toBe(true);
    for (const node of nodes) {
      expect(Object.isFrozen(node)).toBe(true);
    }
    expect(skeleton.getNode(2n)).toBe(nodes[1]);
    expect(skeleton.materialize()).toBe(nodes);
  });

  it("an edit shares unchanged nodes with its source and leaves the source unchanged", () => {
    const base = createCompleteSkeleton([
      makeNode(1n, 10n),
      makeNode(2n, 10n, 1n),
      makeNode(3n, 10n, 2n),
    ]);
    const patched = patchCompleteSkeleton(base, [
      { kind: "update", nodeId: 2n, changes: { attributes: { radius: [12] } } },
      { kind: "delete", nodeId: 3n },
      { kind: "insert", node: makeNode(4n, 10n, 2n) },
    ]);

    expect(patched.nodeCount).toBe(3);
    expect(patched.materializationCount).toBe(0);
    expect(getSkeletonNodeRadius(patched.getNode(2n)!)).toBe(12);
    expect(patched.getNode(3n)).toBeUndefined();
    expect(patched.getNode(4n)?.parentNodeId).toBe(2n);
    expect(patched.materializationCount).toBe(0);

    const result = patched.materialize();
    expect(result.map(({ nodeId }) => nodeId)).toEqual([1n, 2n, 4n]);
    expect(result[0]).toBe(base.getNode(1n));
    expect(result[1]).not.toBe(base.getNode(2n));
    expect(getSkeletonNodeRadius(base.getNode(2n)!)).toBeUndefined();
    expect(result).toBe(patched.materialize());
    expect(patched.materializationCount).toBe(1);
  });

  it("both sides of a split list their own nodes without copying the skeleton", () => {
    const base = createCompleteSkeleton([
      makeNode(1n, 10n),
      makeNode(2n, 10n, 1n),
      makeNode(3n, 10n, 2n),
      makeNode(4n, 10n, 3n),
    ]);
    const { selected, remainder } = splitCompleteSkeleton(base, [3n, 4n]);

    expect(selected.nodeCount).toBe(2);
    expect(remainder.nodeCount).toBe(2);
    expect(selected.materializationCount).toBe(0);
    expect(remainder.materializationCount).toBe(0);

    const selectedNodes = selected.materialize();
    const remainderNodes = remainder.materialize();
    expect(selectedNodes.map(({ nodeId }) => nodeId)).toEqual([3n, 4n]);
    expect(remainderNodes.map(({ nodeId }) => nodeId)).toEqual([1n, 2n]);
    expect(selectedNodes[0]).toBe(base.getNode(3n));
    expect(remainderNodes[0]).toBe(base.getNode(1n));
    expect(base.materializationCount).toBe(1);
  });

  it("a merged skeleton holds both parts, joined at the chosen nodes", () => {
    const first = createCompleteSkeleton([
      makeNode(1n, 99n),
      makeNode(2n, 99n, 1n),
    ]);
    const second = createCompleteSkeleton([
      makeNode(3n, 20n),
      makeNode(4n, 20n, 3n),
    ]);
    const merged = mergeCompleteSkeletons(
      [
        { skeleton: first, segmentId: 99n },
        { skeleton: second, segmentId: 99n },
      ],
      {
        overrides: [
          { nodeId: 3n, changes: { parentNodeId: 2n } },
          { nodeId: 4n, changes: { description: "path override" } },
        ],
      },
    );

    expect(merged.nodeCount).toBe(4);
    expect(merged.materializationCount).toBe(0);
    expect(merged.getNode(3n)).toMatchObject({
      nodeId: 3n,
      segmentId: 99n,
      parentNodeId: 2n,
    });
    expect(merged.materializationCount).toBe(0);

    const nodes = merged.materialize();
    expect(nodes.map(({ nodeId }) => nodeId)).toEqual([1n, 2n, 3n, 4n]);
    expect(nodes.every(({ segmentId }) => segmentId === 99n)).toBe(true);
    expect(nodes[0]).toBe(first.getNode(1n));
    expect(nodes[3].description).toBe("path override");
    expect(first.materializationCount).toBe(1);
    expect(second.materializationCount).toBe(1);
    expect(merged.materialize()).toBe(nodes);
    expect(merged.materializationCount).toBe(1);
  });

  it("reading the latest edit builds no node list for earlier edits", () => {
    const base = createCompleteSkeleton([
      makeNode(1n, 10n),
      makeNode(2n, 10n, 1n),
    ]);
    const radiusEdit = patchCompleteSkeleton(base, [
      { kind: "update", nodeId: 1n, changes: { attributes: { radius: [8] } } },
    ]);
    const descriptionEdit = patchCompleteSkeleton(radiusEdit, [
      { kind: "update", nodeId: 1n, changes: { description: "after" } },
    ]);

    const nodes = descriptionEdit.materialize();
    expect(nodes[0]).toMatchObject({
      attributes: { radius: [8] },
      description: "after",
    });
    expect(nodes[1]).toBe(base.getNode(2n));
    expect(radiusEdit.materializationCount).toBe(0);
    expect(descriptionEdit.materializationCount).toBe(1);
  });

  it("renumbered nodes and skeletons keep their parents, even if the caller changes the ID map later", () => {
    const base = createCompleteSkeleton([
      makeNode(1n, 10n),
      makeNode(2n, 10n, 1n),
      makeNode(3n, 20n, 2n),
    ]);
    const patched = patchCompleteSkeleton(base, [
      { kind: "update", nodeId: 3n, changes: { attributes: { radius: [7] } } },
    ]);
    const nodeIds = new Map([[2n, 12n]]);
    const segmentIds = new Map([
      [10n, 110n],
      [20n, 120n],
    ]);
    const remapped = remapCompleteSkeleton(patched, {
      nodeIds,
      segmentIds,
    });

    nodeIds.set(3n, 13n);
    segmentIds.set(10n, 999n);

    expect(remapped.nodeCount).toBe(3);
    expect(remapped.materializationCount).toBe(0);
    expect(remapped.getNode(2n)).toBeUndefined();
    expect(remapped.getNode(12n)).toMatchObject({
      nodeId: 12n,
      segmentId: 110n,
      parentNodeId: 1n,
    });
    expect(remapped.getNode(3n)).toMatchObject({
      nodeId: 3n,
      segmentId: 120n,
      parentNodeId: 12n,
      attributes: { radius: [7] },
    });
    expect(remapped.materializationCount).toBe(0);
    expect(patched.materializationCount).toBe(0);

    const nodes = remapped.materialize();
    expect(nodes.map(({ nodeId }) => nodeId)).toEqual([1n, 12n, 3n]);
    expect(nodes.map(({ segmentId }) => segmentId)).toEqual([110n, 110n, 120n]);
    expect(remapped.materializationCount).toBe(1);
    expect(patched.materializationCount).toBe(0);
    expect(base.materializationCount).toBe(1);
  });

  it("refuses to renumber two nodes to the same ID", () => {
    const base = createCompleteSkeleton([
      makeNode(1n, 10n),
      makeNode(2n, 10n, 1n),
    ]);

    expect(() =>
      remapCompleteSkeleton(base, {
        nodeIds: new Map([[1n, 2n]]),
      }),
    ).toThrow(/nodes 1 and 2.*duplicate node 2/);
    expect(base.materializationCount).toBe(1);
  });

  it("after several edits, a node deleted and added again comes last, and an added node keeps its place when it changes", () => {
    let skeleton = createCompleteSkeleton([
      makeNode(1n, 10n),
      makeNode(2n, 10n, 1n),
      makeNode(3n, 10n, 1n),
    ]);
    skeleton = patchCompleteSkeleton(skeleton, [
      { kind: "insert", node: makeNode(4n, 10n, 1n) },
      { kind: "delete", nodeId: 2n },
    ]);
    skeleton = patchCompleteSkeleton(skeleton, [
      { kind: "insert", node: makeNode(5n, 10n, 1n) },
    ]);
    skeleton = patchCompleteSkeleton(skeleton, [
      { kind: "insert", node: makeNode(2n, 10n, 5n) },
      { kind: "update", nodeId: 4n, changes: { attributes: { radius: [9] } } },
      { kind: "update", nodeId: 3n, changes: { attributes: { radius: [8] } } },
    ]);

    const nodes = skeleton.materialize();
    expect(nodes.map(({ nodeId }) => nodeId)).toEqual([1n, 3n, 4n, 5n, 2n]);
    expect(nodes.map(({ parentNodeId }) => parentNodeId)).toEqual([
      undefined,
      1n,
      1n,
      1n,
      5n,
    ]);
    expect(skeleton.getNode(4n)).toMatchObject({ attributes: { radius: [9] } });
    expect(skeleton.getNode(3n)).toMatchObject({ attributes: { radius: [8] } });
  });

  it("after 4,096 chained edits, reads return the latest value and only every 64th edit builds a node list", () => {
    const base = createCompleteSkeleton([
      makeNode(1n, 10n),
      makeNode(2n, 10n, 1n),
    ]);
    const skeletons = [base];
    for (let edit = 1; edit <= 4096; ++edit) {
      skeletons.push(
        patchCompleteSkeleton(skeletons.at(-1)!, [
          {
            kind: "update",
            nodeId: 1n,
            changes: { attributes: { confidence: [edit] } },
          },
        ]),
      );
    }
    const latest = skeletons.at(-1)!;

    expect(getSkeletonNodeConfidence(latest.getNode(1n)!)).toBe(4096);
    const nodes = latest.materialize();
    expect(getSkeletonNodeConfidence(nodes[0])).toBe(4096);
    expect(nodes[1]).toBe(base.getNode(2n));
    const editsWithNodeLists = skeletons
      .slice(1, -1)
      .flatMap((skeleton, index) =>
        skeleton.materializationCount === 0 ? [] : [index + 1],
      );
    expect(editsWithNodeLists).toEqual(
      Array.from({ length: 63 }, (_, index) => (index + 1) * 64),
    );
  });

  it("a skeleton returns the same node objects before and after it is compacted", () => {
    let boundary = createCompleteSkeleton([
      makeNode(1n, 10n),
      makeNode(2n, 10n, 1n),
    ]);
    for (let edit = 1; edit <= 64; ++edit) {
      boundary = patchCompleteSkeleton(boundary, [
        {
          kind: "update",
          nodeId: 1n,
          changes: { attributes: { confidence: [edit] } },
        },
      ]);
    }

    const firstNode = boundary.getNode(1n);
    const unchangedNode = boundary.getNode(2n);
    const nodes = boundary.materialize();

    expect(boundary.getNode(1n)).toBe(firstNode);
    expect(boundary.getNode(2n)).toBe(unchangedNode);
    expect(nodes[0]).toBe(firstNode);
    expect(boundary.materialize()).toBe(nodes);

    const child = patchCompleteSkeleton(boundary, [
      { kind: "update", nodeId: 2n, changes: { attributes: { radius: [8] } } },
    ]);
    expect(child.getNode(1n)).toBe(firstNode);
    expect(boundary.materialize()).toBe(nodes);
    expect(boundary.getNode(1n)).toBe(nodes[0]);
  });

  it("renumbering, splitting and merging a long-edited skeleton keep its parents", () => {
    let skeleton = createCompleteSkeleton([
      makeNode(1n, 10n),
      makeNode(2n, 10n, 1n),
      makeNode(3n, 10n, 2n),
    ]);
    for (let edit = 1; edit <= 63; ++edit) {
      skeleton = patchCompleteSkeleton(skeleton, [
        {
          kind: "update",
          nodeId: 3n,
          changes: { attributes: { confidence: [edit] } },
        },
      ]);
    }
    const remapped = remapCompleteSkeleton(skeleton, {
      nodeIds: new Map([
        [1n, 101n],
        [2n, 102n],
        [3n, 103n],
      ]),
      segmentIds: new Map([[10n, 110n]]),
    });
    const remappedNodes = remapped.materialize();
    expect(remappedNodes).toMatchObject([
      { nodeId: 101n, segmentId: 110n, parentNodeId: undefined },
      { nodeId: 102n, segmentId: 110n, parentNodeId: 101n },
      {
        nodeId: 103n,
        segmentId: 110n,
        parentNodeId: 102n,
        attributes: { confidence: [63] },
      },
    ]);

    const { selected, remainder } = splitCompleteSkeleton(remapped, [
      102n,
      103n,
    ]);
    const merged = mergeCompleteSkeletons([
      { skeleton: remainder },
      { skeleton: selected },
    ]);
    expect(merged.materialize()).toEqual(remappedNodes);
    expect(remapped.materialize()).toBe(remappedNodes);
  });

  it("an edit after a merge keeps the merged position and earlier edits", () => {
    let source = createCompleteSkeleton([makeNode(1n, 10n)]);
    for (let edit = 1; edit <= 62; ++edit) {
      source = patchCompleteSkeleton(source, [
        {
          kind: "update",
          nodeId: 1n,
          changes: { attributes: { confidence: [edit] } },
        },
      ]);
    }
    const merged = mergeCompleteSkeletons([{ skeleton: source }], {
      overrides: [
        { nodeId: 1n, changes: { position: Object.freeze([7, 7, 7]) } },
      ],
    });
    expect(merged.materializationCount).toBe(0);

    const child = patchCompleteSkeleton(merged, [
      { kind: "update", nodeId: 1n, changes: { description: "after merge" } },
    ]);

    expect(merged.materializationCount).toBe(1);
    expect(child.getNode(1n)).toMatchObject({
      attributes: { confidence: [62] },
      position: [7, 7, 7],
      description: "after merge",
    });
  });

  it("refuses duplicate nodes, edits to missing nodes, and merges that share a node", () => {
    expect(() =>
      createCompleteSkeleton([makeNode(1n, 10n), makeNode(1n, 10n)]),
    ).toThrow(/duplicate node 1/);

    const first = createCompleteSkeleton([makeNode(1n, 10n)]);
    expect(() =>
      patchCompleteSkeleton(first, [
        {
          kind: "update",
          nodeId: 2n,
          changes: { attributes: { radius: [1] } },
        },
      ]),
    ).toThrow(/update missing.*2/);
    expect(() => splitCompleteSkeleton(first, [2n])).toThrow(
      /missing.*2.*split view/,
    );

    const duplicate = createCompleteSkeleton([makeNode(1n, 20n)]);
    expect(() =>
      mergeCompleteSkeletons([{ skeleton: first }, { skeleton: duplicate }]),
    ).toThrow(/merge.*duplicate node 1/);
  });
});
