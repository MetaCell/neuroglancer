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
  patchCompleteSkeleton,
  remapCompleteSkeleton,
} from "#src/skeleton/edit_queue/complete_skeleton.js";
import type { SpatialSkeletonEditForwardDelta } from "#src/skeleton/edit_queue/complete_skeleton_edits.js";
import {
  applySpatialSkeletonEditDelta,
  CompleteSkeletonSet,
  remapCompleteSkeletonSet,
} from "#src/skeleton/edit_queue/complete_skeleton_edits.js";
import type {
  SpatialSkeletonLogicalNodeHandle,
  SpatialSkeletonLogicalSegmentHandle,
} from "#src/skeleton/edit_queue/logical_id_map.js";
import {
  SpatialSkeletonLogicalIdMap,
  spatialSkeletonLogicalNode,
  spatialSkeletonLogicalSegment,
} from "#src/skeleton/edit_queue/logical_id_map.js";
import {
  getSkeletonNodeConfidence,
  getSkeletonNodeRadius,
  isSkeletonNodeTrueEnd,
} from "#src/skeleton/node_attributes.js";
import { bigintCompare } from "#src/util/bigint.js";

function makeNode(
  nodeId: bigint,
  segmentId: bigint,
  parentNodeId?: bigint,
  options: Partial<SkeletonNode> = {},
): SkeletonNode {
  return {
    nodeId,
    segmentId,
    parentNodeId,
    position: [Number(nodeId), Number(nodeId) + 0.25, Number(nodeId) + 0.5],
    attributes: { confidence: [80] },
    ...options,
  };
}

interface Fixture {
  idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>;
  baseline: CompleteSkeletonSet;
  segmentA: SpatialSkeletonLogicalSegmentHandle;
  segmentB: SpatialSkeletonLogicalSegmentHandle;
  segmentC: SpatialSkeletonLogicalSegmentHandle;
  splitSegment: SpatialSkeletonLogicalSegmentHandle;
  nodes: Record<string, SpatialSkeletonLogicalNodeHandle>;
}

// A (10): n1 ── n2 ─┬─ n3
//                   └─ n4
// B (20): n10 ── n11 ── n12
// C (30) and A:split (31) start empty.
function makeFixture(): Fixture {
  const idMap = new SpatialSkeletonLogicalIdMap<bigint, bigint>();
  const segmentA = spatialSkeletonLogicalSegment("A");
  const segmentB = spatialSkeletonLogicalSegment("B");
  const segmentC = spatialSkeletonLogicalSegment("C");
  const splitSegment = spatialSkeletonLogicalSegment("A:split");
  idMap.apply({
    segments: [
      [segmentA, 10n],
      [segmentB, 20n],
      [segmentC, 30n],
      [splitSegment, 31n],
    ],
  });
  const nodes = Object.fromEntries(
    [1, 2, 3, 4, 10, 11, 12, 100, 101, 200].map((id) => [
      `n${id}`,
      spatialSkeletonLogicalNode(`node:${id}`),
    ]),
  );
  idMap.apply({
    nodes: Object.entries(nodes).map(([key, handle]) => [
      handle,
      BigInt(key.slice(1)),
    ]),
  });
  const baseline = new CompleteSkeletonSet([
    {
      segment: segmentA,
      skeleton: createCompleteSkeleton([
        makeNode(1n, 10n),
        makeNode(2n, 10n, 1n),
        makeNode(3n, 10n, 2n),
        makeNode(4n, 10n, 2n),
      ]),
    },
    {
      segment: segmentB,
      skeleton: createCompleteSkeleton([
        makeNode(10n, 20n),
        makeNode(11n, 20n, 10n),
        makeNode(12n, 20n, 11n),
      ]),
    },
  ]);
  return {
    idMap,
    baseline,
    segmentA,
    segmentB,
    segmentC,
    splitSegment,
    nodes,
  };
}

function normalized(preview: CompleteSkeletonSet) {
  return preview.segments
    .map(({ segment, skeleton }) => ({
      segment: segment.logicalId,
      nodes: skeleton
        .materialize()
        .map((value) => ({
          nodeId: value.nodeId,
          segmentId: value.segmentId,
          parentNodeId: value.parentNodeId,
          position: Array.from(value.position),
          radius: getSkeletonNodeRadius(value),
          confidence: getSkeletonNodeConfidence(value),
          description: value.description,
          isTrueEnd: isSkeletonNodeTrueEnd(value),
        }))
        .sort((a, b) => bigintCompare(a.nodeId, b.nodeId)),
    }))
    .sort((a, b) => a.segment.localeCompare(b.segment));
}

function afterManyEdits(
  preview: CompleteSkeletonSet,
  segment: SpatialSkeletonLogicalSegmentHandle,
  nodeId: bigint,
) {
  let skeleton = preview.getSegment(segment)!.skeleton;
  for (let edit = 1; edit < 64; ++edit) {
    skeleton = patchCompleteSkeleton(skeleton, [
      { kind: "update", nodeId, changes: { description: `edit ${edit}` } },
    ]);
  }
  return preview.withChanges([{ segment, skeleton }]);
}

describe("complete skeleton edits", () => {
  it.each<{
    name: string;
    input?: (state: Fixture) => CompleteSkeletonSet;
    delta: (state: Fixture) => SpatialSkeletonEditForwardDelta;
  }>([
    {
      name: "adding a node",
      delta: ({ segmentA, nodes }) => ({
        kind: "add",
        segment: segmentA,
        node: nodes.n100,
        parent: nodes.n3,
        position: [4, 5, 6],
        attributes: { confidence: 88, radius: 2 },
      }),
    },
    {
      name: "adding the first node of a new skeleton",
      delta: ({ segmentC, nodes }) => ({
        kind: "add",
        segment: segmentC,
        node: nodes.n200,
        position: [20, 21, 22],
      }),
    },
    {
      name: "moving a node",
      delta: ({ segmentA, nodes }) => ({
        kind: "move",
        segment: segmentA,
        node: nodes.n3,
        position: [90, 91, 92],
      }),
    },
    {
      name: "deleting a node with children",
      delta: ({ segmentA, nodes }) => ({
        kind: "delete",
        segment: segmentA,
        node: nodes.n2,
      }),
    },
    {
      name: "deleting a leaf",
      delta: ({ segmentA, nodes }) => ({
        kind: "delete",
        segment: segmentA,
        node: nodes.n4,
      }),
    },
    {
      name: "deleting the only node of a skeleton",
      input: ({ baseline, segmentC }) =>
        baseline.withChanges([
          {
            segment: segmentC,
            skeleton: createCompleteSkeleton([makeNode(200n, 30n)]),
          },
        ]),
      delta: ({ segmentC, nodes }) => ({
        kind: "delete",
        segment: segmentC,
        node: nodes.n200,
      }),
    },
    {
      name: "rerooting at a leaf",
      delta: ({ segmentA, nodes }) => ({
        kind: "reroot",
        segment: segmentA,
        node: nodes.n3,
      }),
    },
    {
      name: "rerooting at n2",
      delta: ({ segmentA, nodes }) => ({
        kind: "reroot",
        segment: segmentA,
        node: nodes.n2,
      }),
    },
    {
      name: "changing node attributes",
      delta: ({ segmentA, nodes }) => ({
        kind: "node-attributes",
        segment: segmentA,
        node: nodes.n3,
        changes: {
          radius: 9,
          confidence: 42,
          description: "annotated",
          isTrueEnd: true,
        },
      }),
    },
    {
      name: "splitting",
      delta: ({ segmentA, splitSegment, nodes }) => ({
        kind: "split",
        sourceSegment: segmentA,
        downstreamSegment: splitSegment,
        node: nodes.n2,
      }),
    },
    {
      name: "merging",
      delta: ({ segmentA, segmentB, nodes }) => ({
        kind: "merge",
        firstSegment: segmentA,
        secondSegment: segmentB,
        resultSegment: segmentA,
        firstNode: nodes.n3,
        secondNode: nodes.n12,
      }),
    },
    {
      name: "merging at the root n10",
      delta: ({ segmentA, segmentB, nodes }) => ({
        kind: "merge",
        firstSegment: segmentA,
        secondSegment: segmentB,
        resultSegment: segmentA,
        firstNode: nodes.n3,
        secondNode: nodes.n10,
      }),
    },
    {
      name: "merging into segment B",
      delta: ({ segmentA, segmentB, nodes }) => ({
        kind: "merge",
        firstSegment: segmentA,
        secondSegment: segmentB,
        resultSegment: segmentB,
        firstNode: nodes.n3,
        secondNode: nodes.n12,
      }),
    },
    {
      name: "splitting a long-edited skeleton",
      input: ({ baseline, segmentA }) => afterManyEdits(baseline, segmentA, 1n),
      delta: ({ segmentA, splitSegment, nodes }) => ({
        kind: "split",
        sourceSegment: segmentA,
        downstreamSegment: splitSegment,
        node: nodes.n2,
      }),
    },
    {
      name: "merging a long-edited skeleton",
      input: ({ baseline, segmentA }) => afterManyEdits(baseline, segmentA, 1n),
      delta: ({ segmentA, segmentB, nodes }) => ({
        kind: "merge",
        firstSegment: segmentA,
        secondSegment: segmentB,
        resultSegment: segmentA,
        firstNode: nodes.n3,
        secondNode: nodes.n12,
      }),
    },
  ])(
    "Undo of $name restores the skeleton, and Redo repeats the edit",
    ({ input, delta }) => {
      const state = makeFixture();
      const before = input?.(state) ?? state.baseline;
      const forwardDelta = delta(state);

      const executed = applySpatialSkeletonEditDelta(
        before,
        forwardDelta,
        state.idMap,
      );
      const undone = applySpatialSkeletonEditDelta(
        executed.edit,
        executed.inverseDelta,
        state.idMap,
      );
      const redone = applySpatialSkeletonEditDelta(
        undone.edit,
        forwardDelta,
        state.idMap,
      );

      expect(normalized(undone.edit)).toEqual(normalized(before));
      expect(normalized(redone.edit)).toEqual(normalized(executed.edit));
    },
  );

  it("an edit in one skeleton builds no node list for another", () => {
    const { baseline, idMap, segmentA, segmentB, nodes } = makeFixture();
    const input = baseline.withChanges([
      {
        segment: segmentB,
        skeleton: patchCompleteSkeleton(
          baseline.getSegment(segmentB)!.skeleton,
          [{ kind: "update", nodeId: 11n, changes: { description: "edited" } }],
        ),
      },
    ]);
    const skeletonB = input.getSegment(segmentB)!.skeleton;

    const result = applySpatialSkeletonEditDelta(
      input,
      {
        kind: "add",
        segment: segmentA,
        node: nodes.n100,
        parent: nodes.n3,
        position: [4, 5, 6],
      },
      idMap,
    );

    expect(result.edit.getSegment(segmentB)!.skeleton).toBe(skeletonB);
    expect(skeletonB.materializationCount).toBe(0);
  });

  it("saving new IDs rebuilds only the skeletons that hold them", () => {
    const state = makeFixture();
    const skeletonA = state.baseline.getSegment(state.segmentA)!.skeleton;
    const skeletonB = state.baseline.getSegment(state.segmentB)!.skeleton;

    const nodeSaved = remapCompleteSkeletonSet(
      state.baseline,
      new Map([[1n, 901n]]),
      new Map(),
    );
    expect(
      nodeSaved.getSegment(state.segmentA)!.skeleton.getNode(2n),
    ).toMatchObject({ parentNodeId: 901n });
    expect(nodeSaved.getSegment(state.segmentB)!.skeleton).toBe(skeletonB);

    const segmentSaved = remapCompleteSkeletonSet(
      state.baseline,
      new Map(),
      new Map([[20n, 120n]]),
    );
    expect(
      segmentSaved.getSegment(state.segmentB)!.skeleton.getNode(10n),
    ).toMatchObject({ segmentId: 120n });
    expect(segmentSaved.getSegment(state.segmentA)!.skeleton).toBe(skeletonA);
  });

  it("Undo and Redo of an added node use the ID the server assigned", () => {
    const state = makeFixture();
    const input = afterManyEdits(state.baseline, state.segmentA, 1n);
    const before = normalized(input);
    const forwardDelta = {
      kind: "add",
      segment: state.segmentA,
      node: state.nodes.n100,
      parent: state.nodes.n3,
      position: [40, 41, 42],
    } satisfies SpatialSkeletonEditForwardDelta;
    const executed = applySpatialSkeletonEditDelta(
      input,
      forwardDelta,
      state.idMap,
    );

    const provisionalNodeId = state.idMap.resolveNode(state.nodes.n100)!;
    const savedNodeId = 900n;
    const savedSkeleton = remapCompleteSkeleton(
      executed.edit.getSegment(state.segmentA)!.skeleton,
      { nodeIds: new Map([[provisionalNodeId, savedNodeId]]) },
    );
    state.idMap.bindNodes([[state.nodes.n100, savedNodeId]]);
    const savedPreview = executed.edit.withChanges([
      { segment: state.segmentA, skeleton: savedSkeleton },
    ]);
    const afterSave = normalized(savedPreview);
    expect(
      savedPreview.getSegment(state.segmentA)?.skeleton?.getNode(savedNodeId),
    ).toMatchObject({ parentNodeId: 3n, position: [40, 41, 42] });

    const undone = applySpatialSkeletonEditDelta(
      savedPreview,
      executed.inverseDelta,
      state.idMap,
    );
    expect(normalized(undone.edit)).toEqual(before);
    expect(
      undone.edit.getSegment(state.segmentA)?.skeleton?.getNode(savedNodeId),
    ).toBeUndefined();

    const redone = applySpatialSkeletonEditDelta(
      undone.edit,
      forwardDelta,
      state.idMap,
    );
    expect(normalized(redone.edit)).toEqual(afterSave);
    expect(
      redone.edit.getSegment(state.segmentA)?.skeleton?.getNode(savedNodeId),
    ).toBeDefined();
  });

  it.each([
    {
      name: "branch",
      cutNodeId: 2n,
      remainderIds: [1n, 5n, 6n],
      downstreamIds: [2n, 3n, 4n, 7n],
    },
    {
      name: "leaf",
      cutNodeId: 4n,
      remainderIds: [1n, 2n, 3n, 5n, 6n, 7n],
      downstreamIds: [4n],
    },
  ])(
    "splitting at a $name moves its subtree to the new skeleton and leaves other branches unchanged",
    ({ cutNodeId, remainderIds, downstreamIds }) => {
      const { baseline, idMap, segmentA, segmentB, splitSegment, nodes } =
        makeFixture();
      // 1 -> 2 -> {3 -> 7, 4}; 1 -> 5 -> 6.
      const sourceNodes = [
        makeNode(1n, 10n),
        makeNode(2n, 10n, 1n, {
          attributes: { radius: [12], confidence: [72] },
          description: "branch",
        }),
        makeNode(3n, 10n, 2n),
        makeNode(4n, 10n, 2n),
        makeNode(5n, 10n, 1n),
        makeNode(6n, 10n, 5n),
        makeNode(7n, 10n, 3n, {
          attributes: { confidence: [77], true_end: [1] },
        }),
      ];
      const skeleton = createCompleteSkeleton(sourceNodes);
      const input = baseline.withChanges([{ segment: segmentA, skeleton }]);
      const before = normalized(input);
      const idGeneration = idMap.generation;
      const sourceById = new Map(
        sourceNodes.map((value) => [value.nodeId, value]),
      );

      const result = applySpatialSkeletonEditDelta(
        input,
        {
          kind: "split",
          sourceSegment: segmentA,
          downstreamSegment: splitSegment,
          node: nodes[`n${cutNodeId}`],
        },
        idMap,
      );

      expect(result.edit.getSegment(segmentA)!.skeleton.materialize()).toEqual(
        remainderIds.map((id) => sourceById.get(id)!),
      );
      expect(
        result.edit.getSegment(splitSegment)!.skeleton.materialize(),
      ).toEqual(
        downstreamIds.map((id) => ({
          ...sourceById.get(id)!,
          segmentId: idMap.resolveSegment(splitSegment),
          ...(id === cutNodeId ? { parentNodeId: undefined } : {}),
        })),
      );
      expect(result.edit.getSegment(segmentB)!.skeleton).toBe(
        input.getSegment(segmentB)!.skeleton,
      );
      expect(result.edit.segments).toHaveLength(3);
      expect(normalized(input)).toEqual(before);
      expect(idMap.generation).toBe(idGeneration);

      const restored = applySpatialSkeletonEditDelta(
        result.edit,
        result.inverseDelta,
        idMap,
      );
      expect(normalized(restored.edit)).toEqual(before);
    },
  );

  it.each<{
    name: string;
    input?: (state: Fixture) => CompleteSkeletonSet;
    delta: (state: Fixture) => SpatialSkeletonEditForwardDelta;
    error: RegExp;
  }>([
    {
      name: "a split at a node that is not in the skeleton",
      delta: ({ segmentA, splitSegment, nodes }) => ({
        kind: "split",
        sourceSegment: segmentA,
        downstreamSegment: splitSegment,
        node: nodes.n100,
      }),
      error: /not present in the expected segment/,
    },
    {
      name: "a split in a skeleton with a cycle",
      input: ({ baseline, segmentA }) =>
        baseline.withChanges([
          {
            segment: segmentA,
            skeleton: createCompleteSkeleton([
              makeNode(1n, 10n, 3n),
              makeNode(2n, 10n, 1n),
              makeNode(3n, 10n, 2n),
            ]),
          },
        ]),
      delta: ({ segmentA, splitSegment, nodes }) => ({
        kind: "split",
        sourceSegment: segmentA,
        downstreamSegment: splitSegment,
        node: nodes.n2,
      }),
      error: /topology cycle/,
    },
    {
      name: "a child of a true end",
      input: ({ baseline, segmentA }) =>
        baseline.withChanges([
          {
            segment: segmentA,
            skeleton: createCompleteSkeleton([
              makeNode(1n, 10n),
              makeNode(3n, 10n, 1n, { attributes: { true_end: [1] } }),
            ]),
          },
        ]),
      delta: ({ segmentA, nodes }) => ({
        kind: "add",
        segment: segmentA,
        node: nodes.n100,
        parent: nodes.n3,
        position: [1, 2, 3],
      }),
      error: /true end/i,
    },
    {
      name: "deleting a root with children",
      delta: ({ segmentA, nodes }) => ({
        kind: "delete",
        segment: segmentA,
        node: nodes.n1,
      }),
      error: /root node with children/i,
    },
    {
      name: "a split at the root",
      delta: ({ segmentA, splitSegment, nodes }) => ({
        kind: "split",
        sourceSegment: segmentA,
        downstreamSegment: splitSegment,
        node: nodes.n1,
      }),
      error: /split at the root/i,
    },
    {
      name: "a true end that is not a leaf",
      delta: ({ segmentA, nodes }) => ({
        kind: "node-attributes",
        segment: segmentA,
        node: nodes.n2,
        changes: { isTrueEnd: true },
      }),
      error: /leaf nodes/i,
    },
    {
      name: "a merge of a skeleton into itself",
      delta: ({ segmentA, segmentB, nodes }) => ({
        kind: "merge",
        firstSegment: segmentA,
        secondSegment: segmentA,
        resultSegment: segmentB,
        firstNode: nodes.n2,
        secondNode: nodes.n3,
      }),
      error: /itself/i,
    },
    {
      name: "an empty position",
      delta: ({ segmentA, nodes }) => ({
        kind: "move",
        segment: segmentA,
        node: nodes.n2,
        position: [],
      }),
      error: /finite coordinates/i,
    },
    {
      name: "a NaN coordinate",
      delta: ({ segmentA, nodes }) => ({
        kind: "move",
        segment: segmentA,
        node: nodes.n2,
        position: [Number.NaN, 1, 2],
      }),
      error: /finite coordinates/i,
    },
    {
      name: "an infinite coordinate",
      delta: ({ segmentA, nodes }) => ({
        kind: "move",
        segment: segmentA,
        node: nodes.n2,
        position: [1, Number.POSITIVE_INFINITY, 2],
      }),
      error: /finite coordinates/i,
    },
  ])(
    "refuses $name and leaves the skeleton unchanged",
    ({ input, delta, error }) => {
      const state = makeFixture();
      const before = input?.(state) ?? state.baseline;
      const beforeNodes = normalized(before);
      const idGeneration = state.idMap.generation;

      expect(() =>
        applySpatialSkeletonEditDelta(before, delta(state), state.idMap),
      ).toThrow(error);

      expect(normalized(before)).toEqual(beforeNodes);
      expect(state.idMap.generation).toBe(idGeneration);
    },
  );

  it("an edit still applies after the server renumbers its nodes or keeps the other skeleton in a merge", () => {
    const { idMap, segmentA, segmentB, nodes } = makeFixture();
    const resultSegment = spatialSkeletonLogicalSegment("merge:result");
    idMap.bindSegment(resultSegment, 20n);
    // The source kept B, so both logical segments now resolve to 20.
    idMap.apply({
      segments: [
        [segmentA, 20n],
        [segmentB, 20n],
      ],
      nodes: [[nodes.n3, 303n]],
    });
    const baseline = new CompleteSkeletonSet([
      {
        segment: resultSegment,
        skeleton: createCompleteSkeleton([
          makeNode(1n, 20n),
          makeNode(2n, 20n, 1n),
          makeNode(303n, 20n, 2n),
          makeNode(10n, 20n, 303n),
          makeNode(11n, 20n, 10n),
          makeNode(12n, 20n, 11n),
        ]),
      },
    ]);
    const delta: SpatialSkeletonEditForwardDelta = {
      kind: "move",
      segment: segmentA,
      node: nodes.n3,
      position: [7, 8, 9],
    };
    const folded = applySpatialSkeletonEditDelta(baseline, delta, idMap);
    expect(
      folded.edit.getSegment(resultSegment)?.skeleton.getNode(303n)?.position,
    ).toEqual([7, 8, 9]);
  });
});
