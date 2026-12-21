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

import { CatmaidSpatialSkeletonEditCommands } from "#src/datasource/catmaid/spatial_skeleton_edit/command_factories.js";
import type {
  CatmaidEditPlan,
  CatmaidEditTypes,
  CatmaidSpatialSkeletonEditCommand,
} from "#src/datasource/catmaid/spatial_skeleton_edit/edit_planner.js";
import {
  CATMAID_PROVISIONAL_PHYSICAL_ID_POLICY,
  CatmaidEditPlanner,
} from "#src/datasource/catmaid/spatial_skeleton_edit/edit_planner.js";
import type {
  CatmaidEditRequest,
  CatmaidEditRequestResult,
} from "#src/datasource/catmaid/spatial_skeleton_edit/edit_requests.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import {
  SpatialSkeletonActions,
  SpatialSkeletonLogicalIdMap,
  createCompleteSkeleton,
  spatialSkeletonLogicalNode,
  spatialSkeletonLogicalSegment,
} from "#src/skeleton/edit_queue/api.js";
import type {
  SpatialSkeletonEditDelta,
  SpatialSkeletonPreviewHistoryRecipe,
  SpatialSkeletonQueueInput,
  SpatialSkeletonLogicalNodeHandle,
  SpatialSkeletonLogicalSegmentHandle,
} from "#src/skeleton/edit_queue/api.js";
import { bigintCompare } from "#src/util/bigint.js";

type IntentKind = "execute" | "undo" | "redo";

type CommittedAttempt = Readonly<{
  editRequest: CatmaidEditRequest;
  result: CatmaidEditRequestResult;
}>;

function makeIdentities() {
  const idMap = new SpatialSkeletonLogicalIdMap<bigint, bigint>();
  const nodeHandles = new Map<bigint, SpatialSkeletonLogicalNodeHandle>();
  const segmentHandles = new Map<bigint, SpatialSkeletonLogicalSegmentHandle>();
  const getOrCreateNodeHandle = (nodeId: bigint) => {
    let handle =
      nodeHandles.get(nodeId) ?? idMap.findFirstNodes([nodeId]).get(nodeId);
    if (handle === undefined) {
      handle = spatialSkeletonLogicalNode(`authority:${nodeId}`);
      idMap.bindNodes([[handle, nodeId]]);
    }
    nodeHandles.set(nodeId, handle);
    return handle;
  };
  const getOrCreateSegmentHandle = (segmentId: bigint) => {
    let handle =
      segmentHandles.get(segmentId) ?? idMap.findSegments(segmentId)[0];
    if (handle === undefined) {
      handle = spatialSkeletonLogicalSegment(`authority:${segmentId}`);
      idMap.bindSegment(handle, segmentId);
    }
    segmentHandles.set(segmentId, handle);
    return handle;
  };
  return Object.assign(idMap, {
    getOrCreateNodeHandle,
    getOrCreateNodeHandles: (nodeIds: readonly bigint[]) =>
      new Map(nodeIds.map((nodeId) => [nodeId, getOrCreateNodeHandle(nodeId)])),
    getOrCreateSegmentHandle,
  });
}

function makeNode(
  nodeId: number,
  segmentId: number,
  parentNodeId?: number,
  details: Pick<SkeletonNode, "position" | "attributes" | "description"> = {
    position: [0, 0, 0],
  },
): SkeletonNode {
  return Object.freeze({
    nodeId: BigInt(nodeId),
    segmentId: BigInt(segmentId),
    parentNodeId: parentNodeId === undefined ? undefined : BigInt(parentNodeId),
    ...details,
  });
}

function makePlanner(
  nodesBySegment: ReadonlyMap<bigint, readonly SkeletonNode[]>,
) {
  const queueInput: SpatialSkeletonQueueInput = {
    segments: [...nodesBySegment].map(([segmentId, nodes]) => ({
      segmentId,
      skeleton: createCompleteSkeleton(nodes),
      generation: 1,
    })),
  };
  const identities = makeIdentities();
  const planner = new CatmaidEditPlanner(
    identities,
    CATMAID_PROVISIONAL_PHYSICAL_ID_POLICY,
  );
  return { planner, identities, queueInput };
}

function makeCommand(
  action: CatmaidSpatialSkeletonEditCommand["action"],
  label: string,
  payload: CatmaidSpatialSkeletonEditCommand["payload"],
): CatmaidSpatialSkeletonEditCommand {
  return Object.freeze({
    action,
    label,
    payload,
    getQueueInputRequirements: () =>
      Object.freeze({ required: Object.freeze([]) }),
  });
}

function makeExecuteContext(
  intentId: number,
  queueInput: SpatialSkeletonQueueInput,
) {
  return { intentId, kind: "execute" as const, queueInput };
}

function makeHistoryContext(
  intentId: number,
  kind: "undo" | "redo",
  recipe: SpatialSkeletonPreviewHistoryRecipe<CatmaidEditTypes>,
) {
  return { intentId, kind, recipe };
}

function makePlanContext(
  intentId: number,
  kind: IntentKind,
  committedAttempts: readonly CommittedAttempt[],
) {
  return {
    intentId,
    kind,
    committedAttempts: Object.freeze([...committedAttempts]),
  };
}

function commitNextAttempt(
  planner: CatmaidEditPlanner,
  plan: CatmaidEditPlan,
  result: CatmaidEditRequestResult,
  attempts: CommittedAttempt[],
  kind: IntentKind = "execute",
) {
  const next = planner.nextAttempt(plan, makePlanContext(1, kind, attempts));
  if (next === undefined) throw new Error("Expected a CATMAID attempt.");
  const editRequest = next.materializeEditRequest();
  attempts.push(Object.freeze({ editRequest, result }));
  return editRequest;
}

function makeReversedMerge(
  forward: Extract<SpatialSkeletonEditDelta, { kind: "merge" }>,
) {
  return {
    kind: "merge" as const,
    firstSegment: forward.secondSegment,
    secondSegment: forward.firstSegment,
    resultSegment: forward.resultSegment,
    firstNode: forward.secondNode,
    secondNode: forward.firstNode,
  };
}

function requireDelta<Kind extends SpatialSkeletonEditDelta["kind"]>(
  plan: CatmaidEditPlan,
  kind: Kind,
) {
  if (plan.delta.kind !== kind) {
    throw new Error(`Expected a ${kind} delta, not ${plan.delta.kind}.`);
  }
  return plan.delta as Extract<SpatialSkeletonEditDelta, { kind: Kind }>;
}

describe("CatmaidEditPlanner", () => {
  it("a saved move changes no skeleton or node IDs", () => {
    const moved = makeNode(2, 23, 1);
    const { planner, queueInput } = makePlanner(
      new Map([[23n, [makeNode(1, 23), moved]]]),
    );
    const intentPlan = planner.planIntent(
      makeCommand(SpatialSkeletonActions.moveNodes, "Move node", {
        operation: "move-node",
        options: { node: moved, nextPositionInModelSpace: [10, 11, 12] },
      }),
      makeExecuteContext(1, queueInput),
    );

    const attempts: CommittedAttempt[] = [];
    commitNextAttempt(planner, intentPlan.plan, undefined, attempts);
    expect(
      planner.createReconciliation(
        intentPlan.plan,
        makePlanContext(1, "execute", attempts),
      ),
    ).toEqual({
      bindings: { nodes: [], segments: [] },
      retiredResources: [],
    });
  });

  it("refuses an edit whose skeleton has not been loaded", () => {
    const moved = makeNode(2, 23, 1);
    const { planner } = makePlanner(new Map([[23n, [makeNode(1, 23), moved]]]));

    expect(() =>
      planner.planIntent(
        makeCommand(SpatialSkeletonActions.moveNodes, "Move node", {
          operation: "move-node",
          options: { node: moved, nextPositionInModelSpace: [10, 11, 12] },
        }),
        makeExecuteContext(1, { segments: [] }),
      ),
    ).toThrow(/requires admitted complete skeleton 23/);
  });

  it("plans an edit picked before its node's ID changed against the current ID", () => {
    const { planner, identities, queueInput } = makePlanner(
      new Map([[23n, [makeNode(1, 23), makeNode(900, 23, 1)]]]),
    );
    identities.apply({ nodes: [[identities.getOrCreateNodeHandle(2n), 900n]] });

    const intentPlan = planner.planIntent(
      makeCommand(SpatialSkeletonActions.moveNodes, "Move node", {
        operation: "move-node",
        options: {
          node: makeNode(2, 23, 1),
          nextPositionInModelSpace: [10, 11, 12],
        },
      }),
      makeExecuteContext(1, queueInput),
    );

    expect(
      planner
        .nextAttempt(intentPlan.plan, makePlanContext(1, "execute", []))!
        .materializeEditRequest(),
    ).toEqual({
      kind: "move-node",
      request: { nodeId: 900n, position: [10, 11, 12] },
    });
  });

  it("orders CATMAID edits by the skeletons they touch", () => {
    const { planner, queueInput } = makePlanner(
      new Map([
        [11n, [makeNode(101, 11)]],
        [17n, [makeNode(201, 17)]],
        [23n, [makeNode(1, 23), makeNode(2, 23, 1)]],
      ]),
    );
    const intentPlans = [
      planner.planIntent(
        makeCommand(SpatialSkeletonActions.addNodes, "Add node", {
          operation: "add-node",
          options: {
            skeletonId: 23n,
            parentNodeId: 1n,
            positionInModelSpace: [1, 2, 3],
          },
        }),
        makeExecuteContext(1, queueInput),
      ),
      planner.planIntent(
        makeCommand(SpatialSkeletonActions.moveNodes, "Move node", {
          operation: "move-node",
          options: {
            node: makeNode(2, 23, 1),
            nextPositionInModelSpace: [4, 5, 6],
          },
        }),
        makeExecuteContext(2, queueInput),
      ),
      planner.planIntent(
        makeCommand(SpatialSkeletonActions.splitSkeletons, "Split skeleton", {
          operation: "split",
          node: makeNode(2, 23, 1),
        }),
        makeExecuteContext(3, queueInput),
      ),
      planner.planIntent(
        makeCommand(SpatialSkeletonActions.mergeSkeletons, "Merge skeletons", {
          operation: "merge",
          options: {
            firstNode: { nodeId: 101n, segmentId: 11n },
            secondNode: { nodeId: 201n, segmentId: 17n },
          },
        }),
        makeExecuteContext(4, queueInput),
      ),
    ];

    expect(
      intentPlans.map((intentPlan) =>
        intentPlan.logicalResources.map(({ handle }) => handle.logicalId),
      ),
    ).toEqual([
      ["authority:23"],
      ["authority:23"],
      ["authority:23", "intent:3:split-output"],
      ["authority:11", "authority:17", "intent:4:merge-output"],
    ]);
  });

  it("a merge remembers only the paths from its two nodes to their roots, without copying whole skeletons", () => {
    const first = [
      makeNode(100, 11),
      makeNode(101, 11, 100),
      makeNode(102, 11, 100),
    ];
    const second = [
      makeNode(200, 17),
      makeNode(201, 17, 200),
      makeNode(202, 17, 201),
    ];
    const { planner, queueInput } = makePlanner(
      new Map([
        [11n, first],
        [17n, second],
      ]),
    );
    const materializeSpies = queueInput.segments.map(({ skeleton }) =>
      vi.spyOn(skeleton, "materialize"),
    );

    const intentPlan = planner.planIntent(
      makeCommand(SpatialSkeletonActions.mergeSkeletons, "Merge", {
        operation: "merge",
        options: { firstNode: first[1], secondNode: second[1] },
      }),
      makeExecuteContext(1, queueInput),
    );

    const capturedIds = [...intentPlan.plan.captured.nodes.values()]
      .map(({ nodeId }) => nodeId)
      .sort(bigintCompare);
    expect(capturedIds).toEqual([100n, 101n, 200n, 201n]);
    for (const spy of materializeSpies) expect(spy).not.toHaveBeenCalled();
  });

  it.each([
    { case: "CATMAID trims it", input: "  trimmed  ", stored: "trimmed" },
    {
      case: "CATMAID clears a true-end label",
      input: "ends",
      stored: undefined,
    },
  ])(
    "Undo restores the old description and Redo re-sends the one CATMAID stored: $case",
    ({ input, stored }) => {
      const original = makeNode(2, 23, 1, {
        position: [0, 0, 0],
        description: "before",
      });
      const { planner, queueInput } = makePlanner(
        new Map([[23n, [makeNode(1, 23), original]]]),
      );
      const descriptor = makeCommand(
        SpatialSkeletonActions.editNodeDescription,
        "Edit description",
        {
          operation: "description",
          options: { node: original, nextDescription: input },
        },
      );
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const executeAttempts: CommittedAttempt[] = [];
      expect(
        commitNextAttempt(
          planner,
          execute.plan,
          { description: stored },
          executeAttempts,
        ),
      ).toMatchObject({
        kind: "description",
        request: { description: input, previousDescription: "before" },
      });
      const reconciliation = planner.createReconciliation(
        execute.plan,
        makePlanContext(1, "execute", executeAttempts),
      );
      expect(reconciliation.finalizedPreviewDelta).toMatchObject({
        kind: "node-attributes",
        changes: { description: stored },
      });
      const executeDelta = requireDelta(execute.plan, "node-attributes");
      const finalizedPreview = Object.freeze({
        ...execute.preview,
        delta: reconciliation.finalizedPreviewDelta!,
      });
      const inversePreview = Object.freeze({
        kind: "node-attributes" as const,
        segment: executeDelta.segment,
        node: executeDelta.node,
        changes: Object.freeze({ description: "before" }),
      });
      const recipe = {
        plan: execute.plan,
        preview: finalizedPreview,
        inversePreview,
      };

      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", recipe),
      );
      expect(undo.preview.delta).toBe(inversePreview);
      expect(
        commitNextAttempt(
          planner,
          undo.plan,
          { description: "before" },
          [],
          "undo",
        ),
      ).toMatchObject({
        kind: "description",
        request: { description: "before", previousDescription: stored },
      });

      const redo = planner.planIntent(
        descriptor,
        makeHistoryContext(3, "redo", recipe),
      );
      expect(redo.preview.delta).toMatchObject({
        kind: "node-attributes",
        changes: { description: stored },
      });
      expect(
        commitNextAttempt(
          planner,
          redo.plan,
          { description: stored },
          [],
          "redo",
        ),
      ).toMatchObject({
        kind: "description",
        request: { description: stored ?? "", previousDescription: "before" },
      });
    },
  );

  it.each([
    {
      operation: "radius",
      action: SpatialSkeletonActions.editNodeRadius,
      options: { nextRadius: 12 },
      oldChanges: { radius: 4 },
      oldRequest: { radius: 4 },
      newRequest: { radius: 12 },
    },
    {
      operation: "confidence",
      action: SpatialSkeletonActions.editNodeConfidence,
      options: { nextConfidence: 90 },
      oldChanges: { confidence: 80 },
      oldRequest: { confidence: 80 },
      newRequest: { confidence: 90 },
    },
    {
      operation: "true-end",
      action: SpatialSkeletonActions.editNodeTrueEnd,
      options: { nextIsTrueEnd: true },
      oldChanges: { isTrueEnd: false },
      oldRequest: { isTrueEnd: false },
      newRequest: { isTrueEnd: true },
    },
  ] as const)(
    "Undo and Redo of a $operation edit send the old and new values",
    ({ operation, action, options, oldChanges, oldRequest, newRequest }) => {
      const edited = makeNode(2, 23, 1);
      const { planner, queueInput } = makePlanner(
        new Map([[23n, [makeNode(1, 23), edited]]]),
      );
      const descriptor = makeCommand(action, "Edit", {
        operation,
        options: { node: edited, ...options },
      } as CatmaidSpatialSkeletonEditCommand["payload"]);
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const { segment, node } = requireDelta(execute.plan, "node-attributes");
      const recipe = {
        plan: execute.plan,
        preview: execute.preview,
        inversePreview: {
          kind: "node-attributes" as const,
          segment,
          node,
          changes: oldChanges,
        },
      };

      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", recipe),
      );
      const redo = planner.planIntent(
        descriptor,
        makeHistoryContext(3, "redo", recipe),
      );

      expect(
        commitNextAttempt(planner, undo.plan, undefined, [], "undo"),
      ).toEqual({ kind: operation, request: { nodeId: 2n, ...oldRequest } });
      expect(
        commitNextAttempt(planner, redo.plan, undefined, [], "redo"),
      ).toEqual({ kind: operation, request: { nodeId: 2n, ...newRequest } });
    },
  );

  it("refuses to mark the root or a node with children as a true end", () => {
    const nodes = [makeNode(1, 23), makeNode(2, 23, 1), makeNode(3, 23, 2)];
    const { planner, queueInput } = makePlanner(new Map([[23n, nodes]]));
    const markTrueEnd = (node: SkeletonNode) =>
      planner.planIntent(
        makeCommand(SpatialSkeletonActions.editNodeTrueEnd, "True end", {
          operation: "true-end",
          options: { node, nextIsTrueEnd: true },
        }),
        makeExecuteContext(1, queueInput),
      );

    expect(() => markTrueEnd(nodes[0])).toThrow(
      "Cannot set the root node as a true end.",
    );
    expect(() => markTrueEnd(nodes[1])).toThrow(
      "Only leaf nodes can be marked as true ends.",
    );
  });

  it.each([
    ["reroot", 25],
    ["reroot", 100],
    ["merge", 25],
    ["merge", 100],
    ["reversed merge", 25],
    ["reversed merge", 100],
  ] as const)(
    "Undo of a %s restores the old root and its confidence %s at the root's current ID",
    (kind, confidence) => {
      const rootAttributes = { confidence: [confidence] };
      const first = [
        makeNode(101, 11, undefined, {
          position: [0, 0, 0],
          attributes: rootAttributes,
        }),
        makeNode(102, 11, 101),
      ];
      const second = [
        makeNode(201, 17, undefined, {
          position: [0, 0, 0],
          attributes: rootAttributes,
        }),
        makeNode(202, 17, 201),
      ];
      const { planner, identities, queueInput } = makePlanner(
        new Map([
          [11n, first],
          [17n, second],
        ]),
      );
      const descriptor =
        kind === "reroot"
          ? makeCommand(SpatialSkeletonActions.reroot, "Reroot", {
              operation: "reroot",
              node: first[1],
            })
          : makeCommand(SpatialSkeletonActions.mergeSkeletons, "Merge", {
              operation: "merge",
              options: { firstNode: first[1], secondNode: second[1] },
            });
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const nodeHandle = (nodeId: bigint) =>
        identities.getOrCreateNodeHandle(nodeId);
      const segmentHandle = (segmentId: bigint) =>
        identities.getOrCreateSegmentHandle(segmentId);
      const rootId = kind === "merge" ? 201n : 101n;
      const rootHandle = nodeHandle(rootId);
      const rootPatch = { node: rootHandle, parent: null, confidence };
      let inversePreview: SpatialSkeletonEditDelta;
      if (kind === "reroot") {
        inversePreview = {
          kind: "restore-topology",
          segment: segmentHandle(11n),
          patches: [
            {
              node: nodeHandle(102n),
              parent: rootHandle,
              confidence: undefined,
            },
            rootPatch,
          ],
        };
      } else {
        // CATMAID kept the second skeleton when it reversed the merge.
        const reversed = kind === "reversed merge";
        const splitNode = reversed ? 102n : 202n;
        inversePreview = {
          kind: "unmerge",
          mergedSegment: spatialSkeletonLogicalSegment("merged"),
          firstSegment: segmentHandle(reversed ? 17n : 11n),
          secondSegment: segmentHandle(reversed ? 11n : 17n),
          firstNode: nodeHandle(reversed ? 202n : 102n),
          secondNode: nodeHandle(splitNode),
          formerSecondTopology: [
            {
              node: nodeHandle(splitNode),
              parent: rootHandle,
              confidence: undefined,
            },
            rootPatch,
          ],
        };
      }
      const inverse = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", {
          plan: execute.plan,
          preview: execute.preview,
          inversePreview,
        }),
      ).plan;
      // A delete and its Undo can give the root a new ID before this Undo.
      identities.apply({ nodes: [[rootHandle, 901n]] });
      const attempts: CommittedAttempt[] = [];
      if (kind !== "reroot") {
        expect(
          commitNextAttempt(
            planner,
            inverse,
            {
              existingSegmentId: kind === "merge" ? 11n : 17n,
              newSegmentId: 700n,
            },
            attempts,
            "undo",
          ),
        ).toMatchObject({ kind: "split" });
      }
      expect(
        commitNextAttempt(planner, inverse, undefined, attempts, "undo"),
      ).toMatchObject({
        kind: "reroot",
        request: { nodeId: 901n },
      });
      if (confidence !== 100) {
        expect(
          commitNextAttempt(planner, inverse, undefined, attempts, "undo"),
        ).toEqual({
          kind: "confidence",
          request: { nodeId: 901n, confidence },
        });
      }
      expect(
        planner.nextAttempt(inverse, makePlanContext(2, "undo", attempts)),
      ).toBeUndefined();
    },
  );

  it.each<{
    readonly edit: string;
    readonly action: CatmaidSpatialSkeletonEditCommand["action"];
    readonly payload: (
      leaf: SkeletonNode,
    ) => CatmaidSpatialSkeletonEditCommand["payload"];
    readonly expected: object;
  }>([
    {
      edit: "an added node",
      action: SpatialSkeletonActions.addNodes,
      payload: () => ({
        operation: "add-node",
        options: {
          skeletonId: 23n,
          parentNodeId: 2n,
          positionInModelSpace: [1, 2, 3],
        },
      }),
      expected: {
        kind: "add-node",
        request: { position: [1, 2, 3], parentNodeId: 2n },
      },
    },
    {
      edit: "a move",
      action: SpatialSkeletonActions.moveNodes,
      payload: (leaf) => ({
        operation: "move-node",
        options: { node: leaf, nextPositionInModelSpace: [7, 8, 9] },
      }),
      expected: {
        kind: "move-node",
        request: { nodeId: 3n, position: [7, 8, 9] },
      },
    },
    {
      edit: "a deletion",
      action: SpatialSkeletonActions.deleteNodes,
      payload: (leaf) => ({ operation: "delete-node", node: leaf }),
      expected: { kind: "delete-node", request: { nodeId: 3n } },
    },
    {
      edit: "a reroot",
      action: SpatialSkeletonActions.reroot,
      payload: (leaf) => ({ operation: "reroot", node: leaf }),
      expected: { kind: "reroot", request: { nodeId: 3n } },
    },
    {
      edit: "a description",
      action: SpatialSkeletonActions.editNodeDescription,
      payload: (leaf) => ({
        operation: "description",
        options: { node: leaf, nextDescription: "next" },
      }),
      expected: {
        kind: "description",
        request: {
          nodeId: 3n,
          description: "next",
          previousDescription: "leaf",
          isTrueEnd: false,
        },
      },
    },
    {
      edit: "a true-end change",
      action: SpatialSkeletonActions.editNodeTrueEnd,
      payload: (leaf) => ({
        operation: "true-end",
        options: { node: leaf, nextIsTrueEnd: false },
      }),
      expected: { kind: "true-end", request: { nodeId: 3n, isTrueEnd: false } },
    },
    {
      edit: "a radius",
      action: SpatialSkeletonActions.editNodeRadius,
      payload: (leaf) => ({
        operation: "radius",
        options: { node: leaf, nextRadius: 12 },
      }),
      expected: { kind: "radius", request: { nodeId: 3n, radius: 12 } },
    },
    {
      edit: "a confidence",
      action: SpatialSkeletonActions.editNodeConfidence,
      payload: (leaf) => ({
        operation: "confidence",
        options: { node: leaf, nextConfidence: 90 },
      }),
      expected: {
        kind: "confidence",
        request: { nodeId: 3n, confidence: 90 },
      },
    },
    {
      edit: "a split",
      action: SpatialSkeletonActions.splitSkeletons,
      payload: (leaf) => ({ operation: "split", node: leaf }),
      expected: { kind: "split", request: { nodeId: 3n } },
    },
    {
      edit: "a merge",
      action: SpatialSkeletonActions.mergeSkeletons,
      payload: () => ({
        operation: "merge",
        options: {
          firstNode: makeNode(101, 11, 100),
          secondNode: makeNode(201, 17, 200),
        },
      }),
      expected: {
        kind: "merge",
        request: { fromNodeId: 101n, toNodeId: 201n },
        inputSegmentIds: [11n, 17n],
      },
    },
  ])(
    "sends $edit to CATMAID with only the fields its endpoint needs",
    ({ action, payload, expected }) => {
      const leaf = makeNode(3, 23, 2, {
        position: [0, 0, 0],
        attributes: { true_end: [1], radius: [4], confidence: [80] },
        description: "leaf",
      });
      const { planner, queueInput } = makePlanner(
        new Map([
          [23n, [makeNode(1, 23), makeNode(2, 23, 1), leaf]],
          [11n, [makeNode(100, 11), makeNode(101, 11, 100)]],
          [17n, [makeNode(200, 17), makeNode(201, 17, 200)]],
        ]),
      );

      const intentPlan = planner.planIntent(
        makeCommand(action, "Edit", payload(leaf)),
        makeExecuteContext(1, queueInput),
      );

      expect(
        planner
          .nextAttempt(intentPlan.plan, makePlanContext(1, "execute", []))!
          .materializeEditRequest(),
      ).toEqual(expected);
    },
  );

  it("an insert keeps the children it was created with when the caller's array changes later", () => {
    const { planner, queueInput } = makePlanner(
      new Map([[23n, [makeNode(1, 23), makeNode(2, 23, 1)]]]),
    );
    const childNodeIds = [2n];
    const insert = new CatmaidSpatialSkeletonEditCommands({
      getClient: () => {
        throw new Error("Planning sends no request.");
      },
    }).insertNodesCommand.createCommand({
      skeletonId: 23n,
      parentNodeId: 1n,
      childNodeIds,
      positionInModelSpace: [5, 6, 7],
    }) as CatmaidSpatialSkeletonEditCommand;
    childNodeIds.push(3n);

    const intentPlan = planner.planIntent(
      insert,
      makeExecuteContext(1, queueInput),
    );

    expect(
      commitNextAttempt(planner, intentPlan.plan, undefined, []),
    ).toMatchObject({ kind: "insert-node", request: { childNodeIds: [2n] } });
  });

  it("sends a move to the node's current ID when the ID changed after planning", () => {
    const moved = makeNode(2, 23, 1);
    const { planner, identities, queueInput } = makePlanner(
      new Map([[23n, [makeNode(1, 23), moved]]]),
    );
    const intentPlan = planner.planIntent(
      makeCommand(SpatialSkeletonActions.moveNodes, "Move", {
        operation: "move-node",
        options: { node: moved, nextPositionInModelSpace: [10, 11, 12] },
      }),
      makeExecuteContext(1, queueInput),
    );
    identities.apply({
      nodes: [[requireDelta(intentPlan.plan, "move").node, 900n]],
    });

    expect(
      planner
        .nextAttempt(intentPlan.plan, makePlanContext(1, "execute", []))!
        .materializeEditRequest(),
    ).toEqual({
      kind: "move-node",
      request: { nodeId: 900n, position: [10, 11, 12] },
    });
  });

  describe("delete", () => {
    it("refuses to delete a root that still has children", () => {
      const root = makeNode(1, 23);
      const { planner, queueInput } = makePlanner(
        new Map([[23n, [root, makeNode(2, 23, 1)]]]),
      );

      expect(() =>
        planner.planIntent(
          makeCommand(SpatialSkeletonActions.deleteNodes, "Delete", {
            operation: "delete-node",
            node: root,
          }),
          makeExecuteContext(1, queueInput),
        ),
      ).toThrow(/Deleting a root node with children is blocked/);
    });

    it("deleting a skeleton's only node removes the skeleton", () => {
      const onlyNode = makeNode(7, 31);
      const { planner, identities, queueInput } = makePlanner(
        new Map([[31n, [onlyNode]]]),
      );
      const intentPlan = planner.planIntent(
        makeCommand(SpatialSkeletonActions.deleteNodes, "Delete", {
          operation: "delete-node",
          node: onlyNode,
        }),
        makeExecuteContext(1, queueInput),
      );
      const attempts: CommittedAttempt[] = [];
      commitNextAttempt(planner, intentPlan.plan, undefined, attempts);

      expect(
        planner.createReconciliation(
          intentPlan.plan,
          makePlanContext(1, "execute", attempts),
        ).retiredResources,
      ).toContainEqual(identities.getOrCreateSegmentHandle(31n));
    });

    it("Undo of deleting a node with children reinserts it between its parent and children", () => {
      const deleted = makeNode(2, 23, 1);
      const { planner, identities, queueInput } = makePlanner(
        new Map([[23n, [makeNode(1, 23), deleted, makeNode(3, 23, 2)]]]),
      );
      const descriptor = makeCommand(
        SpatialSkeletonActions.deleteNodes,
        "Delete",
        { operation: "delete-node", node: deleted },
      );
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", {
          plan: execute.plan,
          preview: execute.preview,
          inversePreview: {
            kind: "restore-delete",
            segment: identities.getOrCreateSegmentHandle(23n),
            deletedNode: {
              node: identities.getOrCreateNodeHandle(2n),
              parent: identities.getOrCreateNodeHandle(1n),
              position: [5, 6, 7],
              attributes: {},
            },
            children: [identities.getOrCreateNodeHandle(3n)],
          },
        }),
      );

      expect(
        commitNextAttempt(planner, undo.plan, undefined, [], "undo"),
      ).toEqual({
        kind: "insert-node",
        request: {
          position: [5, 6, 7],
          parentNodeId: 1n,
          childNodeIds: [3n],
        },
      });
    });

    it("Undo of a delete restores radius and confidence at the ID CATMAID gave the restored node", () => {
      const deleted = makeNode(2, 23, 1);
      const { planner, identities, queueInput } = makePlanner(
        new Map([[23n, [makeNode(1, 23), deleted]]]),
      );
      const descriptor = makeCommand(
        SpatialSkeletonActions.deleteNodes,
        "Delete",
        { operation: "delete-node", node: deleted },
      );
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", {
          plan: execute.plan,
          preview: execute.preview,
          inversePreview: {
            kind: "restore-delete",
            segment: identities.getOrCreateSegmentHandle(23n),
            deletedNode: {
              node: identities.getOrCreateNodeHandle(2n),
              parent: identities.getOrCreateNodeHandle(1n),
              position: [5, 6, 7],
              attributes: { radius: 4, confidence: 80 },
            },
            children: [],
          },
        }),
      );
      const attempts: CommittedAttempt[] = [];
      commitNextAttempt(
        planner,
        undo.plan,
        { nodeId: 20n, segmentId: 23n },
        attempts,
        "undo",
      );

      expect([
        commitNextAttempt(planner, undo.plan, undefined, attempts, "undo"),
        commitNextAttempt(planner, undo.plan, undefined, attempts, "undo"),
      ]).toEqual([
        { kind: "radius", request: { nodeId: 20n, radius: 4 } },
        { kind: "confidence", request: { nodeId: 20n, confidence: 80 } },
      ]);
    });

    it("restores a deleted description and true-end label in one CATMAID request", () => {
      const deleted = makeNode(2, 23, 1, {
        position: [2, 3, 4],
        attributes: { true_end: [1] },
        description: "terminal",
      });
      const { planner, identities, queueInput } = makePlanner(
        new Map([[23n, [makeNode(1, 23), deleted]]]),
      );
      const descriptor = makeCommand(
        SpatialSkeletonActions.deleteNodes,
        "Delete",
        { operation: "delete-node", node: deleted },
      );
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", {
          plan: execute.plan,
          preview: execute.preview,
          inversePreview: {
            kind: "restore-delete",
            segment: identities.getOrCreateSegmentHandle(23n),
            deletedNode: {
              node: identities.getOrCreateNodeHandle(2n),
              parent: identities.getOrCreateNodeHandle(1n),
              position: deleted.position,
              attributes: { description: "terminal", isTrueEnd: true },
            },
            children: [],
          },
        }),
      );
      const attempts: CommittedAttempt[] = [];
      expect(
        commitNextAttempt(
          planner,
          undo.plan,
          { nodeId: 20n, segmentId: 23n },
          attempts,
          "undo",
        ),
      ).toMatchObject({
        kind: "add-node",
        request: { position: [2, 3, 4], parentNodeId: 1n },
      });
      expect(
        commitNextAttempt(
          planner,
          undo.plan,
          { description: "terminal" },
          attempts,
          "undo",
        ),
      ).toEqual({
        kind: "description",
        request: { nodeId: 20n, description: "terminal", isTrueEnd: true },
      });
      expect(
        planner.nextAttempt(undo.plan, makePlanContext(2, "undo", attempts)),
      ).toBeUndefined();
    });

    it("after a delete, selects the deleted node's parent", () => {
      const { planner, queueInput } = makePlanner(
        new Map([[23n, [makeNode(1, 23), makeNode(2, 23, 1)]]]),
      );

      const intentPlan = planner.planIntent(
        makeCommand(SpatialSkeletonActions.deleteNodes, "Delete node", {
          operation: "delete-node",
          node: makeNode(2, 23, 1),
        }),
        makeExecuteContext(1, queueInput),
      );

      expect(intentPlan.preview.uiHints).toMatchObject({
        selectedNode: {
          kind: "select",
          node: { logicalId: "authority:1" },
          segment: { logicalId: "authority:23" },
          moveView: true,
        },
      });
    });

    it("after deleting a skeleton's only node, hides the skeleton and clears the selection", () => {
      const { planner, queueInput } = makePlanner(
        new Map([[31n, [makeNode(7, 31)]]]),
      );

      const intentPlan = planner.planIntent(
        makeCommand(SpatialSkeletonActions.deleteNodes, "Delete node", {
          operation: "delete-node",
          node: makeNode(7, 31),
        }),
        makeExecuteContext(1, queueInput),
      );

      expect(intentPlan.preview.uiHints).toMatchObject({
        segmentVisibility: [
          {
            segment: { logicalId: "authority:31" },
            visible: false,
            deselect: true,
          },
        ],
        selectedNode: { kind: "clear" },
      });
    });

    it("Undo of a delete that CATMAID confirmed still marks the deleted node", () => {
      const { planner, identities, queueInput } = makePlanner(
        new Map([
          [23n, [makeNode(1, 23), makeNode(2, 23, 1, { position: [2, 3, 4] })]],
        ]),
      );
      const beforePlanning = identities.backup();
      const descriptor = makeCommand(
        SpatialSkeletonActions.deleteNodes,
        "Delete",
        { operation: "delete-node", node: makeNode(2, 23, 1) },
      );
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const { node: deleted, segment } = requireDelta(execute.plan, "delete");
      const parent = identities.getOrCreateNodeHandle(1n);
      // CATMAID confirmed the delete, so node 2 has no ID any more.
      identities.restore(beforePlanning);

      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", {
          plan: execute.plan,
          preview: execute.preview,
          inversePreview: {
            kind: "restore-delete",
            segment,
            deletedNode: {
              node: deleted,
              parent,
              position: [2, 3, 4],
              attributes: {},
            },
            children: [],
          },
        }),
      );

      expect(undo.pendingEdit).toMatchObject({
        operation: "delete",
        nodeId: 2n,
        lastKnownPositions: [{ nodeId: 2n, position: [2, 3, 4] }],
      });
    });
  });

  describe("add", () => {
    it("Redo of an added node creates it again under a new ID that the same handle follows", () => {
      const { planner, identities, queueInput } = makePlanner(
        new Map([[23n, [makeNode(1, 23)]]]),
      );
      const descriptor = makeCommand(
        SpatialSkeletonActions.addNodes,
        "Add node",
        {
          operation: "add-node",
          options: {
            skeletonId: 23n,
            parentNodeId: 1n,
            positionInModelSpace: [4, 5, 6],
          },
        },
      );
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const executeAttempts: CommittedAttempt[] = [];
      expect(
        commitNextAttempt(
          planner,
          execute.plan,
          { nodeId: 2n, segmentId: 23n },
          executeAttempts,
        ),
      ).toMatchObject({ kind: "add-node", request: { parentNodeId: 1n } });
      identities.apply(
        planner.createReconciliation(
          execute.plan,
          makePlanContext(1, "execute", executeAttempts),
        ).bindings!,
      );
      const added = requireDelta(execute.plan, "add");
      expect(identities.resolveNode(added.node)).toBe(2n);

      const inversePreview: SpatialSkeletonEditDelta = {
        kind: "delete",
        segment: added.segment,
        node: added.node,
      };
      const recipe = {
        plan: execute.plan,
        preview: execute.preview,
        inversePreview,
      };
      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", recipe),
      );
      expect(undo.preview.delta).toBe(inversePreview);
      expect(
        commitNextAttempt(planner, undo.plan, undefined, [], "undo"),
      ).toEqual({ kind: "delete-node", request: { nodeId: 2n } });

      const redo = planner.planIntent(
        descriptor,
        makeHistoryContext(3, "redo", recipe),
      );
      expect(redo.preview.delta).toStrictEqual(execute.preview.delta);
      expect(redo.preview.provisionalBindings?.nodes?.[0]?.[1]).not.toBe(
        execute.preview.provisionalBindings?.nodes?.[0]?.[1],
      );
      const redoAttempts: CommittedAttempt[] = [];
      expect(
        commitNextAttempt(
          planner,
          redo.plan,
          { nodeId: 3n, segmentId: 23n },
          redoAttempts,
          "redo",
        ),
      ).toMatchObject({ kind: "add-node", request: { parentNodeId: 1n } });
      identities.apply(
        planner.createReconciliation(
          redo.plan,
          makePlanContext(3, "redo", redoAttempts),
        ).bindings!,
      );
      expect(identities.resolveNode(added.node)).toBe(3n);
    });

    it("selects an added node and moves the view to it, and Redo selects it again without moving the view", () => {
      const { planner, queueInput } = makePlanner(
        new Map([[23n, [makeNode(1, 23)]]]),
      );
      const descriptor = makeCommand(
        SpatialSkeletonActions.addNodes,
        "Add node",
        {
          operation: "add-node",
          options: {
            skeletonId: 23n,
            parentNodeId: 1n,
            positionInModelSpace: [4, 5, 6],
          },
        },
      );
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const redo = planner.planIntent(
        descriptor,
        makeHistoryContext(3, "redo", {
          plan: execute.plan,
          preview: execute.preview,
        }),
      );

      expect(execute.preview.uiHints).toMatchObject({
        segmentVisibility: [{ visible: true, select: "pin" }],
        selectedNode: { kind: "select", position: [4, 5, 6], moveView: true },
      });
      expect(redo.preview.uiHints).toMatchObject({
        segmentVisibility: [{ visible: true, select: "preserve" }],
        selectedNode: { kind: "select", moveView: false },
      });
    });

    it("Undo of an added node selects its parent without moving the view", () => {
      const { planner, queueInput } = makePlanner(
        new Map([
          [23n, [makeNode(1, 23), makeNode(2, 23, 1, { position: [2, 3, 4] })]],
        ]),
      );
      const descriptor = makeCommand(SpatialSkeletonActions.addNodes, "Add", {
        operation: "add-node",
        options: {
          skeletonId: 23n,
          parentNodeId: 2n,
          positionInModelSpace: [5, 6, 7],
        },
      });
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const added = requireDelta(execute.plan, "add");

      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", {
          plan: execute.plan,
          preview: execute.preview,
          inversePreview: {
            kind: "delete",
            segment: added.segment,
            node: added.node,
          },
        }),
      );

      expect(undo.preview.uiHints).toMatchObject({
        segmentVisibility: [],
        selectedNode: {
          kind: "select",
          node: { logicalId: "authority:2" },
          segment: { logicalId: "authority:23" },
          position: [2, 3, 4],
          moveView: false,
        },
      });
    });

    it("Undo of a node that started a skeleton hides that skeleton and clears the selection", () => {
      const { planner, queueInput } = makePlanner(
        new Map([[23n, [makeNode(1, 23), makeNode(2, 23, 1)]]]),
      );
      const descriptor = makeCommand(SpatialSkeletonActions.addNodes, "Add", {
        operation: "add-node",
        options: {
          skeletonId: 0n,
          parentNodeId: undefined,
          positionInModelSpace: [5, 6, 7],
        },
      });
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const added = requireDelta(execute.plan, "add");

      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", {
          plan: execute.plan,
          preview: execute.preview,
          inversePreview: {
            kind: "delete",
            segment: added.segment,
            node: added.node,
          },
        }),
      );

      expect(undo.preview.uiHints).toMatchObject({
        segmentVisibility: [
          {
            segment: { logicalId: "intent:1:created-segment" },
            visible: false,
            deselect: true,
          },
        ],
        selectedNode: { kind: "clear" },
      });
    });

    it("inserting a node between a parent and its children sends one insert request, on Execute and Redo", () => {
      const { planner, queueInput } = makePlanner(
        new Map([
          [23n, [makeNode(1, 23), makeNode(2, 23, 1), makeNode(3, 23, 2)]],
        ]),
      );
      const descriptor = makeCommand(
        SpatialSkeletonActions.insertNodes,
        "Insert",
        {
          operation: "insert-node",
          options: {
            skeletonId: 23n,
            parentNodeId: 1n,
            childNodeIds: [2n],
            positionInModelSpace: [5, 6, 7],
          },
        },
      );
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const redo = planner.planIntent(
        descriptor,
        makeHistoryContext(3, "redo", {
          plan: execute.plan,
          preview: execute.preview,
        }),
      );

      for (const [kind, plan] of [
        ["execute", execute.plan],
        ["redo", redo.plan],
      ] as const) {
        const attempts: CommittedAttempt[] = [];
        expect(
          commitNextAttempt(
            planner,
            plan,
            { nodeId: 50n, segmentId: 23n },
            attempts,
            kind,
          ),
        ).toEqual({
          kind: "insert-node",
          request: {
            position: [5, 6, 7],
            parentNodeId: 1n,
            childNodeIds: [2n],
          },
        });
        expect(
          planner.nextAttempt(plan, makePlanContext(1, kind, attempts)),
        ).toBeUndefined();
      }
    });
  });

  it("reroots at the chosen node on Execute and Redo, and at the original root on Undo", () => {
    const nodes = [
      makeNode(1, 23),
      makeNode(2, 23, 1),
      makeNode(3, 23, 2),
      makeNode(4, 23, 1),
    ];
    const { planner, identities, queueInput } = makePlanner(
      new Map([[23n, nodes]]),
    );
    const descriptor = makeCommand(SpatialSkeletonActions.reroot, "Reroot", {
      operation: "reroot",
      node: nodes[2],
    });
    const execute = planner.planIntent(
      descriptor,
      makeExecuteContext(1, queueInput),
    );
    const recipe = {
      plan: execute.plan,
      preview: execute.preview,
      inversePreview: {
        kind: "restore-topology" as const,
        segment: identities.getOrCreateSegmentHandle(23n),
        patches: nodes.slice(0, 3).map((pathNode) => ({
          node: identities.getOrCreateNodeHandle(pathNode.nodeId),
          parent:
            pathNode.parentNodeId === undefined
              ? null
              : identities.getOrCreateNodeHandle(pathNode.parentNodeId),
          confidence: undefined,
        })),
      },
    };

    for (const [kind, intentId] of [
      ["execute", 1],
      ["undo", 2],
      ["redo", 3],
    ] as const) {
      const intentPlan =
        kind === "execute"
          ? execute
          : planner.planIntent(
              descriptor,
              makeHistoryContext(intentId, kind, recipe),
            );
      const attempts: CommittedAttempt[] = [];
      expect(
        commitNextAttempt(planner, intentPlan.plan, undefined, attempts, kind),
      ).toEqual({
        kind: "reroot",
        request: { nodeId: kind === "undo" ? 1n : 3n },
      });
      expect(
        planner.nextAttempt(
          intentPlan.plan,
          makePlanContext(intentId, kind, attempts),
        ),
      ).toBeUndefined();
      expect(
        planner.createReconciliation(
          intentPlan.plan,
          makePlanContext(intentId, kind, attempts),
        ),
      ).toEqual({
        bindings: { nodes: [], segments: [] },
        retiredResources: [],
      });
    }
  });

  it("Undo and Redo keep the label of the original edit", () => {
    const { planner, identities, queueInput } = makePlanner(
      new Map([[23n, [makeNode(1, 23), makeNode(2, 23, 1)]]]),
    );
    const add = makeCommand(SpatialSkeletonActions.addNodes, "Add node", {
      operation: "add-node",
      options: {
        skeletonId: 23n,
        parentNodeId: 2n,
        positionInModelSpace: [5, 6, 7],
      },
    });
    const addExecute = planner.planIntent(
      add,
      makeExecuteContext(1, queueInput),
    );
    const added = requireDelta(addExecute.plan, "add");
    const deletion = makeCommand(SpatialSkeletonActions.deleteNodes, "Delete", {
      operation: "delete-node",
      node: makeNode(2, 23, 1),
    });
    const deleteExecute = planner.planIntent(
      deletion,
      makeExecuteContext(2, queueInput),
    );

    const addUndo = planner.planIntent(
      add,
      makeHistoryContext(3, "undo", {
        plan: addExecute.plan,
        preview: addExecute.preview,
        inversePreview: {
          kind: "delete",
          segment: added.segment,
          node: added.node,
        },
      }),
    );
    const deleteUndo = planner.planIntent(
      deletion,
      makeHistoryContext(4, "undo", {
        plan: deleteExecute.plan,
        preview: deleteExecute.preview,
        inversePreview: {
          kind: "restore-delete",
          segment: identities.getOrCreateSegmentHandle(23n),
          deletedNode: {
            node: identities.getOrCreateNodeHandle(2n),
            parent: identities.getOrCreateNodeHandle(1n),
            position: [2, 3, 4],
            attributes: {},
          },
          children: [],
        },
      }),
    );
    const deleteRedo = planner.planIntent(
      deletion,
      makeHistoryContext(5, "redo", {
        plan: deleteExecute.plan,
        preview: deleteExecute.preview,
      }),
    );

    expect(addUndo).toMatchObject({
      operation: "addNode",
      authorityLabels: { operationNoun: "node creation" },
    });
    expect(deleteUndo).toMatchObject({
      operation: "deleteNode",
      authorityLabels: { operationNoun: "node deletion" },
    });
    expect(deleteRedo).toMatchObject({
      operation: "deleteNode",
      authorityLabels: { operationNoun: "node deletion" },
    });
  });

  it("marks a queued Undo or Redo like the original edit, at the nodes' current IDs", () => {
    const { planner, identities, queueInput } = makePlanner(
      new Map([[23n, [makeNode(1, 23), makeNode(2, 23, 1)]]]),
    );
    const descriptor = makeCommand(
      SpatialSkeletonActions.splitSkeletons,
      "Split",
      { operation: "split", node: makeNode(2, 23, 1) },
    );
    const execute = planner.planIntent(
      descriptor,
      makeExecuteContext(1, queueInput),
    );
    const split = requireDelta(execute.plan, "split");
    const formerParent = identities.getOrCreateNodeHandle(1n);
    const recipe = {
      plan: execute.plan,
      preview: execute.preview,
      inversePreview: {
        kind: "join-split" as const,
        sourceSegment: split.sourceSegment,
        downstreamSegment: split.downstreamSegment,
        resultSegment: split.sourceSegment,
        node: split.node,
        formerParent,
      },
    };
    // A delete and its Undo gave the former parent a new CATMAID ID.
    identities.apply({ nodes: [[formerParent, 901n]] });

    for (const [kind, intentId] of [
      ["undo", 2],
      ["redo", 3],
    ] as const) {
      expect(
        planner.planIntent(
          descriptor,
          makeHistoryContext(intentId, kind, recipe),
        ).pendingEdit,
      ).toMatchObject({
        operation: "split",
        segmentIds: [23n],
        cutNodeId: 2n,
        cutParentNodeId: 901n,
      });
    }
  });

  describe("split", () => {
    function makeSplitUndo() {
      const nodes = [makeNode(1, 23), makeNode(2, 23, 1)];
      const { planner, identities, queueInput } = makePlanner(
        new Map([[23n, nodes]]),
      );
      const descriptor = makeCommand(
        SpatialSkeletonActions.splitSkeletons,
        "Split",
        { operation: "split", node: nodes[1] },
      );
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const forward = requireDelta(execute.plan, "split");
      identities.apply({
        segments: [
          [forward.sourceSegment, 23n],
          [forward.downstreamSegment, 24n],
        ],
      });
      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", {
          plan: execute.plan,
          preview: execute.preview,
          inversePreview: {
            kind: "join-split",
            sourceSegment: forward.sourceSegment,
            downstreamSegment: forward.downstreamSegment,
            resultSegment: forward.sourceSegment,
            formerParent: identities.getOrCreateNodeHandle(1n),
            node: forward.node,
          },
        }),
      );
      return { planner, undo, forward };
    }

    it("refuses to split at the root", () => {
      const root = makeNode(1, 23);
      const { planner, queueInput } = makePlanner(
        new Map([[23n, [root, makeNode(2, 23, 1)]]]),
      );

      expect(() =>
        planner.planIntent(
          makeCommand(SpatialSkeletonActions.splitSkeletons, "Split", {
            operation: "split",
            node: root,
          }),
          makeExecuteContext(1, queueInput),
        ),
      ).toThrow("Cannot split at the root node.");
    });

    it("after a split, both skeletons resolve to the IDs CATMAID returned", () => {
      const { planner, identities, queueInput } = makePlanner(
        new Map([
          [23n, [makeNode(1, 23), makeNode(2, 23, 1), makeNode(3, 23, 2)]],
        ]),
      );
      const intentPlan = planner.planIntent(
        makeCommand(SpatialSkeletonActions.splitSkeletons, "Split", {
          operation: "split",
          node: makeNode(2, 23, 1),
        }),
        makeExecuteContext(1, queueInput),
      );
      const attempts: CommittedAttempt[] = [];
      commitNextAttempt(
        planner,
        intentPlan.plan,
        { existingSegmentId: 23n, newSegmentId: 24n },
        attempts,
      );

      identities.apply(
        planner.createReconciliation(
          intentPlan.plan,
          makePlanContext(1, "execute", attempts),
        ).bindings!,
      );

      const split = requireDelta(intentPlan.plan, "split");
      expect([
        identities.resolveSegment(split.sourceSegment),
        identities.resolveSegment(split.downstreamSegment),
      ]).toEqual([23n, 24n]);
    });

    it("after a split, selects the former parent in the kept skeleton and shows the split-off skeleton only if it would not be drawn", () => {
      const { planner, queueInput } = makePlanner(
        new Map([
          [23n, [makeNode(1, 23), makeNode(2, 23, 1), makeNode(3, 23, 2)]],
        ]),
      );
      const split = planner.planIntent(
        makeCommand(SpatialSkeletonActions.splitSkeletons, "Split", {
          operation: "split",
          node: makeNode(2, 23, 1),
        }),
        makeExecuteContext(1, queueInput),
      );
      const { downstreamSegment } = requireDelta(split.plan, "split");

      expect(split.preview.uiHints).toMatchObject({
        segmentVisibility: [
          {
            segment: { logicalId: "authority:23" },
            visible: true,
            select: "pin",
          },
          {
            segment: downstreamSegment,
            visible: true,
            unlessHiddenSegmentsDrawn: true,
          },
        ],
        selectedNode: {
          kind: "select",
          node: { logicalId: "authority:1" },
          segment: { logicalId: "authority:23" },
        },
      });
    });

    it("a failed Undo of a split restores how both skeletons were shown and selects the former parent again", () => {
      const { planner, identities, queueInput } = makePlanner(
        new Map([
          [23n, [makeNode(1, 23), makeNode(2, 23, 1), makeNode(3, 23, 2)]],
        ]),
      );
      const descriptor = makeCommand(
        SpatialSkeletonActions.splitSkeletons,
        "Split",
        { operation: "split", node: makeNode(2, 23, 1) },
      );
      const execute = planner.planIntent(
        descriptor,
        makeExecuteContext(1, queueInput),
      );
      const forward = requireDelta(execute.plan, "split");

      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", {
          plan: execute.plan,
          preview: execute.preview,
          inversePreview: {
            kind: "join-split",
            sourceSegment: forward.sourceSegment,
            downstreamSegment: forward.downstreamSegment,
            resultSegment: forward.sourceSegment,
            node: forward.node,
            formerParent: identities.getOrCreateNodeHandle(1n),
          },
        }),
      );

      expect(undo.preview.rollbackUiHints).toMatchObject({
        segmentVisibility: [
          {
            segment: { logicalId: "authority:23" },
            visible: true,
            restoreVisibilityState: true,
          },
          {
            segment: forward.downstreamSegment,
            visible: true,
            restoreVisibilityState: true,
          },
        ],
        selectedNode: {
          kind: "select",
          node: { logicalId: "authority:1" },
          segment: { logicalId: "authority:23" },
        },
      });
    });

    it("Undo of a split rejoins into the original skeleton", () => {
      const { planner, undo, forward } = makeSplitUndo();
      const attempts: CommittedAttempt[] = [];
      commitNextAttempt(
        planner,
        undo.plan,
        { resultSegmentId: 23n, deletedSegmentId: 24n, reversed: false },
        attempts,
        "undo",
      );

      expect(
        planner.createReconciliation(
          undo.plan,
          makePlanContext(2, "undo", attempts),
        ),
      ).toMatchObject({
        bindings: {
          segments: [
            [forward.sourceSegment, 23n],
            [forward.downstreamSegment, 23n],
          ],
        },
        retiredResources: [],
        retiredSegmentIds: [24n],
      });
    });

    it("Undo of a split asks for a reload when CATMAID keeps the split-off skeleton", () => {
      const { planner, undo } = makeSplitUndo();
      const attempts: CommittedAttempt[] = [];
      commitNextAttempt(
        planner,
        undo.plan,
        { resultSegmentId: 24n, deletedSegmentId: 23n, reversed: true },
        attempts,
        "undo",
      );

      expect(() =>
        planner.createReconciliation(
          undo.plan,
          makePlanContext(2, "undo", attempts),
        ),
      ).toThrow(/reversed the merge used to undo a split.*reload is required/i);
    });
  });

  describe("merge", () => {
    function makeMergePlanner() {
      const setup = makePlanner(
        new Map([
          [11n, [makeNode(101, 11)]],
          [17n, [makeNode(201, 17)]],
        ]),
      );
      const descriptor = makeCommand(
        SpatialSkeletonActions.mergeSkeletons,
        "Merge skeletons",
        {
          operation: "merge",
          options: {
            firstNode: { nodeId: 101n, segmentId: 11n },
            secondNode: { nodeId: 201n, segmentId: 17n },
          },
        },
      );
      const execute = setup.planner.planIntent(
        descriptor,
        makeExecuteContext(1, setup.queueInput),
      );
      return {
        ...setup,
        descriptor,
        execute,
        forward: requireDelta(execute.plan, "merge"),
      };
    }

    it("when CATMAID keeps the second skeleton, both merged skeletons resolve to it", () => {
      const { planner, identities, execute, forward } = makeMergePlanner();
      const attempts: CommittedAttempt[] = [];
      expect(
        commitNextAttempt(
          planner,
          execute.plan,
          { resultSegmentId: 17n, deletedSegmentId: 11n, reversed: true },
          attempts,
        ),
      ).toMatchObject({
        kind: "merge",
        request: { fromNodeId: 101n, toNodeId: 201n },
      });
      const reconciliation = planner.createReconciliation(
        execute.plan,
        makePlanContext(1, "execute", attempts),
      );
      identities.apply(reconciliation.bindings!);

      expect(identities.resolveSegment(forward.firstSegment)).toBe(17n);
      expect(identities.resolveSegment(forward.secondSegment)).toBe(17n);
      expect(identities.resolveSegment(forward.resultSegment)).toBe(17n);
      expect(reconciliation.retiredResources).toEqual([]);
      expect(reconciliation.finalizedPreviewDelta).toEqual(
        makeReversedMerge(forward),
      );
    });

    it("after a merge, shows the merged skeleton in place of both and selects the second node", () => {
      const { execute } = makeMergePlanner();

      expect(execute.preview.uiHints).toMatchObject({
        segmentVisibilityStateRemaps: [
          {
            from: { logicalId: "authority:11" },
            to: { logicalId: "intent:1:merge-output" },
          },
          {
            from: { logicalId: "authority:17" },
            to: { logicalId: "intent:1:merge-output" },
          },
        ],
        segmentVisibility: [
          { segment: { logicalId: "intent:1:merge-output" }, visible: true },
          { segment: { logicalId: "authority:17" }, visible: false },
        ],
        selectedNode: {
          kind: "select",
          node: { logicalId: "authority:201" },
          segment: { logicalId: "intent:1:merge-output" },
        },
      });
    });

    it.each([
      {
        case: "as asked",
        reversed: false,
        resultSegmentId: 11n,
        deletedSegmentId: 17n,
      },
      {
        case: "the other way round",
        reversed: true,
        resultSegmentId: 17n,
        deletedSegmentId: 11n,
      },
    ])(
      "after a Merge, drops the skeleton CATMAID deleted when CATMAID merged $case",
      ({ reversed, resultSegmentId, deletedSegmentId }) => {
        const { planner, execute, forward } = makeMergePlanner();
        const attempts: CommittedAttempt[] = [];
        commitNextAttempt(
          planner,
          execute.plan,
          { resultSegmentId, deletedSegmentId, reversed },
          attempts,
        );

        const reconciliation = planner.createReconciliation(
          execute.plan,
          makePlanContext(1, "execute", attempts),
        );

        expect(reconciliation.retiredSegmentIds).toEqual([deletedSegmentId]);
        expect(reconciliation.finalizedPreviewDelta).toEqual(
          reversed ? makeReversedMerge(forward) : undefined,
        );
      },
    );

    it.each([
      {
        case: "as asked",
        reversed: false,
        resultSegmentId: 17n,
        deletedSegmentId: 11n,
      },
      {
        case: "the other way round",
        reversed: true,
        resultSegmentId: 11n,
        deletedSegmentId: 17n,
      },
    ])(
      "after a Redo of a merge, drops the skeleton CATMAID deleted when CATMAID merged $case",
      ({ reversed, resultSegmentId, deletedSegmentId }) => {
        const { planner, descriptor, execute, forward } = makeMergePlanner();
        const redoDelta = makeReversedMerge(forward);
        const redo = planner.planIntent(
          descriptor,
          makeHistoryContext(3, "redo", {
            plan: execute.plan,
            preview: { ...execute.preview, delta: redoDelta },
            inversePreview: {
              kind: "unmerge",
              mergedSegment: forward.resultSegment,
              firstSegment: forward.secondSegment,
              secondSegment: forward.firstSegment,
              firstNode: forward.secondNode,
              secondNode: forward.firstNode,
              formerSecondTopology: [
                {
                  node: forward.firstNode,
                  parent: null,
                  confidence: undefined,
                },
              ],
            },
          }),
        );
        const attempts: CommittedAttempt[] = [];
        commitNextAttempt(
          planner,
          redo.plan,
          { resultSegmentId, deletedSegmentId, reversed },
          attempts,
          "redo",
        );

        const reconciliation = planner.createReconciliation(
          redo.plan,
          makePlanContext(3, "redo", attempts),
        );

        expect(reconciliation.retiredSegmentIds).toEqual([deletedSegmentId]);
        expect(reconciliation.finalizedPreviewDelta).toEqual(
          reversed ? makeReversedMerge(redoDelta) : undefined,
        );
      },
    );

    it("after Undo of a merge, both restored skeletons resolve to the IDs CATMAID returned", () => {
      const { planner, identities, descriptor, execute, forward } =
        makeMergePlanner();
      identities.apply({
        segments: [
          [forward.firstSegment, 11n],
          [forward.secondSegment, 11n],
          [forward.resultSegment, 11n],
        ],
      });
      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", {
          plan: execute.plan,
          preview: execute.preview,
          inversePreview: {
            kind: "unmerge",
            mergedSegment: forward.resultSegment,
            firstSegment: forward.firstSegment,
            secondSegment: forward.secondSegment,
            firstNode: forward.firstNode,
            secondNode: forward.secondNode,
            formerSecondTopology: [
              { node: forward.secondNode, parent: null, confidence: undefined },
            ],
          },
        }),
      );
      const attempts: CommittedAttempt[] = [];
      commitNextAttempt(
        planner,
        undo.plan,
        { existingSegmentId: 11n, newSegmentId: 30n },
        attempts,
        "undo",
      );

      identities.apply(
        planner.createReconciliation(
          undo.plan,
          makePlanContext(2, "undo", attempts),
        ).bindings!,
      );

      expect([
        identities.resolveSegment(forward.firstSegment),
        identities.resolveSegment(forward.secondSegment),
      ]).toEqual([11n, 30n]);
    });

    it("Undo of a merge selects and shows the same as a manual split at the merged node, and a failed Redo selects that node again", () => {
      const { planner, descriptor, execute, forward } = makeMergePlanner();
      const recipe = {
        plan: execute.plan,
        preview: execute.preview,
        inversePreview: {
          kind: "unmerge" as const,
          mergedSegment: forward.resultSegment,
          firstSegment: forward.firstSegment,
          secondSegment: forward.secondSegment,
          firstNode: forward.firstNode,
          secondNode: forward.secondNode,
          formerSecondTopology: [
            { node: forward.secondNode, parent: null, confidence: undefined },
          ],
        },
      };

      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", recipe),
      );
      expect(undo.preview.uiHints).toMatchObject({
        segmentVisibility: [
          { segment: { logicalId: "authority:11" }, visible: true },
          {
            segment: { logicalId: "authority:17" },
            visible: true,
            unlessHiddenSegmentsDrawn: true,
          },
        ],
        selectedNode: {
          kind: "select",
          node: { logicalId: "authority:101" },
          segment: { logicalId: "authority:11" },
        },
      });

      const redo = planner.planIntent(
        descriptor,
        makeHistoryContext(3, "redo", recipe),
      );
      expect(redo.preview.rollbackUiHints?.selectedNode).toMatchObject({
        kind: "select",
        node: { logicalId: "authority:101" },
        segment: { logicalId: "authority:11" },
      });
    });

    it("after CATMAID reversed a merge, Undo splits at the original node and Redo merges the way CATMAID did", () => {
      const { planner, identities, descriptor, execute, forward } =
        makeMergePlanner();
      identities.apply({
        segments: [
          [forward.firstSegment, 99n],
          [forward.secondSegment, 99n],
          [forward.resultSegment, 99n],
        ],
      });
      const recipe = {
        plan: execute.plan,
        preview: { ...execute.preview, delta: makeReversedMerge(forward) },
        inversePreview: {
          kind: "unmerge" as const,
          mergedSegment: forward.resultSegment,
          firstSegment: forward.secondSegment,
          secondSegment: forward.firstSegment,
          firstNode: forward.secondNode,
          secondNode: forward.firstNode,
          formerSecondTopology: [
            { node: forward.firstNode, parent: null, confidence: undefined },
          ],
        },
      };

      const undo = planner.planIntent(
        descriptor,
        makeHistoryContext(2, "undo", recipe),
      );
      expect(undo.preview.delta).toBe(recipe.inversePreview);
      expect(
        planner
          .nextAttempt(undo.plan, makePlanContext(2, "undo", []))
          ?.materializeEditRequest(),
      ).toMatchObject({ kind: "split", request: { nodeId: 101n } });

      const redo = planner.planIntent(
        descriptor,
        makeHistoryContext(3, "redo", recipe),
      );
      expect(
        planner
          .nextAttempt(redo.plan, makePlanContext(3, "redo", []))
          ?.materializeEditRequest(),
      ).toMatchObject({
        kind: "merge",
        request: { fromNodeId: 201n, toNodeId: 101n },
      });
    });
  });
});
