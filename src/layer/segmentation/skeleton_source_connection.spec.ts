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

import { afterEach, describe, expect, it, vi } from "vitest";

import { emptyInvalidCoordinateSpace } from "#src/coordinate_transform.js";
import { CatmaidSpatialSkeletonEditCommands } from "#src/datasource/catmaid/spatial_skeleton_edit/command_factories.js";
import type {
  LayerSelectedValues,
  UserLayer,
  UserLayerSelectionState,
} from "#src/layer/index.js";
import { TrackableDataSelectionState } from "#src/layer/index.js";
import { SkeletonNodeSelection } from "#src/layer/segmentation/skeleton_node_selection.js";
import { SkeletonSourceConnection } from "#src/layer/segmentation/skeleton_source_connection.js";
import type { SegmentationGroupState } from "#src/segmentation_display_state/frontend.js";
import { SkeletonEdgeDirection, type SkeletonNode } from "#src/skeleton/api.js";
import { SpatialSkeletonActions } from "#src/skeleton/edit/edit_commands.js";
import { SpatialSkeletonEditSession } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import {
  executeSpatialSkeletonDeleteNode,
  executeSpatialSkeletonMerge,
  executeSpatialSkeletonMoveNode,
} from "#src/skeleton/edit/submit_edits.js";
import type { SpatialSkeletonResolvedPreviewUiHints } from "#src/skeleton/edit_queue/preview_ui_hints.js";
import { resetGlobalSpatialSkeletonEditRequestLockForTesting } from "#src/skeleton/edit_queue/request_scheduler.js";
import { SkeletonFindPathState } from "#src/skeleton/find_path/find_path.js";
import type { SkeletonNodeAccess } from "#src/skeleton/navigation.js";
import type { MultiscaleSpatiallyIndexedSkeletonSource } from "#src/skeleton/spatial/frontend.js";
import type { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { WatchableValue } from "#src/trackable_value.js";
import { Uint64OrderedSet } from "#src/uint64_ordered_set.js";
import { Uint64Set } from "#src/uint64_set.js";
import { RefCounted } from "#src/util/disposable.js";
import { mat4 } from "#src/util/geom.js";
import { HttpError } from "#src/util/http_request.js";
import { NullarySignal } from "#src/util/signal.js";

function makeEditableSource(
  options: { omitReroot?: boolean } = {},
): Record<string, unknown> {
  const commands = new CatmaidSpatialSkeletonEditCommands({
    getClient: () => ({}) as any,
  });
  return {
    editPlannerProvider: commands.editPlannerProvider,
    addNodesCommand: commands.addNodesCommand,
    deleteNodesCommand: commands.deleteNodesCommand,
    ...(options.omitReroot ? {} : { rerootCommand: commands.rerootCommand }),
  };
}

function makeSkeletonLayer(
  editableSource: unknown,
  options: { hiddenObjectAlpha?: number } = {},
) {
  return {
    editableSource,
    getNode: () => undefined,
    displayState: {
      hiddenObjectAlpha: new WatchableValue(options.hiddenObjectAlpha ?? 0.5),
    },
  } as unknown as SpatiallyIndexedSkeletonLayer;
}

function makeDeletingSkeletonLayer(
  getCachedNode: (nodeId: bigint) => SkeletonNode | undefined,
) {
  const client = {
    baseUrl: "https://catmaid.example.test",
    projectId: 1,
    deleteNode: vi.fn(),
  };
  const commands = new CatmaidSpatialSkeletonEditCommands({
    getClient: () => client as any,
  });
  const source = {
    editPlannerProvider: commands.editPlannerProvider,
    deleteNodesCommand: commands.deleteNodesCommand,
    edgeDirection: SkeletonEdgeDirection.CHILD_TO_PARENT,
    getSkeletonManifest: async () => ({ fragmentKeys: [] }),
    getSkeletonFragment: async () => ({ nodes: [], edges: [] }),
  };
  const skeletonLayer = {
    fragmentSource: source,
    editableSource: source,
    getNode: (nodeId: bigint) => getCachedNode(nodeId),
  } as unknown as SpatiallyIndexedSkeletonLayer;
  return { skeletonLayer, client };
}

function makeConnection(
  options: {
    skeletonLayer?: SpatiallyIndexedSkeletonLayer;
    spatialSkeletonEditSession?: SpatialSkeletonEditSession;
  } = {},
) {
  const spatialSkeletonEditSession =
    options.spatialSkeletonEditSession ?? new SpatialSkeletonEditSession();
  const layerSelectedValues = {
    changed: new NullarySignal(),
    mouseState: { active: false },
  } as unknown as LayerSelectedValues;
  const selectionState = new TrackableDataSelectionState(
    new WatchableValue(emptyInvalidCoordinateSpace),
    layerSelectedValues,
  );
  selectionState.location.visible = true;
  const layer = {
    manager: {
      layerSelectedValues,
      root: {
        selectionState,
        globalPosition: new WatchableValue(new Float32Array(3)),
      },
    },
    renderLayers: [],
    initializeSelectionState(state: UserLayerSelectionState) {
      state.value = undefined;
      (state as { nodeId?: bigint }).nodeId = undefined;
    },
    setLayerPosition: vi.fn(),
  } as unknown as UserLayer;
  const skeletonNodeAccess = new WatchableValue<SkeletonNodeAccess | undefined>(
    {
      getSegmentNodes: () => [],
      parentsInferred: false,
      nodesChanged: new NullarySignal(),
      hasPickableNodes: false,
      displayState: { transform: new WatchableValue(undefined as any) },
    },
  );
  const spatiallyIndexedSkeletonLayer = new WatchableValue<
    SpatiallyIndexedSkeletonLayer | undefined
  >(options.skeletonLayer);
  const selection = new SkeletonNodeSelection({
    layer,
    skeletonNodeAccess,
    spatiallyIndexedSkeletonLayer,
    spatialSkeletonEditSession,
  });
  const group = {
    visibleSegments: new Uint64Set(),
    temporaryVisibleSegments: new Uint64Set(),
    selectedSegments: new Uint64OrderedSet(),
  };
  const overlaySegments = {
    remap: vi.fn(),
    retain: vi.fn(),
    clear: vi.fn(),
  } as unknown as SkeletonOverlaySegments;
  const connection = new SkeletonSourceConnection({
    spatialSkeletonEditSession,
    selection,
    overlaySegments,
    segmentationGroupState: new WatchableValue(
      group as unknown as SegmentationGroupState,
    ),
    skeletonNodeAccess,
    spatiallyIndexedSkeletonLayer,
  });
  return {
    connection,
    skeletonNodeAccess,
    overlaySegments,
    spatialSkeletonEditSession,
    selection,
    selectionState,
    layer,
    group,
  };
}

function makeHints(
  hints: Partial<SpatialSkeletonResolvedPreviewUiHints>,
): SpatialSkeletonResolvedPreviewUiHints {
  return {
    nodeIdRemappings: new Map(),
    segmentIdRemappings: new Map(),
    segmentVisibility: [],
    retainSegmentIds: [],
    selectedNode: undefined,
    ...hints,
  } as SpatialSkeletonResolvedPreviewUiHints;
}

// An unanswered edit request keeps the page-wide request lock after disposal.
afterEach(() => {
  resetGlobalSpatialSkeletonEditRequestLockForTesting();
});

describe("local SWC export", () => {
  function setup(editable = false) {
    const fixture = makeConnection({
      skeletonLayer: makeSkeletonLayer(
        editable ? makeEditableSource() : undefined,
      ),
    });
    const nodes: SkeletonNode[] = [
      { nodeId: 101n, segmentId: 10n, position: [0, 0, 0] },
      {
        nodeId: 102n,
        parentNodeId: 101n,
        segmentId: 10n,
        position: [1000, 0, 0],
      },
      {
        nodeId: 103n,
        parentNodeId: 102n,
        segmentId: 10n,
        position: [3000, 0, 0],
      },
    ];
    const trees = new Map<bigint, SkeletonNode[]>([
      [10n, nodes],
      [20n, [{ nodeId: 201n, segmentId: 20n, position: [1000, 0, 0] }]],
      [30n, []],
    ]);
    const access: SkeletonNodeAccess = {
      ...fixture.skeletonNodeAccess.value!,
      getSegmentNodes: (id) => trees.get(id),
      getExportGeometry: () => ({ toNanometers: mat4.create() }),
    };
    fixture.skeletonNodeAccess.value = access;
    return {
      ...fixture,
      nodes,
      access,
      display: fixture.spatialSkeletonEditSession.spatialSkeletonDisplay,
    };
  }

  it("exports read-only data with caller options and parent provenance", () => {
    const { connection, skeletonNodeAccess, access } = setup();
    skeletonNodeAccess.value = { ...access, parentsInferred: true };
    const text = connection.exportSkeletonAsSwc(20n, {
      resolveNodeAttributes: () => ({ type: 3 }),
    });
    expect(text).toContain("Parents inferred");
    expect(text).toContain("1 3 1 0 0 0 -1");
  });

  it("ignores spatial previews when exporting a non-spatial skeleton with the same ID", () => {
    const { connection, skeletonNodeAccess, spatialSkeletonEditSession } =
      makeConnection();
    skeletonNodeAccess.value = {
      ...skeletonNodeAccess.value!,
      parentsInferred: true,
      getSegmentNodes: (segmentId) => [
        { nodeId: 0n, segmentId, position: [1000, 0, 0] },
      ],
      getExportGeometry: () => ({ toNanometers: mat4.create() }),
    };
    const display = spatialSkeletonEditSession.spatialSkeletonDisplay;
    display.value = {
      ...display.value,
      pendingEdits: [
        {
          intentId: 1,
          sequence: 1,
          direction: "execute",
          kind: "split",
          lifecycle: "preparing",
          segmentIds: [10n],
        },
      ],
    };

    expect(connection.getSwcExportDisabledReason(10n)).toBeUndefined();
    expect(connection.exportSkeletonAsSwc(10n)).toContain("1 0 1 0 0 0 -1");
  });

  it("exports the local preview without waiting for authority", () => {
    const {
      connection,
      nodes,
      display,
      selection,
      spatialSkeletonEditSession: { commandHistory },
    } = setup(true);
    nodes[1] = {
      ...nodes[1],
      position: [2000, 1000, 1000],
      attributes: { radius: [40] },
    };
    const provisional = (1n << 64n) - 1n;
    nodes[2] = {
      ...nodes[2],
      nodeId: provisional,
      position: [4000, 1000, 1000],
    };
    display.value = { ...display.value, provisionalNodeIds: [provisional] };
    selection.select(102n, true, {
      segmentId: 10n,
      position: new Float32Array(nodes[1].position),
    });
    commandHistory.confirm(commandHistory.stageExecute("replace leaf"));
    const snapshot = () =>
      structuredClone({
        nodes,
        selected: selection.selected.value,
        undo: commandHistory.undoLabel.value,
      });
    const before = snapshot();
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockRejectedValue(new Error("unexpected fetch"));
    try {
      expect(connection.getSwcExportDisabledReason(10n)).toBeUndefined();
      const text = connection.exportSkeletonAsSwc(10n);
      expect(text).toContain("2 0 2 1 1 0.04 1\n3 0 4 1 1 0 2\n");
      expect(
        text
          .trim()
          .split("\n")
          .filter((line) => !line.startsWith("#")),
      ).toHaveLength(3);
      expect(fetchSpy).not.toHaveBeenCalled();
      const after = snapshot();
      expect(after).toEqual(before);
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it("a split marker for a previous numeric alias blocks only its stable owner", () => {
    const { connection, display } = setup(true);
    const stableHandle = { kind: "segment", stableId: "segment:10" } as const;
    display.value = {
      ...display.value,
      activeStableOwners: [{ segmentId: 10n, stableHandle }],
      pendingEdits: [
        {
          intentId: 1,
          sequence: 1,
          direction: "execute",
          kind: "split",
          lifecycle: "preparing",
          segmentIds: [99n],
          stableSegmentHandles: [stableHandle],
        },
      ],
    };
    expect(connection.getSwcExportDisabledReason(10n)).toMatch(/prepar/i);
    expect(() => connection.exportSkeletonAsSwc(10n)).toThrow(/prepar/i);
    expect(connection.getSwcExportDisabledReason(20n)).toBeUndefined();
    expect(connection.getSwcExportDisabledReason(99n)).toMatch(/prepar/i);
  });

  it("an edit queued behind another skeleton's unfinished preview blocks export until it is shown", async () => {
    const makeNode = (nodeId: bigint, segmentId: bigint): SkeletonNode => ({
      nodeId,
      segmentId,
      position: new Float32Array([1000, 0, 0]),
    });
    const cachedMergeNode = makeNode(101n, 11n);
    const uncachedMergeNode = makeNode(201n, 17n);
    const movedNode = makeNode(301n, 23n);
    let finishLoading!: () => void;
    const loading = new Promise<void>((resolve) => {
      finishLoading = resolve;
    });
    const commands = new CatmaidSpatialSkeletonEditCommands({
      getClient: () =>
        ({
          baseUrl: "https://catmaid.example.test",
          projectId: 1,
          mergeSkeletons: () => new Promise(() => {}),
        }) as any,
    });
    const source = {
      editPlannerProvider: commands.editPlannerProvider,
      mergeSkeletonsCommand: commands.mergeSkeletonsCommand,
      moveNodesCommand: commands.moveNodesCommand,
      edgeDirection: SkeletonEdgeDirection.CHILD_TO_PARENT,
      getSkeletonManifest: async () => ({ fragmentKeys: ["skeleton"] }),
      getSkeletonFragment: async () => {
        await loading;
        return { nodes: [uncachedMergeNode], edges: [] };
      },
    };
    const session = new SpatialSkeletonEditSession();
    const { connection, skeletonNodeAccess } = makeConnection({
      spatialSkeletonEditSession: session,
      skeletonLayer: {
        fragmentSource: source,
        editableSource: source,
        getNode: (nodeId: bigint) => session.getCachedNode(nodeId),
        displayState: { hiddenObjectAlpha: new WatchableValue(0.5) },
      } as unknown as SpatiallyIndexedSkeletonLayer,
    });
    session.replaceCachedSegmentSnapshots([
      [11n, [cachedMergeNode]],
      [23n, [movedNode]],
    ]);
    skeletonNodeAccess.value = {
      ...skeletonNodeAccess.value!,
      getSegmentNodes: (segmentId) => session.getCachedSegmentNodes(segmentId),
      getExportGeometry: () => ({ toNanometers: mat4.create() }),
    };

    const merge = executeSpatialSkeletonMerge(
      connection,
      cachedMergeNode,
      uncachedMergeNode,
    );
    void merge.catch(() => {});
    await merge.acceptedByQueue;
    expect(connection.getSwcExportDisabledReason(11n)).toMatch(/prepar/i);
    expect(connection.getSwcExportDisabledReason(23n)).toBeUndefined();

    const move = executeSpatialSkeletonMoveNode(connection, {
      node: movedNode,
      nextPositionInModelSpace: new Float32Array([2000, 0, 0]),
    });
    void move.catch(() => {});
    await move.acceptedByQueue;
    expect(connection.getSwcExportDisabledReason(23n)).toMatch(/prepar/i);
    expect(() => connection.exportSkeletonAsSwc(23n)).toThrow(/prepar/i);

    finishLoading();
    await move;
    expect(connection.getSwcExportDisabledReason(23n)).toBeUndefined();
    expect(connection.exportSkeletonAsSwc(23n)).toContain("1 0 2 0 0 0 -1");
    session.dispose();
  });

  it("no selection, unavailable geometry, unloaded, empty, removed and reload states fail closed", () => {
    const {
      connection,
      display,
      access,
      skeletonNodeAccess,
      spatialSkeletonEditSession,
    } = setup();
    function disabled(id: bigint | undefined, expectedReason: RegExp) {
      const reason = connection.getSwcExportDisabledReason(id);
      expect(reason).toMatch(expectedReason);
      if (id !== undefined)
        expect(() => connection.exportSkeletonAsSwc(id)).toThrow(reason);
    }
    disabled(undefined, /select/i);
    disabled(40n, /load/i);
    disabled(30n, /load/i);
    skeletonNodeAccess.value = { ...access, getExportGeometry: undefined };
    disabled(10n, /geometry/i);
    skeletonNodeAccess.value = access;
    display.value = { ...display.value, removedSegmentIds: [10n] };
    disabled(10n, /select/i);
    spatialSkeletonEditSession.latchReloadRequired({
      reason: "authority-indeterminate",
      authority: "indeterminate",
      intentId: 1,
      cause: new Error("lost response"),
    });
    disabled(20n, /reload/i);
  });
});

describe("SkeletonSourceConnection", () => {
  it("edit actions are unavailable while the page needs a reload", () => {
    const { connection, spatialSkeletonEditSession } = makeConnection({
      skeletonLayer: makeSkeletonLayer(makeEditableSource()),
    });
    const deleteNodes = SpatialSkeletonActions.deleteNodes;
    expect(connection.getActionsDisabledReason(deleteNodes)).toBeUndefined();
    spatialSkeletonEditSession.latchReloadRequired({
      reason: "authority-indeterminate",
      authority: "indeterminate",
      intentId: 1,
      cause: new Error("lost response"),
    });
    expect(connection.getActionsDisabledReason(deleteNodes)).toMatch(/reload/i);
    expect(connection.getInspectionDisabledReason()).toBeUndefined();
  });

  it("a read-only skeleton source explains that editing is not possible", () => {
    const { connection } = makeConnection({
      skeletonLayer: makeSkeletonLayer(undefined),
    });
    expect(
      connection.getActionsDisabledReason(SpatialSkeletonActions.addNodes),
    ).toBe("The active spatial skeleton source is read-only.");
    expect(connection.getInspectionDisabledReason()).toBeUndefined();
  });

  it("a source without an action names the missing action in the disabled reason", () => {
    const { connection } = makeConnection({
      skeletonLayer: makeSkeletonLayer(
        makeEditableSource({ omitReroot: true }),
      ),
    });
    expect(
      connection.getActionsDisabledReason([
        SpatialSkeletonActions.addNodes,
        SpatialSkeletonActions.reroot,
      ]),
    ).toBe(
      "The active spatial skeleton source does not support skeleton rerooting.",
    );
    expect(
      connection.getActionsDisabledReason(SpatialSkeletonActions.addNodes),
    ).toBeUndefined();
  });

  it("only a change to a different skeleton source ends editing and clears pending edits, undo history and edited skeletons", () => {
    const { connection, spatialSkeletonEditSession, overlaySegments } =
      makeConnection();
    const firstSource = {} as MultiscaleSpatiallyIndexedSkeletonSource;
    const secondSource = {} as MultiscaleSpatiallyIndexedSkeletonSource;
    const { commandHistory } = spatialSkeletonEditSession;
    const startEditing = () => {
      spatialSkeletonEditSession.editMode.value = true;
      spatialSkeletonEditSession.setMergeAnchor(5n);
      spatialSkeletonEditSession.setPendingNodePosition(7n, [1, 2, 3]);
      commandHistory.confirm(commandHistory.stageExecute("add node"));
    };

    connection.sourceChanged(firstSource);
    startEditing();
    connection.sourceChanged(firstSource);
    expect(spatialSkeletonEditSession.editMode.value).toBe(true);
    expect(spatialSkeletonEditSession.mergeAnchorNodeId.value).toBe(5n);
    expect(spatialSkeletonEditSession.getPendingNodePosition(7n)).toBeDefined();
    expect(commandHistory.undoLabel.value).toBe("add node");
    expect(overlaySegments.clear).not.toHaveBeenCalled();

    connection.sourceChanged(secondSource);
    expect(spatialSkeletonEditSession.editMode.value).toBe(false);
    expect(spatialSkeletonEditSession.mergeAnchorNodeId.value).toBeUndefined();
    expect(
      spatialSkeletonEditSession.getPendingNodePosition(7n),
    ).toBeUndefined();
    expect(commandHistory.canUndo.value).toBe(false);
    expect(overlaySegments.clear).toHaveBeenCalledOnce();

    startEditing();
    connection.sourceChanged(undefined);
    expect(spatialSkeletonEditSession.editMode.value).toBe(false);
    expect(spatialSkeletonEditSession.mergeAnchorNodeId.value).toBeUndefined();
    expect(commandHistory.canUndo.value).toBe(false);
  });

  it("an edit shown before it is saved clears the shown Find Path result", () => {
    const { connection, spatialSkeletonEditSession } = makeConnection();
    const findPathState = new SkeletonFindPathState();
    const lifetime = new RefCounted();
    connection.attachFindPath(
      {
        skeletonLayer: makeSkeletonLayer(undefined),
        state: findPathState,
        annotationController: {} as any,
      },
      lifetime,
    );
    const result = [{ nodeId: 1n, segmentId: 5n, position: [0, 0, 0] }];

    findPathState.setResult(result as any);
    spatialSkeletonEditSession.nodeDataVersion.value += 1;
    expect(findPathState.result).toBe(result);

    vi.spyOn(spatialSkeletonEditSession, "hasUnconfirmedEdits").mockReturnValue(
      true,
    );
    spatialSkeletonEditSession.nodeDataVersion.value += 1;
    expect(findPathState.result).toBeUndefined();

    lifetime.dispose();
    expect(connection.getFindPathContext()).toBeUndefined();
  });

  it("a renumbered skeleton stays visible and selected after the server confirms an edit", () => {
    const skeletonLayer = makeSkeletonLayer(undefined);
    const { connection, group, overlaySegments } = makeConnection({
      skeletonLayer,
    });
    group.visibleSegments.add(5n);
    group.temporaryVisibleSegments.add(5n);
    group.selectedSegments.add(5n);

    connection.applySpatialSkeletonPreviewUiHints(
      makeHints({ segmentIdRemappings: new Map([[5n, 9n]]) }),
    );

    expect(group.visibleSegments.has(9n)).toBe(true);
    expect(group.visibleSegments.has(5n)).toBe(false);
    expect(group.selectedSegments.has(9n)).toBe(true);
    expect(group.selectedSegments.has(5n)).toBe(false);
    expect(overlaySegments.remap).toHaveBeenCalledWith(new Map([[5n, 9n]]));
  });

  it("a split-off skeleton is not made visible or starred while hidden skeletons are drawn", () => {
    const { connection, group } = makeConnection({
      skeletonLayer: makeSkeletonLayer(undefined, { hiddenObjectAlpha: 0.3 }),
    });

    connection.applySpatialSkeletonPreviewUiHints(
      makeHints({
        segmentVisibility: [
          {
            segmentId: 24n,
            visible: true,
            unlessHiddenSegmentsDrawn: true,
            deselect: false,
          },
        ],
      }),
    );

    expect(group.visibleSegments.has(24n)).toBe(false);
    expect(group.temporaryVisibleSegments.has(24n)).toBe(false);
    expect(group.selectedSegments.has(24n)).toBe(false);
  });

  it("a split-off skeleton is made visible when hidden skeletons are not drawn, so it does not vanish", () => {
    const { connection, group } = makeConnection({
      skeletonLayer: makeSkeletonLayer(undefined, { hiddenObjectAlpha: 0 }),
    });

    connection.applySpatialSkeletonPreviewUiHints(
      makeHints({
        segmentVisibility: [
          {
            segmentId: 24n,
            visible: true,
            unlessHiddenSegmentsDrawn: true,
            deselect: false,
          },
        ],
      }),
    );

    expect(group.visibleSegments.has(24n)).toBe(true);
    expect(group.temporaryVisibleSegments.has(24n)).toBe(true);
  });

  it("deleting the last node of a skeleton hides and deselects it", () => {
    const { connection, group, selection } = makeConnection({
      skeletonLayer: makeSkeletonLayer(undefined),
    });
    group.visibleSegments.add(5n);
    group.temporaryVisibleSegments.add(5n);
    group.selectedSegments.add(5n);
    selection.select(3n, true, {
      segmentId: 5n,
      position: new Float32Array([1, 2, 3]),
    });

    connection.applySpatialSkeletonPreviewUiHints(
      makeHints({
        segmentVisibility: [{ segmentId: 5n, visible: false, deselect: true }],
        selectedNode: { kind: "clear" },
      } as Partial<SpatialSkeletonResolvedPreviewUiHints>),
    );

    expect(group.visibleSegments.has(5n)).toBe(false);
    expect(group.temporaryVisibleSegments.has(5n)).toBe(false);
    expect(group.selectedSegments.has(5n)).toBe(false);
    expect(selection.selected.value).toBeUndefined();
  });

  it("a rejected delete restores the skeleton's visibility and the pinned node", async () => {
    const spatialSkeletonEditSession = new SpatialSkeletonEditSession();
    const { skeletonLayer, client } = makeDeletingSkeletonLayer((nodeId) =>
      spatialSkeletonEditSession.getCachedNode(nodeId),
    );
    const { connection, group, selection, selectionState, layer } =
      makeConnection({ skeletonLayer, spatialSkeletonEditSession });
    const node = {
      nodeId: 725n,
      segmentId: 87n,
      position: new Float32Array([4, 5, 6]),
    };
    spatialSkeletonEditSession.replaceCachedSegmentSnapshots([[87n, [node]]]);
    group.visibleSegments.add(87n);
    selection.select(node.nodeId, true, node);
    let rejectDelete: ((error: Error) => void) | undefined;
    client.deleteNode.mockImplementation(
      () =>
        new Promise((_, reject) => {
          rejectDelete = reject;
        }),
    );
    const readLayerEntry = () =>
      selectionState.value?.layers.find((entry) => entry.layer === layer)
        ?.state as (UserLayerSelectionState & { nodeId?: bigint }) | undefined;

    const execution = executeSpatialSkeletonDeleteNode(connection, node);
    await execution;
    await vi.waitFor(() => expect(rejectDelete).toBeDefined());
    expect(readLayerEntry()?.nodeId).toBeUndefined();
    expect(group.visibleSegments.has(87n)).toBe(false);

    rejectDelete!(
      new HttpError(
        "https://catmaid.example.test/1/treenode/delete",
        409,
        "Conflict",
      ),
    );

    expect(await execution.settled).toMatchObject({
      outcome: "unchanged",
      reason: "rejected",
    });
    expect(readLayerEntry()).toMatchObject({ nodeId: 725n, value: 87n });
    expect(group.visibleSegments.has(87n)).toBe(true);
    expect(spatialSkeletonEditSession.getCachedNode(725n)).toMatchObject(node);
    spatialSkeletonEditSession.dispose();
  });
});
