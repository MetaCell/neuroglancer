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
import { SharedDisjointUint64Sets } from "#src/shared_disjoint_sets.js";

import { emptyInvalidCoordinateSpace } from "#src/coordinate_transform.js";
import { CredentialsProvider } from "#src/credentials_provider/index.js";
import {
  CatmaidClient,
  type CatmaidToken,
} from "#src/datasource/catmaid/api.js";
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
import type { SkeletonNode } from "#src/skeleton/api.js";
import { SkeletonEdgeDirection } from "#src/skeleton/api.js";
import { createSpatialSkeletonQueueInputPreparation } from "#src/skeleton/edit/queue_input_preparation.js";
import {
  ensureSpatialSkeletonEditQueue,
  SpatialSkeletonEditSession,
} from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type { EditableSkeletonSource } from "#src/skeleton/edit_queue/api.js";
import { SpatialSkeletonActions } from "#src/skeleton/edit_queue/edit_commands.js";
import type { SpatialSkeletonResolvedPreviewUiHints } from "#src/skeleton/edit_queue/preview_ui_hints.js";
import type { SkeletonNodeAccess } from "#src/skeleton/navigation.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import type { MultiscaleSpatiallyIndexedSkeletonSource } from "#src/skeleton/spatial/frontend.js";
import { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { WatchableValue } from "#src/trackable_value.js";
import { Uint64OrderedSet } from "#src/uint64_ordered_set.js";
import { Uint64Set } from "#src/uint64_set.js";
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

function makeCatmaidClient() {
  const credentialsProvider =
    new (class extends CredentialsProvider<CatmaidToken> {
      get = async () => ({
        generation: 1,
        credentials: { token: "token", kind: "personal" as const },
      });
    })();
  return new CatmaidClient("https://catmaid.example", 1, credentialsProvider);
}

function makeCatmaidFetch(respond: (endpoint: string) => Promise<Response>) {
  const endpoints: string[] = [];
  vi.stubGlobal("fetch", (input: string) => {
    const endpoint = new URL(input).pathname.replace(/^\/\d+\//, "");
    endpoints.push(endpoint);
    return respond(endpoint);
  });
  return endpoints;
}

function makeCatmaidSkeletonLayer(
  store: CompleteSkeletonStore,
  getSkeleton: (
    segmentId: bigint,
    signal: AbortSignal,
  ) => Promise<SkeletonNode[]> = async () => [],
) {
  const client = makeCatmaidClient();
  const commands = new CatmaidSpatialSkeletonEditCommands({
    getClient: () => client,
  });
  const source = {
    editPlannerProvider: commands.editPlannerProvider,
    edgeDirection: SkeletonEdgeDirection.CHILD_TO_PARENT,
    getSkeletonManifest: async () => ({ fragmentKeys: ["skeleton"] }),
    getSkeletonFragment: async (
      segmentId: bigint,
      _fragmentKey: string,
      signal: AbortSignal,
    ) => ({ nodes: await getSkeleton(segmentId, signal), edges: [] }),
  };
  const skeletonLayer = {
    fragmentSource: source,
    editableSource: source,
    getNode: (nodeId: bigint) => store.getNode(nodeId),
  } as unknown as SpatiallyIndexedSkeletonLayer;
  return {
    skeletonLayer,
    source: source as unknown as EditableSkeletonSource,
    commands,
  };
}

function makeConnection(
  options: {
    skeletonLayer?: SpatiallyIndexedSkeletonLayer;
    spatialSkeletonEditSession?: SpatialSkeletonEditSession;
  } = {},
) {
  const spatialSkeletonEditSession =
    options.spatialSkeletonEditSession ??
    new SpatialSkeletonEditSession(new CompleteSkeletonStore());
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
    } as unknown as SkeletonNodeAccess,
  );
  const spatiallyIndexedSkeletonLayer = new WatchableValue<
    SpatiallyIndexedSkeletonLayer | undefined
  >(options.skeletonLayer);
  const selection = new SkeletonNodeSelection({
    layer,
    skeletonNodeAccess,
    spatiallyIndexedSkeletonLayer,
    skeletonStore: spatialSkeletonEditSession.store,
  });
  const group = {
    visibleSegments: new Uint64Set(),
    temporaryVisibleSegments: new Uint64Set(),
    selectedSegments: new Uint64OrderedSet(),
    segmentEquivalences: new SharedDisjointUint64Sets(),
  };
  const segmentationGroupState = new WatchableValue(
    group as unknown as SegmentationGroupState,
  );
  const overlaySegments = new SkeletonOverlaySegments({
    segmentationGroupState,
    skeletonStore: spatialSkeletonEditSession.store,
    editDisplay: spatialSkeletonEditSession.display,
    draggedNode: spatialSkeletonEditSession.editTool.draggedNode,
  });
  const connection = new SkeletonSourceConnection({
    spatialSkeletonEditSession,
    selection,
    overlaySegments,
    segmentationGroupState,
    skeletonNodeAccess,
    spatiallyIndexedSkeletonLayer,
  });
  return {
    connection,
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
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("SkeletonSourceConnection", () => {
  it("edit actions are unavailable while the page needs a reload", () => {
    const { connection, spatialSkeletonEditSession } = makeConnection({
      skeletonLayer: makeSkeletonLayer(makeEditableSource()),
    });
    const deleteNodes = [SpatialSkeletonActions.deleteNodes];
    expect(connection.getActionsDisabledReason(deleteNodes)).toBeUndefined();
    spatialSkeletonEditSession.markReloadRequired(
      { reason: "authority-indeterminate", intentId: 1 },
      { origin: undefined },
    );
    expect(connection.getActionsDisabledReason(deleteNodes)).toBe(
      "Reload the page before making more skeleton edits.",
    );
    expect(connection.getInspectionDisabledReason()).toBeUndefined();
  });

  it("a read-only skeleton source explains that editing is not possible", () => {
    const { connection } = makeConnection({
      skeletonLayer: makeSkeletonLayer(undefined),
    });
    expect(
      connection.getActionsDisabledReason([SpatialSkeletonActions.addNodes]),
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
    ).toBe("The active skeleton source does not support skeleton rerooting.");
    expect(
      connection.getActionsDisabledReason([SpatialSkeletonActions.addNodes]),
    ).toBeUndefined();
  });

  it("a change to the same skeleton source keeps Undo history and loaded skeletons", () => {
    const { connection, spatialSkeletonEditSession, overlaySegments } =
      makeConnection();
    const { commandHistory, store } = spatialSkeletonEditSession;
    const source = {} as MultiscaleSpatiallyIndexedSkeletonSource;
    connection.sourceChanged(source);
    store.replaceSegmentNodes([
      [11n, [{ nodeId: 7n, segmentId: 11n, position: [1, 2, 3] }]],
    ]);
    commandHistory.confirm(commandHistory.pushExecute("add node"));
    overlaySegments.retain(11n);

    connection.sourceChanged(source);

    expect(store.getNode(7n)).toBeDefined();
    expect(commandHistory.undoLabel.value).toBe("add node");
    expect(overlaySegments.getRetainedSegmentIds()).toEqual([11n]);
  });

  it("a change to a different skeleton source forgets Undo history and loaded skeletons", () => {
    const { connection, spatialSkeletonEditSession, overlaySegments } =
      makeConnection();
    const { commandHistory, store } = spatialSkeletonEditSession;
    connection.sourceChanged({} as MultiscaleSpatiallyIndexedSkeletonSource);
    store.replaceSegmentNodes([
      [11n, [{ nodeId: 7n, segmentId: 11n, position: [1, 2, 3] }]],
    ]);
    commandHistory.confirm(commandHistory.pushExecute("add node"));
    overlaySegments.retain(11n);

    connection.sourceChanged({} as MultiscaleSpatiallyIndexedSkeletonSource);

    expect(store.getNode(7n)).toBeUndefined();
    expect(commandHistory.canUndo.value).toBe(false);
    expect(overlaySegments.getRetainedSegmentIds()).toEqual([]);
  });

  it("a source reset during an edit's download cancels the edit and frees its skeletons", async () => {
    const endpoints = makeCatmaidFetch(() => new Promise(() => {}));
    const store = new CompleteSkeletonStore();
    const spatialSkeletonEditSession = new SpatialSkeletonEditSession(store);
    let downloadSignal: AbortSignal | undefined;
    const { skeletonLayer, source, commands } = makeCatmaidSkeletonLayer(
      store,
      (_segmentId, signal) => {
        downloadSignal = signal;
        return new Promise(() => {});
      },
    );
    const { connection } = makeConnection({
      skeletonLayer,
      spatialSkeletonEditSession,
    });
    connection.sourceChanged({} as MultiscaleSpatiallyIndexedSkeletonSource);
    store.replaceSegmentNodes([
      [11n, [{ nodeId: 110n, segmentId: 11n, position: [1, 2, 3] }]],
    ]);
    ensureSpatialSkeletonEditQueue(connection, source);
    const command = commands.mergeSkeletonsCommand.createCommand({
      firstNode: { nodeId: 110n, segmentId: 11n },
      secondNode: { nodeId: 210n, segmentId: 21n },
    });
    const execution = spatialSkeletonEditSession.executeEdit(
      command,
      createSpatialSkeletonQueueInputPreparation(connection, command),
    );
    void execution.catch(() => undefined);
    await vi.waitFor(() => expect(downloadSignal).toBeDefined());

    connection.sourceChanged({} as MultiscaleSpatiallyIndexedSkeletonSource);

    expect(downloadSignal?.aborted).toBe(true);
    await expect(execution.outcome).resolves.toMatchObject({
      status: "unchanged",
      reason: "not-started",
    });
    expect(spatialSkeletonEditSession.getEditQueueRows()).toEqual([]);
    expect(store.getSegmentNodes(11n)).toBeUndefined();
    expect(endpoints).toEqual([]);
  });

  it("a renumbered skeleton stays visible and selected after the server confirms an edit", () => {
    const { connection, group, overlaySegments } = makeConnection({
      skeletonLayer: makeSkeletonLayer(undefined),
    });
    group.visibleSegments.add(5n);
    group.temporaryVisibleSegments.add(5n);
    group.selectedSegments.add(5n);
    overlaySegments.retain(5n);

    connection.previewHintTarget.apply(
      makeHints({ segmentIdRemappings: new Map([[5n, 9n]]) }),
    );

    expect(group.visibleSegments.has(9n)).toBe(true);
    expect(group.visibleSegments.has(5n)).toBe(false);
    expect(group.selectedSegments.has(9n)).toBe(true);
    expect(group.selectedSegments.has(5n)).toBe(false);
    expect(overlaySegments.getRetainedSegmentIds()).toEqual([9n]);
  });

  it("a split-off skeleton is not made visible or starred while hidden skeletons are drawn", () => {
    const { connection, group } = makeConnection({
      skeletonLayer: makeSkeletonLayer(undefined, { hiddenObjectAlpha: 0.3 }),
    });

    connection.previewHintTarget.apply(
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

    connection.previewHintTarget.apply(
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

    connection.previewHintTarget.apply(
      makeHints({
        segmentVisibility: [{ segmentId: 5n, visible: false, deselect: true }],
        selectedNode: { kind: "clear" },
      }),
    );

    expect(group.visibleSegments.has(5n)).toBe(false);
    expect(group.temporaryVisibleSegments.has(5n)).toBe(false);
    expect(group.selectedSegments.has(5n)).toBe(false);
    expect(selection.selected.value).toBeUndefined();
  });

  it("a rejected delete restores the skeleton's visibility and the pinned node", async () => {
    const deleteAnswer = Promise.withResolvers<Response>();
    makeCatmaidFetch(() => deleteAnswer.promise);
    const store = new CompleteSkeletonStore();
    const spatialSkeletonEditSession = new SpatialSkeletonEditSession(store);
    const { skeletonLayer, source, commands } = makeCatmaidSkeletonLayer(store);
    const { connection, group, selection, selectionState, layer } =
      makeConnection({ skeletonLayer, spatialSkeletonEditSession });
    const node = { nodeId: 725n, segmentId: 87n, position: [4, 5, 6] };
    store.replaceSegmentNodes([[87n, [node]]]);
    group.visibleSegments.add(87n);
    selection.select(node.nodeId, true, node);
    const readLayerEntry = () =>
      selectionState.value?.layers.find((entry) => entry.layer === layer)
        ?.state as (UserLayerSelectionState & { nodeId?: bigint }) | undefined;

    ensureSpatialSkeletonEditQueue(connection, source);
    const command = commands.deleteNodesCommand.createCommand(node);
    const execution = spatialSkeletonEditSession.executeEdit(
      command,
      createSpatialSkeletonQueueInputPreparation(connection, command),
    );
    await execution;
    expect(readLayerEntry()?.nodeId).toBeUndefined();
    expect(group.visibleSegments.has(87n)).toBe(false);

    deleteAnswer.resolve(new Response("", { status: 409 }));

    expect(await execution.outcome).toMatchObject({
      status: "unchanged",
      reason: "rejected",
    });
    expect(readLayerEntry()).toMatchObject({ nodeId: 725n, value: 87n });
    expect(group.visibleSegments.has(87n)).toBe(true);
    expect(store.getNode(725n)).toMatchObject(node);
    spatialSkeletonEditSession.dispose();
  });
});
