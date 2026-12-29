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

import "#src/datasource/catmaid/register_default.js";
import "#layer/segmentation";
import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  AnnotationType,
  LocalAnnotationSource,
} from "#src/annotation/index.js";
import { DisplayContext } from "#src/display_context.js";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import {
  executeSpatialSkeletonDeleteNode,
  executeSpatialSkeletonMoveNode,
} from "#src/skeleton/edit/submit_edits.js";
import { StatusMessage } from "#src/status.js";
import svg_addNodeCursor from "#src/ui/images/add_node_cursor.svg?raw";
import svg_deleteCursor from "#src/ui/images/delete_cursor.svg?raw";
import svg_dragCursor from "#src/ui/images/drag_cursor.svg?raw";
import svg_insertNodeCursor from "#src/ui/images/insert_node_cursor.svg?raw";
import svg_mergeCursor from "#src/ui/images/merge_cursor.svg?raw";
import svg_newSkeletonCursor from "#src/ui/images/new_skeleton_cursor.svg?raw";
import svg_splitCursor from "#src/ui/images/split_cursor.svg?raw";
import { listSpatialSkeletonFindPathTool } from "#src/ui/skeleton_find_path_tool.js";
import { SkeletonTab } from "#src/ui/skeleton_tab.js";
import { listSpatialSkeletonEditTool } from "#src/ui/skeleton_tool_base.js";
import { svgCursor } from "#src/ui/tool_cursor.js";
import { RefCounted } from "#src/util/disposable.js";
import { Viewer } from "#src/viewer.js";
import { mswFixture } from "#tests/fixtures/msw";

const msw = mswFixture();

let resources = new RefCounted();
afterEach(() => {
  resources.dispose();
  resources = new RefCounted();
  vi.restoreAllMocks();
});

interface CatmaidNode {
  readonly nodeId: bigint;
  readonly segmentId: bigint;
  readonly parentNodeId?: bigint;
  readonly position: readonly [number, number];
}

interface CatmaidEditRequest {
  readonly path: string;
  readonly form: URLSearchParams;
}

function makeViewerWithSegmentationLayer(layerJson: object) {
  const container = document.createElement("div");
  container.style.width = "800px";
  container.style.height = "400px";
  document.body.appendChild(container);
  resources.registerDisposer(() => container.remove());
  const display = resources.registerDisposer(new DisplayContext(container));
  const viewer = resources.registerDisposer(new Viewer(display));
  viewer.state.restoreState({
    dimensions: { x: [1e-9, "m"], y: [1e-9, "m"], z: [1e-9, "m"] },
    position: [50, 50, 50],
    crossSectionScale: 1,
    layout: "xy",
    layers: [{ type: "segmentation", name: "skeletons", ...layerJson }],
  });
  const layer = viewer.layerManager.getLayerByName("skeletons")!
    .layer as SegmentationUserLayer;
  return { viewer, layer };
}

// CATMAID sends the edits of one project one at a time, so each viewer gets its own project.
let lastProjectId = 0;

// The view is centred on (50, 50, 50) at one nanometre per pixel, and every node lies at z = 50.
async function makeViewerWithCatmaidLayer(
  options: {
    readOnly?: boolean;
    nodes?: readonly CatmaidNode[];
    visibleSegmentIds?: readonly bigint[];
    unloadableSegmentIds?: readonly bigint[];
    answerEdit?: (path: string) => unknown;
    sourceState?: unknown;
  } = {},
) {
  const project = `https://catmaid.example/${++lastProjectId}`;
  const nodes = options.nodes ?? [];
  const editRequests: CatmaidEditRequest[] = [];
  const segmentLoads: bigint[] = [];
  (await msw()).use(
    http.get("https://catmaid.example/accounts/anonymous-api-token", () =>
      HttpResponse.json({ token: "token" }),
    ),
    http.get(`${project}/stacks`, () => HttpResponse.json([{ id: 1 }])),
    http.get(`${project}/stack/1/info`, () =>
      HttpResponse.json({
        dimension: { x: 100, y: 100, z: 100 },
        resolution: { x: 1, y: 1, z: 1 },
        translation: { x: 0, y: 0, z: 0 },
        metadata: {
          read_only: options.readOnly ?? false,
          spatial: [{ chunk_size: [100, 100, 100], limit: 0 }],
        },
      }),
    ),
    http.get(`${project}/node/list`, () =>
      HttpResponse.json([
        nodes.map((node) => [
          Number(node.nodeId),
          node.parentNodeId === undefined ? null : Number(node.parentNodeId),
          ...node.position,
          50,
          0,
          0,
          Number(node.segmentId),
          "2026-01-01T00:00:00Z",
          1,
        ]),
        [],
        {},
        false,
        [],
        [],
      ]),
    ),
    http.get(
      `${project}/skeletons/:segmentId/compact-detail`,
      async ({ params }) => {
        const segmentId = BigInt(params.segmentId as string);
        segmentLoads.push(segmentId);
        if (options.unloadableSegmentIds?.includes(segmentId)) {
          await new Promise(() => {});
        }
        return HttpResponse.json([
          nodes
            .filter((node) => node.segmentId === segmentId)
            .map((node) => [
              Number(node.nodeId),
              node.parentNodeId === undefined
                ? null
                : Number(node.parentNodeId),
              1,
              ...node.position,
              50,
              0,
              0,
              "2026-01-01T00:00:00Z",
            ]),
          [],
          {},
        ]);
      },
    ),
    http.post(`${project}/*`, async ({ request }) => {
      editRequests.push({
        path: new URL(request.url).pathname.replace(/^\/\d+\//, ""),
        form: new URLSearchParams(await request.text()),
      });
      const answer = options.answerEdit?.(editRequests.at(-1)!.path);
      return answer === undefined
        ? new Promise<Response>(() => {})
        : HttpResponse.json(answer);
    }),
  );
  const { viewer, layer } = makeViewerWithSegmentationLayer({
    source:
      options.sourceState === undefined
        ? `catmaid://${project}`
        : { url: `catmaid://${project}`, state: options.sourceState },
    segments: (options.visibleSegmentIds ?? []).map(String),
  });
  await vi.waitFor(
    () => {
      expect(layer.spatiallyIndexedSkeletonLayer.value).toBeDefined();
      if (!options.readOnly) {
        expect(layer.editableSkeletonSource.value).toBeDefined();
      }
    },
    { timeout: 5000 },
  );
  layer.toolBinder.setJson("A", "skeletonEditMode");
  const panel = [...viewer.display.panels][0];
  return {
    viewer,
    layer,
    panel,
    editRequests,
    segmentLoads,
    pixelMapping: {
      client: [0, 0],
      global: [0, 0],
      pixelsPerNanometre: [1, 1],
    },
  };
}

type CatmaidViewer = Awaited<ReturnType<typeof makeViewerWithCatmaidLayer>>;

function getClientPosition(
  { pixelMapping }: CatmaidViewer,
  position: readonly [number, number],
) {
  const { client, global, pixelsPerNanometre } = pixelMapping;
  return {
    clientX: client[0] + (position[0] - global[0]) * pixelsPerNanometre[0],
    clientY: client[1] + (position[1] - global[1]) * pixelsPerNanometre[1],
  };
}

function readGlobalPositionAt(
  { viewer, panel }: CatmaidViewer,
  clientX: number,
  clientY: number,
) {
  // A move to the same pixel does not update the mouse position.
  for (const offset of [1, 0]) {
    panel.element.dispatchEvent(
      new MouseEvent("mousemove", {
        bubbles: true,
        clientX: clientX + offset,
        clientY,
      }),
    );
  }
  viewer.mouseState.updateUnconditionally();
  const [x, y] = viewer.mouseState.unsnappedPosition;
  return [x, y];
}

// A side panel can cover the rendered panel, and the test page can be scaled, so the mapping is measured.
function measurePixelMapping(catmaid: CatmaidViewer) {
  const bounds = catmaid.panel.element.getBoundingClientRect();
  const client = [
    bounds.left + bounds.width / 4,
    bounds.top + bounds.height / 4,
  ];
  const global = readGlobalPositionAt(catmaid, client[0], client[1]);
  const shifted = readGlobalPositionAt(
    catmaid,
    client[0] + 100,
    client[1] + 100,
  );
  catmaid.pixelMapping = {
    client,
    global,
    pixelsPerNanometre: [
      100 / (shifted[0] - global[0]),
      100 / (shifted[1] - global[1]),
    ],
  };
}

async function hover(
  catmaid: CatmaidViewer,
  position: readonly [number, number],
  expectedNodeId: bigint | undefined,
) {
  const { viewer, panel } = catmaid;
  await vi.waitFor(
    () => {
      measurePixelMapping(catmaid);
      panel.element.dispatchEvent(
        new MouseEvent("mousemove", {
          bubbles: true,
          ...getClientPosition(catmaid, position),
        }),
      );
      viewer.mouseState.updateUnconditionally();
      expect(viewer.mouseState.pickedSpatialSkeleton?.nodeId).toBe(
        expectedNodeId,
      );
    },
    { timeout: 5000 },
  );
}

function pressMouse(
  catmaid: CatmaidViewer,
  position: readonly [number, number],
  init: MouseEventInit = {},
) {
  catmaid.panel.element.dispatchEvent(
    new MouseEvent("mousedown", {
      bubbles: true,
      view: window,
      button: 0,
      ...getClientPosition(catmaid, position),
      ...init,
    }),
  );
}

function movePointer(
  catmaid: CatmaidViewer,
  position: readonly [number, number],
) {
  document.dispatchEvent(
    new PointerEvent("pointermove", getClientPosition(catmaid, position)),
  );
}

function releasePointer(
  catmaid: CatmaidViewer,
  position: readonly [number, number],
) {
  document.dispatchEvent(
    new PointerEvent("pointerup", {
      button: 0,
      ...getClientPosition(catmaid, position),
    }),
  );
}

async function click(
  catmaid: CatmaidViewer,
  position: readonly [number, number],
  expectedNodeId: bigint | undefined,
) {
  await hover(catmaid, position, expectedNodeId);
  pressMouse(catmaid, position);
  releasePointer(catmaid, position);
}

function pressKey(
  { panel }: CatmaidViewer,
  code: string,
  init: KeyboardEventInit = {},
) {
  panel.element.dispatchEvent(
    new KeyboardEvent("keydown", { bubbles: true, code, ...init }),
  );
}

function releaseKey(
  { panel }: CatmaidViewer,
  code: string,
  init: KeyboardEventInit = {},
) {
  panel.element.dispatchEvent(
    new KeyboardEvent("keyup", { bubbles: true, code, ...init }),
  );
}

async function deactivateTool({ viewer }: CatmaidViewer) {
  viewer.globalToolBinder.deactivate();
  await vi.waitFor(() =>
    expect(viewer.globalToolBinder.activeTool_).toBeUndefined(),
  );
}

function readCursor({ panel }: CatmaidViewer) {
  return panel.element.style.getPropertyValue("cursor");
}

function readToolStatus() {
  return document.querySelector(".neuroglancer-skeleton-tool-status-text")
    ?.textContent;
}

function readFindPath({ layer }: CatmaidViewer) {
  return layer.skeletonSourceConnection.getFindPath()!;
}

function readPathNodeIds(catmaid: CatmaidViewer) {
  return readFindPath(catmaid).path?.map(({ nodeId }) => nodeId);
}

function readEndpointNodeIds(catmaid: CatmaidViewer) {
  const { source, target } = readFindPath(catmaid);
  return [source?.nodeId, target?.nodeId];
}

function readFindPathAnnotations({ layer }: CatmaidViewer) {
  return layer.annotationStates.states.flatMap(({ source }) =>
    source instanceof LocalAnnotationSource
      ? Array.from(source, (annotation) =>
          annotation.type === AnnotationType.POLYLINE
            ? {
                type: "line",
                points: annotation.points.map((point) => Array.from(point)),
              }
            : { type: "marker" },
        )
      : [],
  );
}

function observeTemporaryMessages() {
  return vi.spyOn(StatusMessage, "showTemporaryMessage");
}

function waitForFrames() {
  return new Promise((resolve) => setTimeout(resolve, 100));
}

describe("skeleton edit tool", () => {
  it("activating the tool on an editable layer enters edit mode, and deactivating leaves it", async () => {
    const { viewer, layer } = await makeViewerWithCatmaidLayer();
    const { editTool } = layer.spatialSkeletonEditSession;

    viewer.globalToolBinder.activate("A");
    expect(editTool.mode.value).toBe("edit");

    viewer.globalToolBinder.deactivate();
    await vi.waitFor(() => expect(editTool.mode.value).toBe("inactive"));
  });

  it("a read-only layer refuses the tool", async () => {
    const { viewer, layer } = await makeViewerWithCatmaidLayer({
      readOnly: true,
    });

    viewer.globalToolBinder.activate("A");
    await vi.waitFor(() =>
      expect(viewer.globalToolBinder.activeTool_).toBeUndefined(),
    );

    expect(layer.spatialSkeletonEditSession.editTool.mode.value).toBe(
      "inactive",
    );
  });

  it.each([
    ["a read-only", true, [{ type: "skeletonFindPath" }]],
    [
      "an editable",
      false,
      [{ type: "skeletonEditMode" }, { type: "skeletonFindPath" }],
    ],
  ])(
    "the tool list of %s CATMAID source",
    async (_name, readOnly, expectedTools) => {
      const { layer } = await makeViewerWithCatmaidLayer({ readOnly });

      expect([
        ...listSpatialSkeletonEditTool(layer),
        ...listSpatialSkeletonFindPathTool(layer),
      ]).toEqual(expectedTools);
    },
  );

  it("a required reload ends the tool", async () => {
    const { viewer, layer } = await makeViewerWithCatmaidLayer();
    viewer.globalToolBinder.activate("A");
    expect(viewer.globalToolBinder.activeTool_).toBeDefined();

    layer.spatialSkeletonEditSession.markReloadRequired(
      { reason: "authority-indeterminate", intentId: 1 },
      { origin: undefined },
    );

    expect(viewer.globalToolBinder.activeTool_).toBeUndefined();
  });

  it("editing is unavailable while the layer has equivalences, and returns when they are removed", async () => {
    const temporaryMessages = observeTemporaryMessages();
    const { viewer, layer } = await makeViewerWithCatmaidLayer();
    const { segmentEquivalences } =
      layer.displayState.segmentationGroupState.value;
    viewer.globalToolBinder.activate("A");

    segmentEquivalences.link(11n, 12n);
    await vi.waitFor(() =>
      expect(viewer.globalToolBinder.activeTool_).toBeUndefined(),
    );
    expect(temporaryMessages).toHaveBeenCalledWith(
      "Remove the equivalences of this layer to edit skeletons.",
    );

    segmentEquivalences.clear();
    viewer.globalToolBinder.activate("A");
    expect(layer.spatialSkeletonEditSession.editTool.mode.value).toBe("edit");
  });

  it("deactivating the tool forgets the merge anchor", async () => {
    const catmaid = await makeViewerWithCatmaidLayer({
      nodes: [{ nodeId: 5n, segmentId: 11n, position: [50, 50] }],
      visibleSegmentIds: [11n],
    });
    const { viewer, layer } = catmaid;
    viewer.globalToolBinder.activate("A");
    pressKey(catmaid, "KeyM");
    await click(catmaid, [50, 50], 5n);
    expect(
      layer.spatialSkeletonEditSession.editTool.mergeAnchorNodeId.value,
    ).toBe(5n);

    await deactivateTool(catmaid);

    expect(
      layer.spatialSkeletonEditSession.editTool.mergeAnchorNodeId.value,
    ).toBeUndefined();
  });
});

describe("skeleton edit tool modes", () => {
  it.each([
    ["merge", "KeyM", svg_mergeCursor],
    ["split", "KeyS", svg_splitCursor],
    ["insert", "KeyI", svg_insertNodeCursor],
    ["delete", "KeyD", svg_deleteCursor],
    ["new skeleton", "KeyN", svg_newSkeletonCursor],
  ])("holding the %s key shows its cursor", async (_mode, code, cursorSvg) => {
    const catmaid = await makeViewerWithCatmaidLayer();
    catmaid.viewer.globalToolBinder.activate("A");

    pressKey(catmaid, code);

    expect(readCursor(catmaid)).toBe(svgCursor(cursorSvg, 20, "crosshair"));
  });

  it("holding Shift shows the add-node cursor", async () => {
    const catmaid = await makeViewerWithCatmaidLayer();
    catmaid.viewer.globalToolBinder.activate("A");

    pressKey(catmaid, "ShiftLeft", { shiftKey: true });

    expect(readCursor(catmaid)).toBe(
      svgCursor(svg_addNodeCursor, 20, "crosshair"),
    );
  });

  it.each([
    ["merge", "KeyM"],
    ["split", "KeyS"],
    ["insert", "KeyI"],
    ["delete", "KeyD"],
    ["new skeleton", "KeyN"],
  ])("releasing the %s key returns to edit mode", async (_mode, code) => {
    const catmaid = await makeViewerWithCatmaidLayer();
    const { editTool } = catmaid.layer.spatialSkeletonEditSession;
    catmaid.viewer.globalToolBinder.activate("A");
    pressKey(catmaid, code);
    expect(editTool.mode.value).not.toBe("edit");

    releaseKey(catmaid, code);

    expect(editTool.mode.value).toBe("edit");
  });

  it("holding the merge key offers Exit merge on release", async () => {
    const catmaid = await makeViewerWithCatmaidLayer();
    catmaid.viewer.globalToolBinder.activate("A");

    pressKey(catmaid, "KeyM");

    const labels = [
      ...document.querySelectorAll(
        ".neuroglancer-skeleton-tool-shortcut-label",
      ),
    ].map((label) => label.textContent);
    expect(labels).toContain("Exit merge");
  });

  it("deactivating the tool restores the default cursor", async () => {
    const catmaid = await makeViewerWithCatmaidLayer();
    catmaid.viewer.globalToolBinder.activate("A");
    pressKey(catmaid, "KeyM");

    catmaid.viewer.globalToolBinder.deactivate();

    await vi.waitFor(() => expect(readCursor(catmaid)).toBe(""));
  });
});

describe("skeleton edit tool node drag", () => {
  const nodes = [{ nodeId: 7n, segmentId: 4n, position: [50, 50] }] as const;

  async function pressOnNode() {
    const catmaid = await makeViewerWithCatmaidLayer({
      nodes,
      visibleSegmentIds: [4n],
    });
    await vi.waitFor(() =>
      expect(catmaid.layer.skeletonStore.getNode(7n)).toBeDefined(),
    );
    catmaid.viewer.globalToolBinder.activate("A");
    await hover(catmaid, [50, 50], 7n);
    pressMouse(catmaid, [50, 50]);
    return catmaid;
  }

  it("shows the move cursor and the Moving node status while a node is dragged, and clears both when the drag ends", async () => {
    const catmaid = await pressOnNode();

    movePointer(catmaid, [60, 50]);
    expect(readCursor(catmaid)).toBe(svgCursor(svg_dragCursor, 20, "grabbing"));
    expect(readToolStatus()).toBe("Moving node");

    releasePointer(catmaid, [60, 50]);
    expect(readCursor(catmaid)).toBe("");
    expect(readToolStatus()).toBe("Node selected");
  });

  it("a drag that the tool's deactivation cancels saves nothing and leaves the node where it was", async () => {
    const catmaid = await pressOnNode();
    const { layer, editRequests } = catmaid;
    movePointer(catmaid, [60, 50]);

    await deactivateTool(catmaid);
    movePointer(catmaid, [70, 50]);
    releasePointer(catmaid, [70, 50]);
    await waitForFrames();

    expect(layer.spatialSkeletonEditSession.editTool.draggedNode.value).toBe(
      undefined,
    );
    expect(Array.from(layer.skeletonStore.getNode(7n)!.position)).toEqual([
      50, 50, 50,
    ]);
    expect(layer.spatialSkeletonEditSession.getEditQueueRows()).toEqual([]);
    expect(editRequests).toEqual([]);
  });

  it("a drag from before the tool reactivated does not save a second move", async () => {
    const catmaid = await pressOnNode();
    const { viewer, layer } = catmaid;
    movePointer(catmaid, [60, 50]);
    await deactivateTool(catmaid);
    viewer.globalToolBinder.activate("A");

    await hover(catmaid, [52, 50], 7n);
    pressMouse(catmaid, [52, 50]);
    movePointer(catmaid, [62, 50]);
    releasePointer(catmaid, [62, 50]);

    await vi.waitFor(() =>
      expect(layer.spatialSkeletonEditSession.getEditQueueRows()).toHaveLength(
        1,
      ),
    );
    await waitForFrames();
    expect(layer.spatialSkeletonEditSession.getEditQueueRows()).toHaveLength(1);
  });
});

describe("skeleton edit tool inspection", () => {
  const nodes = [
    { nodeId: 100n, segmentId: 11n, position: [40, 50] },
    { nodeId: 101n, segmentId: 11n, parentNodeId: 100n, position: [50, 50] },
  ] as const;

  async function activateOnUninspectedSkeleton() {
    const catmaid = await makeViewerWithCatmaidLayer({
      nodes,
      unloadableSegmentIds: [11n],
    });
    catmaid.viewer.globalToolBinder.activate("A");
    return catmaid;
  }

  it.each([
    ["delete", "KeyD"],
    ["split", "KeyS"],
    ["merge", "KeyM"],
  ])("asks to inspect the skeleton before a %s", async (_edit, code) => {
    const temporaryMessages = observeTemporaryMessages();
    const catmaid = await activateOnUninspectedSkeleton();
    pressKey(catmaid, code);

    await click(catmaid, [50, 50], 101n);

    expect(temporaryMessages).toHaveBeenCalledExactlyOnceWith(
      "Inspect skeleton 11 before editing it.",
    );
    expect(catmaid.editRequests).toEqual([]);
  });

  it("asks once to inspect the skeleton when one of its nodes is dragged", async () => {
    const temporaryMessages = observeTemporaryMessages();
    const catmaid = await activateOnUninspectedSkeleton();
    await hover(catmaid, [50, 50], 101n);
    pressMouse(catmaid, [50, 50]);

    movePointer(catmaid, [60, 50]);
    movePointer(catmaid, [70, 50]);
    releasePointer(catmaid, [70, 50]);

    expect(temporaryMessages).toHaveBeenCalledExactlyOnceWith(
      "Inspect skeleton 11 before editing it.",
    );
    expect(catmaid.layer.spatialSkeletonEditSession.getEditQueueRows()).toEqual(
      [],
    );
  });

  it("does not ask to inspect the skeleton when the pointer barely moves", async () => {
    const temporaryMessages = observeTemporaryMessages();
    const catmaid = await activateOnUninspectedSkeleton();
    await hover(catmaid, [50, 50], 101n);
    pressMouse(catmaid, [50, 50]);

    movePointer(catmaid, [51, 50]);
    releasePointer(catmaid, [51, 50]);

    expect(temporaryMessages).not.toHaveBeenCalled();
  });
});

describe("skeleton edit tool merge target", () => {
  const nodes = [
    { nodeId: 5n, segmentId: 11n, position: [50, 50] },
    { nodeId: 6n, segmentId: 11n, parentNodeId: 5n, position: [40, 50] },
    { nodeId: 9n, segmentId: 22n, position: [60, 50] },
  ] as const;

  async function pickMergeAnchor() {
    const catmaid = await makeViewerWithCatmaidLayer({
      nodes,
      visibleSegmentIds: [11n],
    });
    await vi.waitFor(() =>
      expect(catmaid.layer.skeletonStore.getNode(5n)).toBeDefined(),
    );
    catmaid.viewer.globalToolBinder.activate("A");
    pressKey(catmaid, "KeyM");
    await click(catmaid, [50, 50], 5n);
    return catmaid;
  }

  it("hovering another skeleton after picking a merge anchor downloads that skeleton", async () => {
    const catmaid = await pickMergeAnchor();

    await hover(catmaid, [60, 50], 9n);

    await vi.waitFor(() => expect(catmaid.segmentLoads).toContain(22n));
  });

  it("hovering the merge anchor's own skeleton keeps the last target", async () => {
    const catmaid = await pickMergeAnchor();
    await hover(catmaid, [60, 50], 9n);
    await vi.waitFor(() =>
      expect(catmaid.layer.skeletonStore.getSegmentNodes(22n)).toBeDefined(),
    );

    await hover(catmaid, [40, 50], 6n);
    await waitForFrames();

    expect(catmaid.layer.skeletonStore.getSegmentNodes(22n)).toBeDefined();
  });

  it("clearing the merge anchor lets the target go", async () => {
    const catmaid = await pickMergeAnchor();
    await hover(catmaid, [60, 50], 9n);
    await vi.waitFor(() =>
      expect(catmaid.layer.skeletonStore.getSegmentNodes(22n)).toBeDefined(),
    );

    pressMouse(catmaid, [60, 50], { button: 2, shiftKey: true, ctrlKey: true });

    expect(
      catmaid.layer.spatialSkeletonEditSession.editTool.mergeAnchorNodeId.value,
    ).toBeUndefined();
    await vi.waitFor(async () => {
      await hover(catmaid, [60, 50], 9n);
      expect(catmaid.layer.skeletonStore.getSegmentNodes(22n)).toBeUndefined();
    });
  });

  it("deactivating the tool lets the target go", async () => {
    const catmaid = await pickMergeAnchor();
    await hover(catmaid, [60, 50], 9n);
    await vi.waitFor(() =>
      expect(catmaid.layer.skeletonStore.getSegmentNodes(22n)).toBeDefined(),
    );

    await deactivateTool(catmaid);

    await vi.waitFor(async () => {
      await hover(catmaid, [60, 50], 9n);
      expect(catmaid.layer.skeletonStore.getSegmentNodes(22n)).toBeUndefined();
    });
  });
});

describe("skeleton edit tool split", () => {
  const nodes = [
    { nodeId: 76n, segmentId: 11n, position: [40, 50] },
    { nodeId: 77n, segmentId: 11n, parentNodeId: 76n, position: [50, 50] },
  ] as const;

  async function holdSplitKey() {
    const catmaid = await makeViewerWithCatmaidLayer({
      nodes,
      visibleSegmentIds: [11n],
    });
    await vi.waitFor(() =>
      expect(catmaid.layer.skeletonStore.getNode(77n)).toBeDefined(),
    );
    catmaid.viewer.globalToolBinder.activate("A");
    pressKey(catmaid, "KeyS");
    return catmaid;
  }

  it("a click in split mode splits the skeleton at the clicked node", async () => {
    const catmaid = await holdSplitKey();

    await click(catmaid, [50, 50], 77n);

    await vi.waitFor(
      () =>
        expect(
          catmaid.editRequests.map(({ path, form }) => [
            path,
            form.get("treenode_id"),
          ]),
        ).toEqual([["skeleton/split", "77"]]),
      { timeout: 10000 },
    );
  });

  it("a split that fails reports the error and accepts the next click", async () => {
    const temporaryMessages = observeTemporaryMessages();
    const catmaid = await holdSplitKey();

    await click(catmaid, [40, 50], 76n);
    await vi.waitFor(() =>
      expect(temporaryMessages).toHaveBeenCalledWith(
        "Failed to split skeleton: Cannot split at the root node.",
      ),
    );
    await click(catmaid, [50, 50], 77n);

    await vi.waitFor(
      () =>
        expect(
          catmaid.editRequests.map(({ path, form }) => [
            path,
            form.get("treenode_id"),
          ]),
        ).toEqual([["skeleton/split", "77"]]),
      { timeout: 10000 },
    );
  });
});

describe("skeleton edit tool insert", () => {
  const nodes = [
    { nodeId: 1n, segmentId: 11n, position: [40, 50] },
    { nodeId: 2n, segmentId: 11n, parentNodeId: 1n, position: [50, 50] },
    { nodeId: 3n, segmentId: 11n, parentNodeId: 2n, position: [60, 50] },
  ] as const;

  async function pickFirstInsertNode() {
    const catmaid = await makeViewerWithCatmaidLayer({
      nodes,
      visibleSegmentIds: [11n],
    });
    await vi.waitFor(() =>
      expect(catmaid.layer.skeletonStore.getNode(3n)).toBeDefined(),
    );
    catmaid.viewer.globalToolBinder.activate("A");
    pressKey(catmaid, "KeyI");
    await click(catmaid, [40, 50], 1n);
    return catmaid;
  }

  it("refuses a second pick that is not connected to the first, and keeps the first pick", async () => {
    const temporaryMessages = observeTemporaryMessages();
    const catmaid = await pickFirstInsertNode();

    await click(catmaid, [60, 50], 3n);
    expect(temporaryMessages).toHaveBeenCalledWith(
      "Node 3 is not connected to node 1. Click the parent or a child of node 1.",
    );
    await click(catmaid, [50, 50], 2n);

    await vi.waitFor(
      () =>
        expect(
          catmaid.editRequests.map(({ path, form }) => [
            path,
            form.get("parent_id"),
            form.get("child_id"),
          ]),
        ).toEqual([["treenode/insert", "1", "2"]]),
      { timeout: 10000 },
    );
  });

  it("abandons the insert with a message when the first node no longer exists", async () => {
    const temporaryMessages = observeTemporaryMessages();
    const catmaid = await pickFirstInsertNode();
    catmaid.layer.skeletonStore.replaceSegmentNodes([
      [
        11n,
        [
          { nodeId: 2n, segmentId: 11n, position: [50, 50, 50] },
          {
            nodeId: 3n,
            segmentId: 11n,
            parentNodeId: 2n,
            position: [60, 50, 50],
          },
        ],
      ],
    ]);

    await click(catmaid, [50, 50], 2n);

    expect(temporaryMessages).toHaveBeenCalledWith(
      "Node 1 is no longer available. Pick the first node again.",
    );
    expect(readToolStatus()).toBe("Insert · click the first node");
  });
});

describe("skeleton edit tool add", () => {
  it("an Add that finishes after the tool is deactivated is not saved", async () => {
    const catmaid = await makeViewerWithCatmaidLayer({
      nodes: [{ nodeId: 5n, segmentId: 11n, position: [50, 50] }],
      visibleSegmentIds: [11n],
    });
    const { viewer, layer } = catmaid;
    await vi.waitFor(() =>
      expect(layer.skeletonStore.getNode(5n)).toBeDefined(),
    );
    viewer.globalToolBinder.activate("A");
    await click(catmaid, [50, 50], 5n);
    await hover(catmaid, [70, 70], undefined);
    pressMouse(catmaid, [70, 70], { shiftKey: true });

    await deactivateTool(catmaid);
    releasePointer(catmaid, [70, 70]);
    await waitForFrames();

    expect(layer.spatialSkeletonEditSession.getEditQueueRows()).toEqual([]);
    expect(catmaid.editRequests).toEqual([]);
  });
});

describe("Find Path tool", () => {
  const nodes = [
    { nodeId: 1n, segmentId: 11n, position: [30, 50] },
    { nodeId: 2n, segmentId: 11n, parentNodeId: 1n, position: [40, 50] },
    { nodeId: 3n, segmentId: 11n, parentNodeId: 2n, position: [50, 50] },
    { nodeId: 9n, segmentId: 22n, position: [60, 50] },
  ] as const;

  async function activateFindPath() {
    const catmaid = await makeViewerWithCatmaidLayer({
      readOnly: true,
      nodes,
      visibleSegmentIds: [11n, 22n],
    });
    const { viewer, layer } = catmaid;
    await vi.waitFor(() =>
      expect(layer.skeletonStore.getSegmentNodes(11n)).toHaveLength(3),
    );
    layer.toolBinder.setJson("B", "skeletonFindPath");
    viewer.globalToolBinder.activate("B");
    return catmaid;
  }

  it("two clicks on a read-only source find the path and show it as a line", async () => {
    const catmaid = await activateFindPath();

    await click(catmaid, [30, 50], 1n);
    await click(catmaid, [50, 50], 3n);

    expect(readPathNodeIds(catmaid)).toEqual([1n, 2n, 3n]);
    expect(readFindPathAnnotations(catmaid)).toContainEqual({
      type: "line",
      points: [
        [30, 50, 50],
        [40, 50, 50],
        [50, 50, 50],
      ],
    });
  });

  it("refuses a second node on another skeleton", async () => {
    const temporaryMessages = observeTemporaryMessages();
    const catmaid = await activateFindPath();
    await click(catmaid, [30, 50], 1n);

    await click(catmaid, [60, 50], 9n);

    expect(temporaryMessages).toHaveBeenCalledWith(
      "Find Path endpoints must belong to the same skeleton segment.",
    );
    expect(readFindPath(catmaid).target).toBeUndefined();
  });

  it("refuses a third node and keeps the first two", async () => {
    const temporaryMessages = observeTemporaryMessages();
    const catmaid = await activateFindPath();
    await click(catmaid, [30, 50], 1n);
    await click(catmaid, [50, 50], 3n);

    await click(catmaid, [40, 50], 2n);

    expect(temporaryMessages).toHaveBeenCalledWith(
      "Clear Find Path or delete an endpoint before selecting another node.",
    );
    expect(readEndpointNodeIds(catmaid)).toEqual([1n, 3n]);
  });

  it("Clear removes both nodes and the path", async () => {
    const catmaid = await activateFindPath();
    await click(catmaid, [30, 50], 1n);
    await click(catmaid, [50, 50], 3n);

    document.querySelector<HTMLElement>('[title="Clear Find Path"]')!.click();

    expect(readEndpointNodeIds(catmaid)).toEqual([undefined, undefined]);
    expect(readFindPathAnnotations(catmaid)).toEqual([]);
  });

  it("the node rows name the type of each node", async () => {
    const catmaid = await activateFindPath();

    await click(catmaid, [30, 50], 1n);
    await click(catmaid, [50, 50], 3n);

    const rows = document.querySelector(
      ".neuroglancer-skeleton-find-path-annotations",
    )!;
    expect(Array.from(rows.children, (row) => row.textContent)).toEqual([
      expect.stringContaining("First node · Root"),
      expect.stringContaining("Second node · Leaf"),
    ]);
  });

  it("a segmentation layer without a skeleton source refuses the tool", async () => {
    const temporaryMessages = observeTemporaryMessages();
    const { viewer, layer } = makeViewerWithSegmentationLayer({});
    layer.toolBinder.setJson("B", "skeletonFindPath");

    viewer.globalToolBinder.activate("B");

    await vi.waitFor(() =>
      expect(viewer.globalToolBinder.activeTool_).toBeUndefined(),
    );
    expect(temporaryMessages).toHaveBeenCalledWith(
      "The active skeleton source does not support full skeleton inspection.",
    );
  });
});

describe("Find Path in the saved state", () => {
  const nodes = [
    { nodeId: 1n, segmentId: 11n, position: [30, 50] },
    { nodeId: 2n, segmentId: 11n, parentNodeId: 1n, position: [40, 50] },
    { nodeId: 3n, segmentId: 11n, parentNodeId: 2n, position: [50, 50] },
  ] as const;
  const findPath = {
    source: { nodeId: "1", segmentId: "11", position: [30, 50, 50] },
    target: { nodeId: "3", segmentId: "11", position: [50, 50, 50] },
  };

  function readSavedSourceState({ viewer }: CatmaidViewer) {
    return viewer.state.toJSON().layers[0].source.state;
  }

  it("restored nodes get their path once the skeleton is shown and loads", async () => {
    const catmaid = await makeViewerWithCatmaidLayer({
      readOnly: true,
      nodes,
      sourceState: { findPath },
    });
    await waitForFrames();
    expect(readPathNodeIds(catmaid)).toBeUndefined();

    catmaid.layer.displayState.segmentationGroupState.value.visibleSegments.add(
      11n,
    );

    await vi.waitFor(() =>
      expect(readPathNodeIds(catmaid)).toEqual([1n, 2n, 3n]),
    );
  });

  it("a restored node that the skeleton does not have is dropped", async () => {
    const catmaid = await makeViewerWithCatmaidLayer({
      readOnly: true,
      nodes,
      visibleSegmentIds: [11n],
      sourceState: {
        findPath: {
          source: { nodeId: "99", segmentId: "11", position: [70, 50, 50] },
          target: findPath.target,
        },
      },
    });

    await vi.waitFor(() =>
      expect(readEndpointNodeIds(catmaid)).toEqual([undefined, 3n]),
    );
  });

  it("saves the restored nodes back unchanged", async () => {
    const catmaid = await makeViewerWithCatmaidLayer({
      readOnly: true,
      nodes,
      visibleSegmentIds: [11n],
      sourceState: { findPath },
    });
    await vi.waitFor(() =>
      expect(readPathNodeIds(catmaid)).toEqual([1n, 2n, 3n]),
    );

    expect(readSavedSourceState(catmaid)).toEqual({ findPath });
  });
});

describe("Find Path after an edit", () => {
  const nodes = [
    { nodeId: 1n, segmentId: 11n, position: [30, 50] },
    { nodeId: 2n, segmentId: 11n, parentNodeId: 1n, position: [40, 50] },
    { nodeId: 3n, segmentId: 11n, parentNodeId: 2n, position: [50, 50] },
  ] as const;

  async function restorePathFromFirstToThirdNode(
    answerEdit: (path: string) => unknown,
  ) {
    const catmaid = await makeViewerWithCatmaidLayer({
      nodes,
      visibleSegmentIds: [11n],
      answerEdit,
      sourceState: {
        findPath: {
          source: { nodeId: "1", segmentId: "11", position: [30, 50, 50] },
          target: { nodeId: "3", segmentId: "11", position: [50, 50, 50] },
        },
      },
    });
    await vi.waitFor(() =>
      expect(readPathNodeIds(catmaid)).toEqual([1n, 2n, 3n]),
    );
    return catmaid;
  }

  it("moving the second node moves its endpoint and the end of the line", async () => {
    const catmaid = await restorePathFromFirstToThirdNode(() => ({
      updated: 1,
      old_treenodes: [],
    }));
    const { layer } = catmaid;

    await executeSpatialSkeletonMoveNode(layer.skeletonSourceConnection, {
      node: layer.skeletonStore.getNode(3n)!,
      nextPositionInModelSpace: new Float32Array([50, 60, 50]),
    }).outcome;

    expect(Array.from(readFindPath(catmaid).target!.position)).toEqual([
      50, 60, 50,
    ]);
    expect(readFindPathAnnotations(catmaid)).toContainEqual({
      type: "line",
      points: [
        [30, 50, 50],
        [40, 50, 50],
        [50, 60, 50],
      ],
    });
  });

  it("deleting a node on the path shortens the path", async () => {
    const catmaid = await restorePathFromFirstToThirdNode((path) =>
      path === "treenode/delete"
        ? { success: "Removed treenode successfully." }
        : undefined,
    );
    const { layer } = catmaid;

    await executeSpatialSkeletonDeleteNode(
      layer.skeletonSourceConnection,
      layer.skeletonStore.getNode(2n)!,
    ).outcome;

    expect(readPathNodeIds(catmaid)).toEqual([1n, 3n]);
  });
});

describe("Selection panel with a CATMAID source", () => {
  it("a read-only CATMAID source shows no edit controls in the Selection panel", async () => {
    const { layer } = await makeViewerWithCatmaidLayer({
      readOnly: true,
      nodes: [
        { nodeId: 5n, segmentId: 11n, position: [50, 50] },
        { nodeId: 6n, segmentId: 11n, parentNodeId: 5n, position: [60, 50] },
      ],
      visibleSegmentIds: [11n],
    });
    const node = await vi.waitFor(() => {
      const loadedNode = layer.skeletonStore.getNode(6n);
      expect(loadedNode).toBeDefined();
      return loadedNode!;
    });

    layer.skeletonNodeSelection.select(6n, true, node);

    const details = await vi.waitFor(() => {
      const element = document.querySelector<HTMLElement>(
        ".neuroglancer-selection-details-skeleton",
      );
      expect(element?.textContent).toContain("Node ID6");
      return element!;
    });
    expect(
      Array.from(
        details.querySelectorAll("button, input, textarea"),
        (control) => control.outerHTML,
      ),
    ).toEqual([]);
  });
});

describe("Skeleton tab with a CATMAID source", () => {
  function readShownControlLabels(tab: SkeletonTab) {
    document.body.appendChild(tab.element);
    resources.registerDisposer(() => tab.element.remove());
    return Array.from(
      tab.element.querySelectorAll<HTMLElement>(
        "button, .neuroglancer-tool-button",
      ),
    )
      .filter((control) => control.checkVisibility())
      .map(
        (control) =>
          control.getAttribute("aria-label") ?? control.textContent ?? "",
      );
  }

  it("Undo/Redo and Edit are hidden in the Skeleton tab for a read-only CATMAID source", async () => {
    const { layer } = await makeViewerWithCatmaidLayer({ readOnly: true });

    const tab = resources.registerDisposer(new SkeletonTab(layer));

    const shownControlLabels = readShownControlLabels(tab);
    expect(shownControlLabels).toContain("Go to root");
    expect(
      shownControlLabels.filter((label) => /\b(Undo|Redo|Edit)\b/.test(label)),
    ).toEqual([]);
  });

  it("while a reload is required the Undo/Redo buttons are disabled", async () => {
    const { layer } = await makeViewerWithCatmaidLayer({
      nodes: [{ nodeId: 5n, segmentId: 11n, position: [50, 50] }],
      visibleSegmentIds: [11n],
      answerEdit: () => ({ updated: 1, old_treenodes: [] }),
    });
    await vi.waitFor(() =>
      expect(layer.skeletonStore.getNode(5n)).toBeDefined(),
    );
    const tab = resources.registerDisposer(new SkeletonTab(layer));
    const [undoButton, redoButton] =
      tab.element.querySelectorAll<HTMLButtonElement>(
        ".neuroglancer-skeleton-toolbar-actions > button",
      );
    for (const x of [60, 70]) {
      await executeSpatialSkeletonMoveNode(layer.skeletonSourceConnection, {
        node: layer.skeletonStore.getNode(5n)!,
        nextPositionInModelSpace: new Float32Array([x, 50, 50]),
      }).outcome;
    }
    await layer.spatialSkeletonEditSession.undoLatestEdit().outcome;
    expect([undoButton.disabled, redoButton.disabled]).toEqual([false, false]);

    layer.spatialSkeletonEditSession.markReloadRequired(
      { reason: "authority-indeterminate", intentId: 1 },
      { origin: undefined },
    );

    expect([undoButton.disabled, redoButton.disabled]).toEqual([true, true]);
    expect(undoButton.title).toBe(
      "Reload the page before making more skeleton edits.",
    );
  });
});
