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
 * @file Implements the Find Path tool, which picks two nodes of one skeleton
 * and shows the status and endpoints of the path between them.
 */

import "#src/ui/skeleton_edit_tools.css";

import type { Annotation } from "#src/annotation/index.js";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { SKELETON_FIND_PATH_TOOL_ID } from "#src/layer/segmentation/json_keys.js";
import type { SpatialSkeletonFindPathEndpoint } from "#src/skeleton/find_path/find_path.js";
import {
  type SpatialSkeletonFindPath,
  SpatialSkeletonFindPathSelection,
  SpatialSkeletonFindPathStatus,
} from "#src/skeleton/find_path/spatial_skeleton_find_path.js";
import type { SkeletonNavigationGraph } from "#src/skeleton/navigation.js";
import {
  isSkeletonNodeTrueEnd,
  classifySkeletonDisplayNodeType,
  SkeletonDisplayNodeType,
} from "#src/skeleton/node_attributes.js";
import { StatusMessage } from "#src/status.js";
import { makeAnnotationListElement } from "#src/ui/annotations.js";
import { getDefaultAnnotationListBindings } from "#src/ui/default_input_event_bindings.js";
import {
  SKELETON_FIND_PATH_SELECT_ENDPOINT,
  SKELETON_FIND_PATH_TOOL_INPUT_EVENT_MAP,
} from "#src/ui/skeleton_edit_tool_shortcuts.js";
import {
  bindSpatialSkeletonViewDrag,
  NO_SKELETON_LAYER_MESSAGE,
  SpatialSkeletonToolBase,
} from "#src/ui/skeleton_tool_base.js";
import type { ToolActivation } from "#src/ui/tool.js";
import {
  makeToolActivationStatusMessageWithHeader,
  registerTool,
} from "#src/ui/tool.js";
import type { ActionEvent } from "#src/util/event_action_map.js";
import { MouseEventBinder } from "#src/util/mouse_bindings.js";
import { makeIcon } from "#src/widget/icon.js";

const NO_FIND_PATH_MESSAGE =
  "The active skeleton source does not support Find Path.";
const FIND_PATH_SOURCE_CHANGED_MESSAGE =
  "The skeleton source of Find Path changed. Activate Find Path again.";
const DIFFERENT_SEGMENTS_MESSAGE =
  "Find Path endpoints must belong to the same skeleton segment.";

const SELECTION_REJECTED_MESSAGES: Record<
  Exclude<
    SpatialSkeletonFindPathSelection,
    SpatialSkeletonFindPathSelection.ACCEPTED
  >,
  string
> = {
  [SpatialSkeletonFindPathSelection.BOTH_SELECTED]:
    "Clear Find Path or delete an endpoint before selecting another node.",
  [SpatialSkeletonFindPathSelection.DIFFERENT_SEGMENT]:
    DIFFERENT_SEGMENTS_MESSAGE,
  [SpatialSkeletonFindPathSelection.SAME_NODE]:
    "Find Path endpoints must be distinct skeleton nodes.",
};

function getNodeTypeLabel(graph: SkeletonNavigationGraph, nodeId: bigint) {
  const node = graph.nodeById.get(nodeId);
  if (node === undefined) return undefined;
  if (isSkeletonNodeTrueEnd(node)) return "True end";
  const parentInTree =
    node.parentNodeId !== undefined && graph.nodeById.has(node.parentNodeId);
  const type = classifySkeletonDisplayNodeType(
    node,
    graph.childrenByParent.get(nodeId)?.length ?? 0,
    parentInTree,
  );
  switch (type) {
    case SkeletonDisplayNodeType.ROOT:
      return "Root";
    case SkeletonDisplayNodeType.BRANCH_START:
      return "Branch point";
    case SkeletonDisplayNodeType.LEAF:
      return "Leaf";
    default:
      return "Node";
  }
}

function describeEndpoint(
  endpointName: "First node" | "Second node",
  nodeId: bigint,
  graph: SkeletonNavigationGraph | undefined,
) {
  const nodeType =
    graph === undefined ? undefined : getNodeTypeLabel(graph, nodeId);
  return nodeType === undefined
    ? endpointName
    : `${endpointName} · ${nodeType}`;
}

function describeStatus(findPath: SpatialSkeletonFindPath) {
  const { source, target, path } = findPath;
  switch (findPath.status) {
    case SpatialSkeletonFindPathStatus.SELECT_FIRST_NODE:
      return "Left-click the first node.";
    case SpatialSkeletonFindPathStatus.SELECT_SECOND_NODE:
      return "Left-click the second node.";
    case SpatialSkeletonFindPathStatus.DIFFERENT_SEGMENTS:
      return DIFFERENT_SEGMENTS_MESSAGE;
    case SpatialSkeletonFindPathStatus.SKELETON_NOT_LOADED:
      return `The complete skeleton ${source!.segmentId} is not loaded. Make it visible and wait for it to load.`;
    case SpatialSkeletonFindPathStatus.NO_PATH:
      return `No path exists between nodes ${source!.nodeId} and ${target!.nodeId}.`;
    case SpatialSkeletonFindPathStatus.PATH_FOUND:
      return `Path found (${path!.length} nodes).`;
  }
}

interface ShownEndpointRow {
  readonly endpoint: SpatialSkeletonFindPathEndpoint;
  readonly description: string;
}

export class SpatialSkeletonFindPathTool extends SpatialSkeletonToolBase {
  toJSON() {
    return SKELETON_FIND_PATH_TOOL_ID;
  }

  get description() {
    return "Find Path";
  }

  activate(activation: ToolActivation<this>) {
    const { layer } = this;
    const connection = layer.skeletonSourceConnection;
    const findPath = connection.getFindPath();
    const disabledReason =
      connection.getInspectionDisabledReason() ??
      (this.getActiveSpatiallyIndexedSkeletonLayer() === undefined
        ? NO_SKELETON_LAYER_MESSAGE
        : undefined);
    if (disabledReason !== undefined || findPath === undefined) {
      StatusMessage.showTemporaryMessage(
        disabledReason ?? NO_FIND_PATH_MESSAGE,
      );
      activation.cancel();
      return;
    }

    const { body, header } = makeToolActivationStatusMessageWithHeader(
      activation,
      { showBindings: false },
    );
    header.textContent = "Find Path";
    body.classList.add("neuroglancer-skeleton-find-path-status");
    body.appendChild(
      makeIcon({
        text: "Clear",
        title: "Clear Find Path",
        onClick: () => findPath.clear(),
      }),
    );
    const statusElement = document.createElement("span");
    statusElement.className = "neuroglancer-skeleton-find-path-message";
    body.appendChild(statusElement);

    const endpointRows = document.createElement("div");
    endpointRows.className = "neuroglancer-skeleton-find-path-annotations";
    body.appendChild(endpointRows);
    endpointRows.addEventListener("mouseleave", () => {
      layer.annotationDisplayState.hoverState.value = undefined;
    });
    activation.registerDisposer(
      new MouseEventBinder(endpointRows, getDefaultAnnotationListBindings()),
    );

    let shownSourceRow: ShownEndpointRow | undefined;
    let shownTargetRow: ShownEndpointRow | undefined;
    const makeRow = (
      endpoint: SpatialSkeletonFindPathEndpoint | undefined,
      endpointName: "First node" | "Second node",
    ): ShownEndpointRow | undefined =>
      endpoint === undefined
        ? undefined
        : {
            endpoint,
            description: describeEndpoint(
              endpointName,
              endpoint.nodeId,
              layer.skeletonNodeSelection.navigator.getGraph(
                endpoint.segmentId,
              ),
            ),
          };
    const rowChanged = (
      shown: ShownEndpointRow | undefined,
      next: ShownEndpointRow | undefined,
    ) =>
      shown?.endpoint !== next?.endpoint ||
      shown?.description !== next?.description;

    const rebuildEndpointRows = () => {
      const { annotationLayerState } = findPath;
      if (annotationLayerState.chunkTransform.value.error !== undefined) {
        endpointRows.replaceChildren();
        return;
      }
      const template =
        "[symbol] 2ch [dim] var(--neuroglancer-column-0-width) [dim] var(--neuroglancer-column-1-width) [dim] var(--neuroglancer-column-2-width) [delete] min-content";
      const maxColumnWidths = [0, 0, 0];
      const elements: HTMLElement[] = [];
      const addRow = (
        row: ShownEndpointRow | undefined,
        annotation: Annotation | undefined,
      ) => {
        if (row === undefined || annotation === undefined) return;
        const [element, elementColumnWidths] = makeAnnotationListElement(
          layer,
          { ...annotation, description: row.description },
          annotationLayerState,
          template,
          [0, 1, 2],
          [],
        );
        element.title = `${row.description} · node ${row.endpoint.nodeId}`;
        for (const [column, width] of elementColumnWidths.entries()) {
          maxColumnWidths[column] = Math.max(maxColumnWidths[column], width);
        }
        elements.push(element);
      };
      addRow(shownSourceRow, findPath.annotations.sourceAnnotation);
      addRow(shownTargetRow, findPath.annotations.targetAnnotation);
      endpointRows.replaceChildren(...elements);
      for (const [column, width] of maxColumnWidths.entries()) {
        endpointRows.style.setProperty(
          `--neuroglancer-column-${column}-width`,
          `${width + 2}ch`,
        );
      }
    };

    const update = () => {
      statusElement.textContent = describeStatus(findPath);
      const sourceRow = makeRow(findPath.source, "First node");
      const targetRow = makeRow(findPath.target, "Second node");
      if (
        !rowChanged(shownSourceRow, sourceRow) &&
        !rowChanged(shownTargetRow, targetRow)
      ) {
        return;
      }
      shownSourceRow = sourceRow;
      shownTargetRow = targetRow;
      rebuildEndpointRows();
    };

    const cancelIfFindPathChanged = () => {
      if (connection.getFindPath() === findPath) return false;
      StatusMessage.showTemporaryMessage(FIND_PATH_SOURCE_CHANGED_MESSAGE);
      activation.cancel();
      return true;
    };

    activation.registerDisposer(findPath.changed.add(update));
    activation.registerDisposer(
      layer.layersChanged.add(() => {
        if (!cancelIfFindPathChanged()) rebuildEndpointRows();
      }),
    );
    activation.registerDisposer(
      connection.actionsDisabledReasonChanged.add(() => {
        const reason = connection.getInspectionDisabledReason();
        if (reason === undefined) {
          cancelIfFindPathChanged();
          return;
        }
        StatusMessage.showTemporaryMessage(reason);
        activation.cancel();
      }),
    );

    bindSpatialSkeletonViewDrag(activation);
    activation.bindInputEventMap(SKELETON_FIND_PATH_TOOL_INPUT_EVENT_MAP);
    activation.bindAction(
      SKELETON_FIND_PATH_SELECT_ENDPOINT,
      (event: ActionEvent<MouseEvent>) => {
        event.stopPropagation();
        event.detail.preventDefault();
        const skeletonLayer = this.getActiveSpatiallyIndexedSkeletonLayer();
        if (skeletonLayer === undefined) {
          StatusMessage.showTemporaryMessage(NO_SKELETON_LAYER_MESSAGE);
          return;
        }
        const pickedNode = this.resolvePickedNodeSelection(skeletonLayer);
        if (
          pickedNode?.segmentId === undefined ||
          pickedNode.position === undefined
        ) {
          StatusMessage.showTemporaryMessage(
            "Find Path endpoints must be skeleton nodes, not points on edges.",
          );
          return;
        }
        const selection = findPath.selectNode({
          nodeId: pickedNode.nodeId,
          segmentId: pickedNode.segmentId,
          position: new Float32Array(pickedNode.position),
        });
        if (selection !== SpatialSkeletonFindPathSelection.ACCEPTED) {
          StatusMessage.showTemporaryMessage(
            SELECTION_REJECTED_MESSAGES[selection],
          );
          return;
        }
        if (findPath.source === undefined || findPath.target === undefined) {
          return;
        }
        if (findPath.status === SpatialSkeletonFindPathStatus.PATH_FOUND) {
          StatusMessage.showTemporaryMessage("Path found!", 5000);
        } else {
          StatusMessage.showTemporaryMessage(describeStatus(findPath));
        }
      },
    );

    update();
  }
}

export function listSpatialSkeletonFindPathTool(
  layer: SegmentationUserLayer,
  onChange?: () => void,
) {
  if (onChange !== undefined) {
    layer.layersChanged.addOnce(onChange);
  }
  if (
    layer.spatiallyIndexedSkeletonLayer.value === undefined ||
    layer.skeletonSourceConnection.getFindPath() === undefined
  ) {
    return [];
  }
  return [{ type: SKELETON_FIND_PATH_TOOL_ID }];
}

export function registerSpatialSkeletonFindPathTool(
  contextType: typeof SegmentationUserLayer,
) {
  registerTool(
    contextType,
    SKELETON_FIND_PATH_TOOL_ID,
    (layer) => new SpatialSkeletonFindPathTool(layer),
    listSpatialSkeletonFindPathTool,
  );
}
