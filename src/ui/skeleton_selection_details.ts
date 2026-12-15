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
 * @file Shows the selected skeleton node in the Selection panel: its position,
 * type, radius, confidence and description.
 */

import "#src/ui/skeleton_selection_details.css";

import type {
  SegmentationLayerSelectionState,
  SegmentationUserLayer,
} from "#src/layer/segmentation/index.js";
import { getNodeIdFromLayerSelectionState } from "#src/layer/segmentation/skeleton/node_selection.js";
import type { RenderLayerTransformOrError } from "#src/render_coordinate_transform.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import {
  getSkeletonNodeConfidence,
  getSkeletonNodeRadius,
  isSkeletonNodeTrueEnd,
  classifySkeletonDisplayNodeType,
  getSkeletonNodeTypeLabel,
  type SkeletonDisplayNodeType,
} from "#src/skeleton/node_attributes.js";
import { getSkeletonNodeTypeIcon } from "#src/ui/skeleton_node_icons.js";
import { RefCounted } from "#src/util/disposable.js";
import * as matrix from "#src/util/matrix.js";
import type { DependentViewContext } from "#src/widget/dependent_view_widget.js";
import { makeIcon } from "#src/widget/icon.js";

export type SkeletonNodeDetailsLayer = Pick<
  SegmentationUserLayer,
  | "spatialSkeletonEditSession"
  | "skeletonSourceConnection"
  | "skeletonNodeSelection"
  | "skeletonNodeAccess"
>;

interface FormattedSkeletonNodePosition {
  readonly copyText: string;
  readonly displayText: string;
  readonly fullText: string;
}

function formatPosition(
  position: ArrayLike<number>,
  dimensionNames: readonly string[] = ["x", "y", "z"],
): FormattedSkeletonNodePosition {
  const [x, y, z] = [0, 1, 2].map((index) =>
    Math.round(Number(position[index])),
  );
  return {
    copyText: `${x}, ${y}, ${z}`,
    displayText: `${x} ${y} ${z}`,
    fullText: `${dimensionNames[0]}: ${x} ${dimensionNames[1]}: ${y} ${dimensionNames[2]}: ${z}`,
  };
}

function formatSkeletonNodePosition(
  modelPosition: ArrayLike<number>,
  transform: RenderLayerTransformOrError | undefined,
): FormattedSkeletonNodePosition {
  if (transform === undefined || transform.error !== undefined) {
    return formatPosition(modelPosition);
  }
  const { rank } = transform;
  const paddedModelPosition = new Float32Array(rank);
  for (let i = 0; i < Math.min(modelPosition.length, rank); i++) {
    paddedModelPosition[i] = Number(modelPosition[i]);
  }
  const layerPosition = new Float32Array(rank);
  matrix.transformPoint(
    layerPosition,
    transform.modelToRenderLayerTransform,
    rank + 1,
    paddedModelPosition,
    rank,
  );
  return formatPosition(layerPosition, transform.layerDimensionNames);
}

export function displaySkeletonNodeSelection(
  layer: SkeletonNodeDetailsLayer,
  state: SegmentationLayerSelectionState,
  parent: HTMLElement,
  context: DependentViewContext,
): boolean {
  const nodeId = getNodeIdFromLayerSelectionState(state);
  if (nodeId === undefined) return false;
  const details = context.registerDisposer(
    new SkeletonNodeDetails(
      layer,
      nodeId,
      layer.skeletonNodeSelection.getSegmentId(state),
    ),
  );
  parent.appendChild(details.element);
  return true;
}

enum SkeletonNodeDetailsKind {
  MISSING,
  OUTLINE,
  COMPLETE,
}

interface SkeletonNodeOutline {
  readonly kind: SkeletonNodeDetailsKind.OUTLINE;
  readonly nodeTypeLabel: string | undefined;
}

interface CompleteSkeletonNode {
  readonly kind: SkeletonNodeDetailsKind.COMPLETE;
  readonly node: SkeletonNode;
  readonly nodeType: SkeletonDisplayNodeType;
  readonly nodeIsTrueEnd: boolean;
  readonly position: FormattedSkeletonNodePosition;
}

type SkeletonNodeDetailsModel =
  | { readonly kind: SkeletonNodeDetailsKind.MISSING }
  | SkeletonNodeOutline
  | CompleteSkeletonNode;

function readSkeletonNodeDetails(
  layer: SkeletonNodeDetailsLayer,
  nodeId: bigint,
  selectedSegmentId: bigint | undefined,
): SkeletonNodeDetailsModel {
  const {
    spatialSkeletonEditSession,
    skeletonSourceConnection: connection,
    skeletonNodeSelection: selection,
  } = layer;
  const transform = layer.skeletonNodeAccess.value?.displayState.transform
    .value as RenderLayerTransformOrError | undefined;
  const skeletonLayer = connection.getSpatiallyIndexedSkeletonLayer();
  const cachedNode = spatialSkeletonEditSession.getCachedNode(nodeId);
  const node = skeletonLayer?.getNode(nodeId) ?? cachedNode;
  if (node === undefined) {
    const selected = selection.selected.value;
    const segmentId =
      (selected?.nodeId === nodeId ? selected.segmentId : undefined) ??
      selectedSegmentId;
    if (segmentId === undefined) {
      return { kind: SkeletonNodeDetailsKind.MISSING };
    }
    const graph = selection.navigator.getGraph(segmentId);
    const graphNode = graph?.getNode(nodeId);
    return {
      kind: SkeletonNodeDetailsKind.OUTLINE,
      nodeTypeLabel:
        graphNode === undefined
          ? undefined
          : getSkeletonNodeTypeLabel(
              classifySkeletonDisplayNodeType(
                graphNode,
                graph!.getChildCount(nodeId),
              ),
              isSkeletonNodeTrueEnd(graphNode),
            ),
    };
  }
  const graph = selection.navigator.getGraph(node.segmentId);
  const childCount =
    graph?.getNode(nodeId) === undefined
      ? undefined
      : graph.getChildCount(nodeId);
  return {
    kind: SkeletonNodeDetailsKind.COMPLETE,
    node,
    nodeType: classifySkeletonDisplayNodeType(node, childCount),
    nodeIsTrueEnd: isSkeletonNodeTrueEnd(node),
    position: formatSkeletonNodePosition(node.position, transform),
  };
}

function getStructureKey(model: SkeletonNodeDetailsModel) {
  return `${model.kind}`;
}

function makePropertyRow(label: string, value: string | HTMLElement) {
  const row = document.createElement("div");
  row.classList.add("neuroglancer-annotation-property");
  const nameElement = document.createElement("div");
  nameElement.classList.add("neuroglancer-annotation-property-label");
  nameElement.textContent = label;
  const valueElement = document.createElement("div");
  valueElement.classList.add("neuroglancer-annotation-property-value");
  valueElement.append(value);
  row.append(nameElement, valueElement);
  return row;
}

function formatEditableNumber(value: number | undefined, fallback = "0") {
  return value === undefined ? fallback : `${value}`;
}

// Swapping children only on change keeps the focused element's focus.
function showChildren(parent: HTMLElement, children: readonly HTMLElement[]) {
  const current = parent.children;
  if (
    current.length === children.length &&
    children.every((child, index) => current[index] === child)
  ) {
    return;
  }
  parent.replaceChildren(...children);
}

class SkeletonNodeDetails extends RefCounted {
  readonly element = document.createElement("div");
  private structureKey: string | undefined;
  private shownInputs: readonly unknown[] | undefined;
  private refreshShownNode:
    ((model: SkeletonNodeDetailsModel) => void) | undefined;

  constructor(
    private readonly layer: SkeletonNodeDetailsLayer,
    private readonly selectedNodeId: bigint,
    private readonly selectedSegmentId: bigint | undefined,
  ) {
    super();
    this.element.classList.add("neuroglancer-selection-details-skeleton");
    const {
      spatialSkeletonEditSession,
      skeletonNodeAccess,
      skeletonNodeSelection,
    } = layer;
    const update = () => this.update();
    this.registerDisposer(
      spatialSkeletonEditSession.nodeDataVersion.changed.add(update),
    );
    this.registerDisposer(
      spatialSkeletonEditSession.spatialSkeletonDisplay.changed.add(update),
    );
    this.registerDisposer(skeletonNodeSelection.selected.changed.add(update));
    let nodeAccessContext: RefCounted | undefined;
    const bindNodeAccess = () => {
      nodeAccessContext?.dispose();
      nodeAccessContext = new RefCounted();
      const nodeAccess = skeletonNodeAccess.value;
      if (nodeAccess !== undefined) {
        nodeAccessContext.registerDisposer(nodeAccess.nodesChanged.add(update));
        nodeAccessContext.registerDisposer(
          nodeAccess.displayState.transform.changed.add(update),
        );
      }
      update();
    };
    this.registerDisposer(skeletonNodeAccess.changed.add(bindNodeAccess));
    this.registerDisposer(() => nodeAccessContext?.dispose());
    bindNodeAccess();
  }

  private update() {
    const inputs = this.readInputs();
    const { shownInputs } = this;
    if (
      shownInputs !== undefined &&
      inputs.every((input, index) => input === shownInputs[index])
    ) {
      return;
    }
    this.shownInputs = inputs;
    this.render();
  }

  // Everything the panel reads, by identity, so a chunk load elsewhere costs no work.
  private readInputs(): readonly unknown[] {
    const { layer } = this;
    const nodeId = this.selectedNodeId;
    const { spatialSkeletonEditSession, skeletonNodeSelection } = layer;
    const skeletonLayer =
      layer.skeletonSourceConnection.getSpatiallyIndexedSkeletonLayer();
    const cachedNode = spatialSkeletonEditSession.getCachedNode(nodeId);
    const node = skeletonLayer?.getNode(nodeId) ?? cachedNode;
    const selected = skeletonNodeSelection.selected.value;
    const segmentId =
      node?.segmentId ??
      (selected?.nodeId === nodeId ? selected.segmentId : undefined) ??
      this.selectedSegmentId;
    const nodeAccess = layer.skeletonNodeAccess.value;
    return [
      node,
      cachedNode,
      segmentId === undefined
        ? undefined
        : spatialSkeletonEditSession.getCachedSegmentNodes(segmentId),
      segmentId === undefined
        ? undefined
        : nodeAccess?.getSegmentNodes(segmentId),
      nodeAccess?.displayState.transform.value,
      selected,
      spatialSkeletonEditSession.spatialSkeletonDisplay.value,
      spatialSkeletonEditSession.nodeDataVersion.value,
      skeletonLayer,
    ];
  }

  private render() {
    const model = readSkeletonNodeDetails(
      this.layer,
      this.selectedNodeId,
      this.selectedSegmentId,
    );
    const structureKey = getStructureKey(model);
    if (structureKey !== this.structureKey) {
      this.structureKey = structureKey;
      this.refreshShownNode = this.build(model);
    }
    this.refreshShownNode?.(model);
  }

  private build(
    model: SkeletonNodeDetailsModel,
  ): ((model: SkeletonNodeDetailsModel) => void) | undefined {
    this.element.replaceChildren();
    switch (model.kind) {
      case SkeletonNodeDetailsKind.MISSING: {
        const message = document.createElement("div");
        message.classList.add(
          "neuroglancer-selection-details-segment-description",
        );
        message.textContent =
          "Selected node is not available in the current loaded or cached skeleton data.";
        this.element.appendChild(message);
        return undefined;
      }
      case SkeletonNodeDetailsKind.OUTLINE:
        return this.buildOutline();
      case SkeletonNodeDetailsKind.COMPLETE:
        return this.buildComplete();
    }
  }

  private buildOutline() {
    const nodeTypeValue = document.createElement("span");
    const nodeTypeRow = makePropertyRow("Node type", nodeTypeValue);
    const nodeIdRow = new SkeletonNodeIdRow();
    return (model: SkeletonNodeDetailsModel) => {
      if (model.kind !== SkeletonNodeDetailsKind.OUTLINE) return;
      nodeIdRow.update(this.selectedNodeId);
      const rows = [nodeIdRow.element];
      if (model.nodeTypeLabel !== undefined) {
        nodeTypeValue.textContent = model.nodeTypeLabel;
        rows.push(nodeTypeRow);
      }
      showChildren(this.element, rows);
    };
  }

  private buildComplete() {
    const summary = document.createElement("div");
    summary.classList.add("neuroglancer-selection-details-skeleton-summary");
    const icon = document.createElement("span");
    icon.classList.add("neuroglancer-selection-details-skeleton-summary-icon");
    const coordinates = document.createElement("span");
    coordinates.classList.add(
      "neuroglancer-selection-details-skeleton-summary-coordinates",
    );
    summary.append(icon, coordinates);
    let shownIconSvg: string | undefined;

    const nodeIdRow = new SkeletonNodeIdRow();
    const nodeTypeValue = document.createElement("span");
    const nodeTypeRow = makePropertyRow("Node type", nodeTypeValue);
    const radiusValue = document.createElement("span");
    const radiusRow = makePropertyRow("Radius", radiusValue);
    const confidenceValue = document.createElement("span");
    const confidenceRow = makePropertyRow("Confidence level", confidenceValue);
    const readonlyDescription = document.createElement("div");
    readonlyDescription.classList.add(
      "neuroglancer-selection-details-skeleton-description",
    );

    return (model: SkeletonNodeDetailsModel) => {
      if (model.kind !== SkeletonNodeDetailsKind.COMPLETE) return;
      const { node, nodeType, nodeIsTrueEnd, position } = model;
      const nodeTypeLabel = getSkeletonNodeTypeLabel(nodeType, nodeIsTrueEnd);
      const iconSvg = getSkeletonNodeTypeIcon(nodeType, nodeIsTrueEnd);
      if (iconSvg !== shownIconSvg) {
        shownIconSvg = iconSvg;
        icon.replaceChildren(makeIcon({ svg: iconSvg, clickable: false }));
      }
      icon.title = nodeTypeLabel;
      coordinates.textContent = position.displayText;
      coordinates.title = position.fullText;
      nodeTypeValue.textContent = nodeTypeLabel;
      radiusValue.textContent = formatEditableNumber(
        getSkeletonNodeRadius(node),
        "Unavailable",
      );
      confidenceValue.textContent = formatEditableNumber(
        getSkeletonNodeConfidence(node),
        "Unavailable",
      );
      const description = node.description ?? "";
      readonlyDescription.textContent = description;
      nodeIdRow.update(node.nodeId);
      showChildren(this.element, [
        summary,
        nodeIdRow.element,
        nodeTypeRow,
        radiusRow,
        confidenceRow,
        ...(description.length > 0 ? [readonlyDescription] : []),
      ]);
    };
  }
}

class SkeletonNodeIdRow {
  private readonly value = document.createElement("span");
  readonly element = makePropertyRow("Node ID", this.value);

  update(nodeId: bigint) {
    this.value.textContent = `${nodeId}`;
  }
}
