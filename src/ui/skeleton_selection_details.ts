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
 * @file Shows the selected skeleton node in the Selection panel.
 */

import "#src/ui/skeleton_selection_details.css";

import type {
  SegmentationLayerSelectionState,
  SegmentationUserLayer,
} from "#src/layer/segmentation/index.js";
import {
  getNodeIdFromLayerSelectionState,
  getSegmentIdFromLayerSelectionValue,
} from "#src/layer/segmentation/skeleton_node_selection.js";
import {
  isSkeletonNodeTrueEnd,
  classifySkeletonDisplayNodeType,
  getSkeletonNodeTypeLabel,
} from "#src/skeleton/node_attributes.js";
import { RefCounted } from "#src/util/disposable.js";
import type { DependentViewContext } from "#src/widget/dependent_view_widget.js";

export type SkeletonNodeDetailsLayer = Pick<
  SegmentationUserLayer,
  "skeletonNodeSelection" | "skeletonNodeAccess"
>;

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
      getSegmentIdFromLayerSelectionValue(state),
    ),
  );
  parent.appendChild(details.element);
  return true;
}

enum SkeletonNodeDetailsKind {
  MISSING,
  OUTLINE,
}

interface SkeletonNodeOutline {
  readonly kind: SkeletonNodeDetailsKind.OUTLINE;
  readonly nodeTypeLabel: string | undefined;
}

type SkeletonNodeDetailsModel =
  | { readonly kind: SkeletonNodeDetailsKind.MISSING }
  | SkeletonNodeOutline;

function readSkeletonNodeDetails(
  layer: SkeletonNodeDetailsLayer,
  nodeId: bigint,
  selectedSegmentId: bigint | undefined,
): SkeletonNodeDetailsModel {
  const { skeletonNodeSelection: selection } = layer;
  const selected = selection.selected.value;
  const segmentId =
    (selected?.nodeId === nodeId ? selected.segmentId : undefined) ??
    selectedSegmentId;
  if (segmentId === undefined) {
    return { kind: SkeletonNodeDetailsKind.MISSING };
  }
  const graph = selection.navigator.getGraph(segmentId);
  const graphNode = graph?.nodeById.get(nodeId);
  return {
    kind: SkeletonNodeDetailsKind.OUTLINE,
    nodeTypeLabel:
      graphNode === undefined
        ? undefined
        : getSkeletonNodeTypeLabel(
            classifySkeletonDisplayNodeType(
              graphNode,
              graph!.childrenByParent.get(nodeId)?.length ?? 0,
            ),
            isSkeletonNodeTrueEnd(graphNode),
          ),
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
    | ((model: SkeletonNodeDetailsModel) => void)
    | undefined;

  constructor(
    private readonly layer: SkeletonNodeDetailsLayer,
    private readonly selectedNodeId: bigint,
    private readonly selectedSegmentId: bigint | undefined,
  ) {
    super();
    this.element.classList.add("neuroglancer-selection-details-skeleton");
    const { skeletonNodeAccess, skeletonNodeSelection } = layer;
    const update = () => this.update();
    this.registerDisposer(skeletonNodeSelection.selected.changed.add(update));
    let unbindNodesChanged: (() => void) | undefined;
    const bindNodeAccess = () => {
      unbindNodesChanged?.();
      unbindNodesChanged = skeletonNodeAccess.value?.nodesChanged.add(update);
      update();
    };
    this.registerDisposer(skeletonNodeAccess.changed.add(bindNodeAccess));
    this.registerDisposer(() => unbindNodesChanged?.());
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
    const { skeletonNodeSelection } = layer;
    const selected = skeletonNodeSelection.selected.value;
    const segmentId =
      (selected?.nodeId === nodeId ? selected.segmentId : undefined) ??
      this.selectedSegmentId;
    const nodeAccess = layer.skeletonNodeAccess.value;
    return [
      segmentId === undefined
        ? undefined
        : nodeAccess?.getSegmentNodes(segmentId),
      selected,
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
}

class SkeletonNodeIdRow {
  private readonly value = document.createElement("span");
  readonly element = makePropertyRow("Node ID", this.value);

  update(nodeId: bigint) {
    this.value.textContent = `${nodeId}`;
  }
}
