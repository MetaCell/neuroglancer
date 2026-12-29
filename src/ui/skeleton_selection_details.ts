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
 * @file Shows the selected skeleton node in the Selection panel, with controls
 * that delete or reroot it and edit its true end, radius, confidence and
 * description.
 */

import "#src/ui/skeleton_selection_details.css";

import { debounce } from "lodash-es";

import type {
  SegmentationLayerSelectionState,
  SegmentationUserLayer,
} from "#src/layer/segmentation/index.js";
import {
  getNodeIdFromLayerSelectionState,
  getSegmentIdFromLayerSelectionValue,
} from "#src/layer/segmentation/skeleton_node_selection.js";
import type { RenderLayerTransformOrError } from "#src/render_coordinate_transform.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import {
  executeSpatialSkeletonDeleteNode,
  executeSpatialSkeletonNodeConfidenceUpdate,
  executeSpatialSkeletonNodeDescriptionUpdate,
  executeSpatialSkeletonNodeRadiusUpdate,
  executeSpatialSkeletonNodeTrueEndUpdate,
  executeSpatialSkeletonReroot,
  ensureSpatialSkeletonEditIdentities,
  showSpatialSkeletonActionError,
} from "#src/skeleton/edit/submit_edits.js";
import type { SpatialSkeletonIdentityService } from "#src/skeleton/edit_queue/api.js";
import {
  SPATIAL_SKELETON_ACTION_DESCRIPTIONS,
  SpatialSkeletonActions,
} from "#src/skeleton/edit_queue/edit_commands.js";
import {
  getSkeletonNodeConfidence,
  getSkeletonNodeRadius,
  isSkeletonNodeTrueEnd,
  classifySkeletonDisplayNodeType,
  getSkeletonNodeTypeLabel,
  SkeletonDisplayNodeType,
} from "#src/skeleton/node_attributes.js";
import { PROVISIONAL_SEGMENT_COLOR } from "#src/skeleton/provisional_segment_color.js";
import { StatusMessage } from "#src/status.js";
import { getSkeletonNodeTypeIcon } from "#src/ui/skeleton_node_icons.js";
import { serializeColor } from "#src/util/color.js";
import { RefCounted } from "#src/util/disposable.js";
import * as matrix from "#src/util/matrix.js";
import { makeDeleteButton } from "#src/widget/delete_button.js";
import type { DependentViewContext } from "#src/widget/dependent_view_widget.js";
import { DEFER_REBUILD_WHILE_INTERACTING_ATTRIBUTE } from "#src/widget/dependent_view_widget.js";
import { makeIcon } from "#src/widget/icon.js";

export type SkeletonNodeDetailsLayer = Pick<
  SegmentationUserLayer,
  | "skeletonStore"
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

// A provisional skeleton has no permanent segment ID to show.
export function displayProvisionalSkeletonSegment(
  layer: SkeletonNodeDetailsLayer,
  state: SegmentationLayerSelectionState,
  parent: HTMLElement,
): boolean {
  const segmentId = getSegmentIdFromLayerSelectionValue(state);
  if (
    segmentId === undefined ||
    !layer.spatialSkeletonEditSession.display.provisionalSegmentIds.has(
      segmentId,
    )
  ) {
    return false;
  }
  const segmentChip = document.createElement("span");
  segmentChip.classList.add(
    "neuroglancer-selection-details-skeleton-segment-chip",
  );
  segmentChip.textContent = "Preview";
  segmentChip.style.backgroundColor = serializeColor(PROVISIONAL_SEGMENT_COLOR);
  segmentChip.title =
    "Preview skeleton. Red means the skeleton source has not yet confirmed its permanent skeleton ID.";
  const element = document.createElement("div");
  element.classList.add("neuroglancer-selection-details-skeleton");
  element.appendChild(makePropertyRow("Segment ID", segmentChip));
  parent.appendChild(element);
  return true;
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
      getSegmentIdFromLayerSelectionValue(state),
    ),
  );
  parent.appendChild(details.element);
  return true;
}

enum SkeletonNodeDetailsKind {
  MISSING,
  OUTLINE,
  COMPLETE,
  EDITABLE,
}

interface SkeletonNodeOutline {
  readonly kind: SkeletonNodeDetailsKind.OUTLINE;
  readonly nodeTypeLabel: string | undefined;
  readonly provisionalNode: boolean;
}

type SkeletonNodeDetailsAction =
  | typeof SpatialSkeletonActions.deleteNodes
  | typeof SpatialSkeletonActions.rerootSkeletons
  | typeof SpatialSkeletonActions.editNodeTrueEnd
  | typeof SpatialSkeletonActions.editNodeRadius
  | typeof SpatialSkeletonActions.editNodeConfidence
  | typeof SpatialSkeletonActions.editNodeDescription;

type SkeletonNodeDisabledReasons = Readonly<
  Record<SkeletonNodeDetailsAction, string | undefined>
>;

function getLoadSkeletonPrompt(action: SkeletonNodeDetailsAction) {
  return `Load the active skeleton in the Skeleton tab to ${SPATIAL_SKELETON_ACTION_DESCRIPTIONS[action].failureLabel}.`;
}

interface CompleteSkeletonNode {
  readonly kind: SkeletonNodeDetailsKind.COMPLETE;
  readonly node: SkeletonNode;
  readonly nodeType: SkeletonDisplayNodeType;
  readonly nodeIsTrueEnd: boolean;
  readonly nodeTypeLabel: string;
  readonly position: FormattedSkeletonNodePosition;
  readonly provisionalNode: boolean;
}

interface EditableSkeletonNode extends Omit<CompleteSkeletonNode, "kind"> {
  readonly kind: SkeletonNodeDetailsKind.EDITABLE;
  readonly isLeaf: boolean;
  readonly confidenceValues: readonly number[] | undefined;
  readonly disabledReasons: SkeletonNodeDisabledReasons;
}

type SkeletonNodeDetailsModel =
  | { readonly kind: SkeletonNodeDetailsKind.MISSING }
  | SkeletonNodeOutline
  | CompleteSkeletonNode
  | EditableSkeletonNode;

function readSkeletonNodeDetails(
  layer: SkeletonNodeDetailsLayer,
  nodeId: bigint,
  selectedSegmentId: bigint | undefined,
): SkeletonNodeDetailsModel {
  const {
    skeletonStore,
    spatialSkeletonEditSession,
    skeletonSourceConnection: connection,
    skeletonNodeSelection: selection,
  } = layer;
  const nodeAccess = layer.skeletonNodeAccess.value;
  const transform = nodeAccess?.displayState.transform.value as
    | RenderLayerTransformOrError
    | undefined;
  const recordsTrueEndsAndDescriptions =
    nodeAccess?.recordsTrueEndsAndDescriptions ?? false;
  const provisionalNode =
    spatialSkeletonEditSession.display.snapshot.value.provisionalNodeIds.includes(
      nodeId,
    );
  const skeletonLayer = connection.getSpatiallyIndexedSkeletonLayer();
  const cachedNode = skeletonStore.getNode(nodeId);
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
    const graphNode = graph?.nodeById.get(nodeId);
    return {
      kind: SkeletonNodeDetailsKind.OUTLINE,
      provisionalNode,
      nodeTypeLabel:
        graphNode === undefined
          ? undefined
          : getSkeletonNodeTypeLabel(
              classifySkeletonDisplayNodeType(
                graphNode,
                graph!.childrenByParent.get(nodeId)?.length ?? 0,
              ),
              {
                nodeIsTrueEnd: isSkeletonNodeTrueEnd(graphNode),
                recordsTrueEndsAndDescriptions,
              },
            ),
    };
  }
  const segmentNodes = skeletonStore.getSegmentNodes(node.segmentId);
  const childCount = segmentNodes?.filter(
    (candidate) => candidate.parentNodeId === node.nodeId,
  ).length;
  const nodeType = classifySkeletonDisplayNodeType(node, childCount);
  const nodeIsTrueEnd = isSkeletonNodeTrueEnd(node);
  const editSource = skeletonLayer?.editableSource;
  if (editSource === undefined) {
    return {
      kind: SkeletonNodeDetailsKind.COMPLETE,
      node,
      nodeType,
      nodeIsTrueEnd,
      nodeTypeLabel: getSkeletonNodeTypeLabel(nodeType, {
        nodeIsTrueEnd,
        recordsTrueEndsAndDescriptions,
      }),
      position: formatSkeletonNodePosition(node.position, transform),
      provisionalNode,
    };
  }
  const editReason = (action: SkeletonNodeDetailsAction) =>
    cachedNode === undefined
      ? getLoadSkeletonPrompt(action)
      : connection.getActionsDisabledReason([action]);
  return {
    kind: SkeletonNodeDetailsKind.EDITABLE,
    node,
    nodeType,
    nodeIsTrueEnd,
    nodeTypeLabel: getSkeletonNodeTypeLabel(nodeType, {
      nodeIsTrueEnd,
      recordsTrueEndsAndDescriptions,
    }),
    isLeaf: childCount === 0,
    position: formatSkeletonNodePosition(node.position, transform),
    provisionalNode,
    confidenceValues: editSource?.confidenceValues,
    disabledReasons: {
      [SpatialSkeletonActions.deleteNodes]:
        segmentNodes === undefined
          ? getLoadSkeletonPrompt(SpatialSkeletonActions.deleteNodes)
          : node.parentNodeId === undefined && childCount! > 0
            ? "Reroot the skeleton manually before deleting the current root node."
            : connection.getActionsDisabledReason([
                SpatialSkeletonActions.deleteNodes,
              ]),
      [SpatialSkeletonActions.rerootSkeletons]:
        node.parentNodeId === undefined
          ? "Selected node is already root."
          : nodeIsTrueEnd
            ? "True end nodes cannot be set as root. Clear the true end state first."
            : (connection.getActionsDisabledReason([
                SpatialSkeletonActions.rerootSkeletons,
              ]) ??
              (segmentNodes === undefined
                ? getLoadSkeletonPrompt(SpatialSkeletonActions.rerootSkeletons)
                : undefined)),
      [SpatialSkeletonActions.editNodeTrueEnd]: editReason(
        SpatialSkeletonActions.editNodeTrueEnd,
      ),
      [SpatialSkeletonActions.editNodeRadius]: editReason(
        SpatialSkeletonActions.editNodeRadius,
      ),
      [SpatialSkeletonActions.editNodeConfidence]: editReason(
        SpatialSkeletonActions.editNodeConfidence,
      ),
      [SpatialSkeletonActions.editNodeDescription]: editReason(
        SpatialSkeletonActions.editNodeDescription,
      ),
    },
  };
}

// Editors rebuild only when this changes, so typed input survives updates.
function getStructureKey(model: SkeletonNodeDetailsModel) {
  if (model.kind !== SkeletonNodeDetailsKind.EDITABLE) return `${model.kind}`;
  const { disabledReasons } = model;
  return [
    model.kind,
    disabledReasons[SpatialSkeletonActions.editNodeRadius] === undefined,
    disabledReasons[SpatialSkeletonActions.editNodeConfidence] === undefined,
    disabledReasons[SpatialSkeletonActions.editNodeDescription] === undefined,
    model.confidenceValues?.join(","),
  ].join(";");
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

function setDisabledReason(
  element: HTMLElement,
  disabledReason: string | undefined,
  enabledTitle?: string,
) {
  const title = disabledReason ?? enabledTitle;
  if (title === undefined) {
    element.removeAttribute("title");
  } else {
    element.title = title;
  }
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
  private structureLifetime: RefCounted | undefined;
  private shownInputs: readonly unknown[] | undefined;
  private refreshShownNode:
    | ((model: SkeletonNodeDetailsModel) => void)
    | undefined;
  private nodeHandle:
    | {
        readonly identities: SpatialSkeletonIdentityService;
        readonly node: ReturnType<
          SpatialSkeletonIdentityService["getOrCreateNodeHandle"]
        >;
      }
    | undefined;

  constructor(
    private readonly layer: SkeletonNodeDetailsLayer,
    private readonly selectedNodeId: bigint,
    private readonly selectedSegmentId: bigint | undefined,
  ) {
    super();
    this.element.classList.add("neuroglancer-selection-details-skeleton");
    this.element.setAttribute(DEFER_REBUILD_WHILE_INTERACTING_ATTRIBUTE, "");
    const {
      skeletonStore,
      spatialSkeletonEditSession,
      skeletonNodeAccess,
      skeletonNodeSelection,
    } = layer;
    const update = () => this.update();
    this.registerDisposer(skeletonStore.changed.add(update));
    this.registerDisposer(
      layer.skeletonSourceConnection.actionsDisabledReasonChanged.add(update),
    );
    this.registerDisposer(
      spatialSkeletonEditSession.display.snapshot.changed.add(update),
    );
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
    const nodeId = this.getNodeId();
    const { skeletonStore, spatialSkeletonEditSession, skeletonNodeSelection } =
      layer;
    const skeletonLayer =
      layer.skeletonSourceConnection.getSpatiallyIndexedSkeletonLayer();
    const cachedNode = skeletonStore.getNode(nodeId);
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
        : skeletonStore.getSegmentNodes(segmentId),
      segmentId === undefined
        ? undefined
        : nodeAccess?.getSegmentNodes(segmentId),
      nodeAccess?.displayState.transform.value,
      selected,
      spatialSkeletonEditSession.display.snapshot.value,
      skeletonStore.changed.count,
      layer.skeletonSourceConnection.actionsDisabledReasonChanged.count,
      skeletonLayer,
      skeletonLayer?.editableSource,
    ];
  }

  private render() {
    const model = readSkeletonNodeDetails(
      this.layer,
      this.getNodeId(),
      this.selectedSegmentId,
    );
    const structureKey = getStructureKey(model);
    if (structureKey !== this.structureKey) {
      this.structureKey = structureKey;
      this.structureLifetime?.dispose();
      const lifetime = (this.structureLifetime = new RefCounted());
      this.refreshShownNode = this.build(model, lifetime);
    }
    this.refreshShownNode?.(model);
  }

  disposed() {
    this.structureLifetime?.dispose();
    super.disposed();
  }

  private build(
    model: SkeletonNodeDetailsModel,
    lifetime: RefCounted,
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
      case SkeletonNodeDetailsKind.EDITABLE:
        return this.buildEditable(model, lifetime);
    }
  }

  private buildOutline() {
    const nodeTypeValue = document.createElement("span");
    const nodeTypeRow = makePropertyRow("Node type", nodeTypeValue);
    const nodeIdRow = new SkeletonNodeIdRow();
    return (model: SkeletonNodeDetailsModel) => {
      if (model.kind !== SkeletonNodeDetailsKind.OUTLINE) return;
      nodeIdRow.update(this.getNodeId(), model.provisionalNode);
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
      const { node, nodeType, nodeIsTrueEnd, nodeTypeLabel, position } = model;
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
      nodeIdRow.update(node.nodeId, model.provisionalNode);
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

  private buildEditable(
    initialModel: EditableSkeletonNode,
    lifetime: RefCounted,
  ) {
    const { layer } = this;
    const connection = layer.skeletonSourceConnection;
    const summary = document.createElement("div");
    summary.classList.add("neuroglancer-selection-details-skeleton-summary");
    const icon = document.createElement("span");
    icon.classList.add("neuroglancer-selection-details-skeleton-summary-icon");
    const coordinates = document.createElement("span");
    coordinates.classList.add(
      "neuroglancer-selection-details-skeleton-summary-coordinates",
    );
    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.classList.add(
      "neuroglancer-selection-details-skeleton-action",
    );
    let deletePending = false;
    const deleteNode = async () => {
      deletePending = true;
      try {
        await executeSpatialSkeletonDeleteNode(
          connection,
          this.getNodeForEdit(),
        );
      } catch (error) {
        showSpatialSkeletonActionError(
          SpatialSkeletonActions.deleteNodes,
          error,
        );
      } finally {
        deletePending = false;
      }
    };
    deleteButton.addEventListener("click", () => {
      if (deleteButton.disabled || deletePending) return;
      void deleteNode();
    });
    deleteButton.appendChild(makeDeleteButton({ clickable: false }));
    summary.append(icon, coordinates, deleteButton);
    let shownIconSvg: string | undefined;

    const nodeIdRow = new SkeletonNodeIdRow();
    let choicePending = false;
    const runChoice = async (
      action: SkeletonNodeDetailsAction,
      run: (node: SkeletonNode) => Promise<unknown>,
    ) => {
      if (choicePending) return;
      choicePending = true;
      this.render();
      try {
        await run(this.getNodeForEdit());
      } catch (error) {
        showSpatialSkeletonActionError(action, error);
      } finally {
        choicePending = false;
        this.render();
      }
    };
    const nodeTypeControl = lifetime.registerDisposer(
      new SkeletonNodeTypeControl({
        reroot: () =>
          void runChoice(SpatialSkeletonActions.rerootSkeletons, (node) =>
            executeSpatialSkeletonReroot(connection, node),
          ),
        setTrueEnd: (trueEnd) =>
          void runChoice(SpatialSkeletonActions.editNodeTrueEnd, (node) =>
            executeSpatialSkeletonNodeTrueEndUpdate(connection, {
              node,
              nextIsTrueEnd: trueEnd,
            }),
          ),
      }),
    );
    const nodeTypeRow = makePropertyRow("Node type", nodeTypeControl.element);

    const { disabledReasons } = initialModel;
    const editors: SkeletonNodePropertyEditor[] = [];
    const makeEditorRow = (
      label: string,
      editable: boolean,
      readonlyText: (node: SkeletonNode) => string,
      makeEditor: () => SkeletonNodePropertyEditor,
    ) => {
      if (!editable) {
        const value = document.createElement("span");
        return {
          row: makePropertyRow(label, value),
          refresh: (node: SkeletonNode) => {
            value.textContent = readonlyText(node);
          },
        };
      }
      const editor = lifetime.registerDisposer(makeEditor());
      editors.push(editor);
      return { row: makePropertyRow(label, editor.control), refresh: () => {} };
    };
    const radius = makeEditorRow(
      "Radius",
      disabledReasons[SpatialSkeletonActions.editNodeRadius] === undefined,
      (node) =>
        formatEditableNumber(getSkeletonNodeRadius(node), "Unavailable"),
      () => {
        const input = document.createElement("input");
        input.type = "number";
        input.step = "any";
        return new SkeletonNodePropertyEditor(input, {
          action: SpatialSkeletonActions.editNodeRadius,
          read: (node) => formatEditableNumber(getSkeletonNodeRadius(node)),
          isSaved: (node, text) =>
            Number(text) === (getSkeletonNodeRadius(node) ?? 0),
          commitDelayMilliseconds: 500,
          validate: (text) =>
            Number.isFinite(Number(text))
              ? undefined
              : "Radius must be a finite number.",
          commit: (node, text) =>
            executeSpatialSkeletonNodeRadiusUpdate(connection, {
              node,
              nextRadius: Number(text),
            }),
          getNodeForEdit: () => this.getNodeForEdit(),
        });
      },
    );
    const confidence = makeEditorRow(
      "Confidence level",
      disabledReasons[SpatialSkeletonActions.editNodeConfidence] === undefined,
      (node) =>
        formatEditableNumber(getSkeletonNodeConfidence(node), "Unavailable"),
      () => {
        const committed = getSkeletonNodeConfidence(initialModel.node) ?? 0;
        const selectValues =
          initialModel.confidenceValues === undefined
            ? undefined
            : Array.from(
                new Set([...initialModel.confidenceValues, committed]),
              ).filter((value) => Number.isFinite(value));
        let control: HTMLInputElement | HTMLSelectElement;
        if (selectValues === undefined) {
          const input = document.createElement("input");
          input.type = "number";
          input.min = "0";
          input.max = "100";
          input.step = "any";
          control = input;
        } else {
          control = document.createElement("select");
          for (const value of selectValues) {
            const option = document.createElement("option");
            option.value = `${value}`;
            option.textContent = formatEditableNumber(value);
            control.appendChild(option);
          }
        }
        return new SkeletonNodePropertyEditor(control, {
          action: SpatialSkeletonActions.editNodeConfidence,
          read: (node) => `${getSkeletonNodeConfidence(node) ?? 0}`,
          isSaved: (node, text) =>
            Number(text) === (getSkeletonNodeConfidence(node) ?? 0),
          validate: (text) => {
            const value = Number(text);
            if (!Number.isFinite(value)) {
              return "Confidence must be a finite number.";
            }
            if (selectValues === undefined) {
              return value >= 0 && value <= 100
                ? undefined
                : "Confidence must be from 0 to 100.";
            }
            return selectValues.includes(value)
              ? undefined
              : "Confidence must use one of the supported values.";
          },
          commit: (node, text) =>
            executeSpatialSkeletonNodeConfidenceUpdate(connection, {
              node,
              nextConfidence: Number(text),
            }),
          getNodeForEdit: () => this.getNodeForEdit(),
        });
      },
    );
    let descriptionEditor: SkeletonNodePropertyEditor | undefined;
    const readonlyDescription = document.createElement("div");
    readonlyDescription.classList.add(
      "neuroglancer-selection-details-skeleton-description",
    );
    if (
      disabledReasons[SpatialSkeletonActions.editNodeDescription] === undefined
    ) {
      const textarea = document.createElement("textarea");
      textarea.classList.add(
        "neuroglancer-selection-details-skeleton-description",
      );
      textarea.rows = 3;
      textarea.placeholder = "Description";
      descriptionEditor = lifetime.registerDisposer(
        new SkeletonNodePropertyEditor(textarea, {
          action: SpatialSkeletonActions.editNodeDescription,
          read: (node) => node.description ?? "",
          isSaved: (node, text) => (node.description ?? "") === text,
          validate: () => undefined,
          commit: (node, text) =>
            executeSpatialSkeletonNodeDescriptionUpdate(connection, {
              node,
              nextDescription: text,
            }),
          getNodeForEdit: () => this.getNodeForEdit(),
        }),
      );
      editors.push(descriptionEditor);
    }
    if (editors.length > 0) {
      lifetime.registerEventListener(this.element, "focusin", () =>
        this.ensureNodeHandle(),
      );
    }

    return (model: SkeletonNodeDetailsModel) => {
      if (model.kind !== SkeletonNodeDetailsKind.EDITABLE) return;
      const { node, nodeType, nodeIsTrueEnd, nodeTypeLabel, position } = model;
      const reasons = model.disabledReasons;
      const iconSvg = getSkeletonNodeTypeIcon(nodeType, nodeIsTrueEnd);
      if (iconSvg !== shownIconSvg) {
        shownIconSvg = iconSvg;
        icon.replaceChildren(makeIcon({ svg: iconSvg, clickable: false }));
      }
      icon.title = nodeTypeLabel;
      coordinates.textContent = position.displayText;
      coordinates.title = position.fullText;
      const deleteReason = reasons[SpatialSkeletonActions.deleteNodes];
      deleteButton.disabled = deleteReason !== undefined;
      setDisabledReason(deleteButton, deleteReason, "Delete node");
      const pendingReason = choicePending
        ? "Saving the previous change."
        : undefined;
      nodeTypeControl.update(
        { nodeType, nodeIsTrueEnd, isLeaf: model.isLeaf },
        {
          reroot:
            pendingReason ?? reasons[SpatialSkeletonActions.rerootSkeletons],
          trueEnd:
            pendingReason ?? reasons[SpatialSkeletonActions.editNodeTrueEnd],
        },
      );
      radius.refresh(node);
      confidence.refresh(node);
      for (const editor of editors) {
        editor.refresh(node, reasons[editor.action]);
      }
      const description = node.description ?? "";
      readonlyDescription.textContent = description;
      setDisabledReason(
        readonlyDescription,
        reasons[SpatialSkeletonActions.editNodeDescription],
      );
      nodeIdRow.update(node.nodeId, model.provisionalNode);
      showChildren(this.element, [
        summary,
        nodeIdRow.element,
        nodeTypeRow,
        radius.row,
        confidence.row,
        ...(descriptionEditor !== undefined
          ? [descriptionEditor.control]
          : description.length > 0
            ? [readonlyDescription]
            : []),
      ]);
    };
  }

  // While an editor is open, the node keeps its handle when the server renumbers it.
  private getNodeId() {
    const handle = this.nodeHandle;
    if (handle === undefined) return this.selectedNodeId;
    return handle.identities.resolveNode(handle.node) ?? this.selectedNodeId;
  }

  // Taken when editing starts, so an edit typed during renumbering still reaches the node.
  private ensureNodeHandle() {
    if (this.nodeHandle !== undefined) return this.nodeHandle;
    const identities = ensureSpatialSkeletonEditIdentities(
      this.layer.skeletonSourceConnection,
    );
    return (this.nodeHandle = {
      identities,
      node: identities.getOrCreateNodeHandle(this.selectedNodeId),
    });
  }

  private getNodeForEdit(): SkeletonNode {
    const { skeletonStore, spatialSkeletonEditSession } = this.layer;
    const { identities, node } = this.ensureNodeHandle();
    if (identities !== spatialSkeletonEditSession.getEditingIdentityService()) {
      throw new Error("The skeleton editor's source is no longer active.");
    }
    const currentNodeId = identities.resolveNode(node);
    const currentNode =
      currentNodeId === undefined
        ? undefined
        : skeletonStore.getNode(currentNodeId);
    if (currentNode === undefined) {
      throw new Error(
        `Node ${this.selectedNodeId} is missing from the inspected skeleton cache.`,
      );
    }
    return currentNode;
  }
}

class SkeletonNodeIdRow {
  private readonly value = document.createElement("span");
  readonly element = makePropertyRow("Node ID", this.value);

  update(nodeId: bigint, provisional: boolean) {
    const { value } = this;
    if (provisional) {
      value.textContent = "Preview";
      value.title =
        "Preview node. The skeleton source has not yet confirmed its permanent node ID.";
    } else {
      value.textContent = `${nodeId}`;
      value.removeAttribute("title");
    }
  }
}

interface SkeletonNodePropertyEditorOptions {
  readonly action: SkeletonNodeDetailsAction;
  readonly read: (node: SkeletonNode) => string;
  readonly isSaved: (node: SkeletonNode, text: string) => boolean;
  // Spinner steps and typing within this delay save once.
  readonly commitDelayMilliseconds?: number;
  readonly validate: (text: string) => string | undefined;
  readonly commit: (node: SkeletonNode, text: string) => Promise<unknown>;
  readonly getNodeForEdit: () => SkeletonNode;
}

class SkeletonNodePropertyEditor extends RefCounted {
  private pending = false;
  private disabledReason: string | undefined;
  private shownNode: SkeletonNode | undefined;

  constructor(
    readonly control:
      | HTMLInputElement
      | HTMLSelectElement
      | HTMLTextAreaElement,
    private readonly options: SkeletonNodePropertyEditorOptions,
  ) {
    super();
    control.classList.add(
      "neuroglancer-selection-details-skeleton-properties-input",
    );
    this.registerEventListener(control, "input", () => this.updateState());
    const { commitDelayMilliseconds } = options;
    if (commitDelayMilliseconds === undefined) {
      this.registerEventListener(control, "change", () => this.commit());
    } else {
      const delayedCommit = this.registerCancellable(
        debounce(() => this.commit(), commitDelayMilliseconds),
      );
      this.registerEventListener(control, "change", delayedCommit);
      this.registerEventListener(control, "blur", () => delayedCommit.flush());
    }
    this.registerEventListener(control, "keydown", (event: KeyboardEvent) => {
      if (event.key !== "Enter") return;
      if (control instanceof HTMLTextAreaElement && event.shiftKey) return;
      event.preventDefault();
      control.blur();
    });
  }

  get action() {
    return this.options.action;
  }

  refresh(node: SkeletonNode, disabledReason: string | undefined) {
    this.shownNode = node;
    this.disabledReason = disabledReason;
    if (!this.pending && document.activeElement !== this.control) {
      this.control.value = this.options.read(node);
    }
    this.updateState();
  }

  private updateState() {
    const { control, disabledReason } = this;
    const validationError = this.options.validate(control.value);
    control.disabled = disabledReason !== undefined || this.pending;
    control.toggleAttribute("data-invalid", validationError !== undefined);
    setDisabledReason(control, disabledReason ?? validationError);
  }

  private reset() {
    if (this.shownNode !== undefined) {
      this.control.value = this.options.read(this.shownNode);
    }
    this.updateState();
  }

  private commit() {
    if (this.pending) return;
    const { control, options } = this;
    const failure = this.disabledReason ?? options.validate(control.value);
    if (failure !== undefined) {
      StatusMessage.showTemporaryMessage(failure);
      this.reset();
      return;
    }
    void this.save(control.value);
  }

  private async save(text: string) {
    const { options } = this;
    try {
      const node = options.getNodeForEdit();
      if (options.isSaved(node, text)) return;
      this.pending = true;
      this.updateState();
      await options.commit(node, text);
    } catch (error) {
      showSpatialSkeletonActionError(options.action, error);
    } finally {
      this.pending = false;
      this.reset();
    }
  }
}

enum SkeletonNodeTypeChoice {
  ROOT = "root",
  VIRTUAL_END = "virtual-end",
  TRUE_END = "true-end",
}

class SkeletonNodeTypeControl extends RefCounted {
  readonly element = document.createElement("div");
  private readonly label = document.createElement("span");
  private readonly buttons: Record<SkeletonNodeTypeChoice, HTMLButtonElement>;
  private readonly choiceNames: Record<SkeletonNodeTypeChoice, string> = {
    [SkeletonNodeTypeChoice.ROOT]: "root",
    [SkeletonNodeTypeChoice.VIRTUAL_END]: "virtual end",
    [SkeletonNodeTypeChoice.TRUE_END]: "true end",
  };

  constructor(
    private readonly options: {
      readonly reroot: () => void;
      readonly setTrueEnd: (trueEnd: boolean) => void;
    },
  ) {
    super();
    const { element } = this;
    element.classList.add("neuroglancer-selection-details-skeleton-node-type");
    this.label.classList.add(
      "neuroglancer-selection-details-skeleton-node-type-label",
    );
    const makeButton = (
      choice: SkeletonNodeTypeChoice,
      text: string,
      svg: string,
      choose: () => void,
    ) => {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.choice = choice;
      button.classList.add(
        "neuroglancer-selection-details-skeleton-node-type-choice",
      );
      const textElement = document.createElement("span");
      textElement.textContent = text;
      button.append(makeIcon({ svg, clickable: false }), textElement);
      this.registerEventListener(button, "click", () => {
        if (button.disabled || button.hasAttribute("data-checked")) return;
        choose();
      });
      return button;
    };
    this.buttons = {
      [SkeletonNodeTypeChoice.ROOT]: makeButton(
        SkeletonNodeTypeChoice.ROOT,
        "Root",
        getSkeletonNodeTypeIcon(SkeletonDisplayNodeType.ROOT, false),
        () => this.options.reroot(),
      ),
      [SkeletonNodeTypeChoice.VIRTUAL_END]: makeButton(
        SkeletonNodeTypeChoice.VIRTUAL_END,
        "Virtual end",
        getSkeletonNodeTypeIcon(SkeletonDisplayNodeType.LEAF, false),
        () => this.options.setTrueEnd(false),
      ),
      [SkeletonNodeTypeChoice.TRUE_END]: makeButton(
        SkeletonNodeTypeChoice.TRUE_END,
        "True end",
        getSkeletonNodeTypeIcon(SkeletonDisplayNodeType.LEAF, true),
        () => this.options.setTrueEnd(true),
      ),
    };
  }

  update(
    node: {
      readonly nodeType: SkeletonDisplayNodeType;
      readonly nodeIsTrueEnd: boolean;
      readonly isLeaf: boolean;
    },
    disabledReasons: {
      readonly reroot: string | undefined;
      readonly trueEnd: string | undefined;
    },
  ): void {
    const { buttons, label } = this;
    const isRoot = node.nodeType === SkeletonDisplayNodeType.ROOT;
    const offersEndType = node.isLeaf || node.nodeIsTrueEnd;
    const setChoice = (
      choice: SkeletonNodeTypeChoice,
      checked: boolean,
      disabledReason: string | undefined,
    ) => {
      const button = buttons[choice];
      button.toggleAttribute("data-checked", checked);
      button.disabled = checked || disabledReason !== undefined;
      const choiceName = this.choiceNames[choice];
      if (checked) {
        button.title = `This node is a ${choiceName}`;
      } else {
        setDisabledReason(
          button,
          disabledReason,
          `Click to set this node as ${choiceName}`,
        );
      }
    };
    setChoice(SkeletonNodeTypeChoice.ROOT, isRoot, disabledReasons.reroot);
    setChoice(
      SkeletonNodeTypeChoice.VIRTUAL_END,
      offersEndType && !node.nodeIsTrueEnd,
      disabledReasons.trueEnd,
    );
    setChoice(
      SkeletonNodeTypeChoice.TRUE_END,
      node.nodeIsTrueEnd,
      disabledReasons.trueEnd,
    );
    const shown: HTMLElement[] = [];
    if (!isRoot && !offersEndType) {
      label.textContent = getSkeletonNodeTypeLabel(node.nodeType, {
        nodeIsTrueEnd: node.nodeIsTrueEnd,
        recordsTrueEndsAndDescriptions: true,
      });
      shown.push(label);
    }
    shown.push(buttons[SkeletonNodeTypeChoice.ROOT]);
    if (offersEndType) {
      shown.push(
        buttons[SkeletonNodeTypeChoice.VIRTUAL_END],
        buttons[SkeletonNodeTypeChoice.TRUE_END],
      );
    }
    showChildren(this.element, shown);
  }
}
