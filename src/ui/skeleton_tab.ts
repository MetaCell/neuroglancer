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
 * @file Shows the nodes of the selected skeleton in the Skeleton tab.
 */

import "#src/ui/skeleton_tab.css";
import svg_arrow_left from "ikonate/icons/arrow-left.svg?raw";
import svg_arrow_right from "ikonate/icons/arrow-right.svg?raw";
import svg_chevron_right from "ikonate/icons/chevron-right.svg?raw";
import svg_chevrons_left from "ikonate/icons/chevrons-left.svg?raw";
import svg_chevrons_right from "ikonate/icons/chevrons-right.svg?raw";
import svg_origin from "ikonate/icons/origin.svg?raw";
import svg_retweet from "ikonate/icons/retweet.svg?raw";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { getSegmentEquivalences } from "#src/segmentation_display_state/base.js";
import { getBaseObjectColor } from "#src/segmentation_display_state/frontend.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import { SkeletonNavigation } from "#src/skeleton/navigation.js";
import {
  getSkeletonNodeFilterDescription,
  getSkeletonNodeFilterLabel,
  getSkeletonNodeTypeLabel,
  isSkeletonNodeTrueEnd,
  type SkeletonNodeFilterType,
} from "#src/skeleton/node_attributes.js";
import { StatusMessage } from "#src/status.js";
import {
  registerNested,
  registerNestedSync,
  makeCachedDerivedWatchableValue,
} from "#src/trackable_value.js";
import { getSkeletonNodeTypeIcon } from "#src/ui/skeleton_node_icons.js";
import {
  buildSkeletonSegmentRows,
  buildSkeletonVirtualListItems,
  getSkeletonEmptyListText,
  type SegmentDisplayState,
  type SkeletonListItem,
  type SkeletonNodeRow,
} from "#src/ui/skeleton_tab_rows.js";
import type { ArraySpliceOp } from "#src/util/array.js";
import * as matrix from "#src/util/matrix.js";
import { formatScaleWithUnitAsString } from "#src/util/si_units.js";
import { Signal } from "#src/util/signal.js";
import { EnumSelectWidget } from "#src/widget/enum_widget.js";
import { makeIcon } from "#src/widget/icon.js";
import { Tab } from "#src/widget/tab_view.js";
import type { VirtualListSource } from "#src/widget/virtual_list.js";
import { VirtualList } from "#src/widget/virtual_list.js";

const MAX_SCROLL_RETRY_FRAMES = 6;
const SCROLL_CENTER_EPSILON = 2;

function makeElement(
  tagName: "div" | "span",
  className: string,
  textContent = "",
) {
  const element = document.createElement(tagName);
  element.className = className;
  element.textContent = textContent;
  return element;
}

function getListItemKey(item: SkeletonListItem) {
  switch (item.kind) {
    case "segment":
      return `segment:${item.segmentState.segmentId}`;
    case "node":
      return `node:${item.row.node.nodeId}`;
    case "empty":
      return `empty:${item.text}`;
  }
}

function getSegmentSelectionTitle(segmentId: bigint) {
  return (
    `segment ${segmentId}\n` +
    `Ctrl+right-click to pin selection\n` +
    `Ctrl+shift+right-click to unpin`
  );
}

function isFromLoopNeighbors(event: Event) {
  const { target } = event;
  return (
    target instanceof HTMLElement &&
    target.closest(".neuroglancer-skeleton-node-loop-neighbors") !== null
  );
}

interface NavigationButtonDefinition {
  readonly svg: string;
  readonly title: string;
  readonly navigation: SkeletonNavigation;
}

const NAVIGATION_BUTTONS: readonly NavigationButtonDefinition[] = [
  {
    svg: svg_origin,
    title: "Go to root",
    navigation: SkeletonNavigation.ROOT,
  },
  {
    svg: svg_chevrons_left,
    title: "Go up to the nearest branch point, or to the root",
    navigation: SkeletonNavigation.BRANCH_START,
  },
  {
    svg: svg_chevrons_right,
    title: "Go down to the next branch point or leaf",
    navigation: SkeletonNavigation.BRANCH_END,
  },
  {
    svg: svg_retweet,
    title: "Cycle through level nodes",
    navigation: SkeletonNavigation.NEXT_LEVEL_NODE,
  },
  {
    svg: svg_arrow_left,
    title: "Go to parent",
    navigation: SkeletonNavigation.PARENT,
  },
  {
    svg: svg_arrow_right,
    title: "Go to child",
    navigation: SkeletonNavigation.CHILD,
  },
  {
    svg: svg_chevron_right,
    title: "Go to nearest unfinished leaf node",
    navigation: SkeletonNavigation.NEAREST_OPEN_LEAF,
  },
];

function makeIconButton(svg: string, title: string, onClick: () => void) {
  const button = document.createElement("button");
  button.className = "neuroglancer-skeleton-icon-button";
  button.type = "button";
  button.title = title;
  button.setAttribute("aria-label", title);
  button.appendChild(makeIcon({ svg, title, clickable: false }));
  button.addEventListener("click", onClick);
  return button;
}

export class SkeletonTab extends Tab {
  private readonly queryInput = document.createElement("input");
  private readonly filterSelect: HTMLSelectElement;
  private readonly navigationButtons: readonly HTMLButtonElement[];
  private readonly nodeCounts = document.createElement("div");
  private readonly disconnectedBadge = document.createElement("div");
  private shownNodes: readonly SkeletonNode[] | undefined;
  private inspectionAllowed = false;
  private refreshWhenShown = false;
  private listItems: SkeletonListItem[] = [];
  private listIndexByNodeId: ReadonlyMap<bigint, number> = new Map();
  private hoveredListNodeId: bigint | undefined;
  private readonly listChanged = new Signal<
    (splices: ArraySpliceOp[]) => void
  >();
  private readonly listRenderChanged = new Signal();
  private readonly listSource: VirtualListSource = {
    length: 0,
    render: (index) => this.renderListItem(this.listItems[index]),
    changed: this.listChanged,
    renderChanged: this.listRenderChanged,
  };
  private readonly virtualList = this.registerDisposer(
    new VirtualList({ source: this.listSource }),
  );
  // Stays set until the list holds the selected node and has centered it.
  private scrollToSelectedPending = false;
  private scrollRetryHandle: number | undefined;
  private scrollRetriesRemaining = 0;
  private scrollRetryNodeId: bigint | undefined;

  constructor(public layer: SegmentationUserLayer) {
    super();
    this.filterSelect = this.makeFilterSelect();
    this.navigationButtons = this.makeNavigationButtons();
    this.buildElement();
    this.bindQueryInput();
    this.registerRefreshSignals();
    this.registerDisposer(() => this.cancelScrollRetry());
    this.updateInspectionAllowed();
    this.refresh();
  }

  private makeFilterSelect() {
    const { nodeFilter } = this.layer.displayState.skeletonBrowse;
    const { element } = this.registerDisposer(new EnumSelectWidget(nodeFilter));
    element.classList.add(
      "neuroglancer-layer-control-control",
      "neuroglancer-skeleton-filter-select",
    );
    element.setAttribute("aria-label", "Filter loaded nodes by node type");
    const titleLines = ["Filter loaded nodes by node type."];
    for (const option of element.options) {
      const filterType = nodeFilter.enumType[
        option.value.toUpperCase()
      ] as SkeletonNodeFilterType;
      const label = getSkeletonNodeFilterLabel(filterType);
      option.textContent = label;
      titleLines.push(
        `${label}: ${getSkeletonNodeFilterDescription(filterType)}`,
      );
    }
    element.title = titleLines.join("\n");
    return element;
  }

  private makeNavigationButtons() {
    return NAVIGATION_BUTTONS.map(({ svg, title, navigation }) =>
      makeIconButton(svg, title, () =>
        this.layer.skeletonNodeSelection.navigate(navigation),
      ),
    );
  }

  private buildElement() {
    const { queryInput, disconnectedBadge } = this;
    queryInput.type = "text";
    queryInput.placeholder = "Enter node ID or description";
    queryInput.className = "neuroglancer-skeleton-filter";

    const filterLabel = document.createElement("span");
    filterLabel.className = "neuroglancer-skeleton-filter-label";
    filterLabel.textContent = "Filter";
    const filterRow = document.createElement("label");
    filterRow.className = "neuroglancer-skeleton-filter-row";
    filterRow.append(filterLabel, this.filterSelect);

    const navigationTools = document.createElement("div");
    navigationTools.className = "neuroglancer-skeleton-nav-tools";
    navigationTools.append(...this.navigationButtons);
    const navigationBar = document.createElement("div");
    navigationBar.className = "neuroglancer-skeleton-navigation-bar";
    navigationBar.appendChild(navigationTools);

    this.nodeCounts.className = "neuroglancer-skeleton-summary";
    disconnectedBadge.className = "neuroglancer-skeleton-disconnected";
    disconnectedBadge.textContent = "Disconnected";
    disconnectedBadge.hidden = true;
    const summaryBar = document.createElement("div");
    summaryBar.className = "neuroglancer-skeleton-summary-bar";
    summaryBar.append(this.nodeCounts, disconnectedBadge);

    const listElement = this.virtualList.element;
    listElement.className = "neuroglancer-skeleton-tree";
    const nodesSection = document.createElement("div");
    nodesSection.className = "neuroglancer-skeleton-section";
    nodesSection.append(
      queryInput,
      filterRow,
      navigationBar,
      summaryBar,
      listElement,
    );
    this.element.classList.add("neuroglancer-skeleton-tab");
    this.element.appendChild(nodesSection);
  }

  private bindQueryInput() {
    const { queryInput } = this;
    const { nodeQuery } = this.layer.displayState.skeletonBrowse;
    queryInput.value = nodeQuery.value;
    queryInput.addEventListener("input", () => {
      nodeQuery.value = queryInput.value;
    });
    this.registerDisposer(
      nodeQuery.changed.add(() => {
        if (queryInput.value !== nodeQuery.value) {
          queryInput.value = nodeQuery.value;
        }
        this.refresh();
      }),
    );
  }

  private registerRefreshSignals() {
    const { layer } = this;
    const { root, chunkManager } = layer.manager;
    const { skeletonNodeSelection } = layer;
    const refresh = () => this.refresh();
    for (const changed of [
      layer.displayState.skeletonBrowse.nodeFilter.changed,
      skeletonNodeSelection.inspectedSegmentId.changed,
      root.coordinateSpace.changed,
      layer.localCoordinateSpace.changed,
    ]) {
      this.registerDisposer(changed.add(refresh));
    }
    this.registerDisposer(
      registerNested((context, colorGroupState) => {
        for (const { changed } of [
          colorGroupState.segmentColorHash,
          colorGroupState.segmentDefaultColor,
          colorGroupState.segmentStatedColors,
        ]) {
          context.registerDisposer(changed.add(refresh));
        }
      }, layer.displayState.segmentationColorGroupState),
    );
    this.registerDisposer(
      registerNestedSync((context, nodeAccess) => {
        if (nodeAccess === undefined) return;
        context.registerDisposer(
          nodeAccess.nodesChanged.add(() => this.handleNodesChanged()),
        );
      }, layer.skeletonNodeAccess),
    );
    this.registerDisposer(
      layer.layersChanged.add(() => {
        this.updateInspectionAllowed();
        this.refresh();
      }),
    );
    this.registerDisposer(
      chunkManager.layerChunkStatisticsUpdated.add(() => {
        if (this.updateInspectionAllowed()) this.refresh();
      }),
    );
    this.registerDisposer(
      root.selectionState.changed.add(() => {
        if (this.visible) this.updateSelection();
        if (this.updateInspectionAllowed()) this.refresh();
      }),
    );
    this.registerDisposer(
      skeletonNodeSelection.selected.changed.add(() => {
        this.scrollToSelectedPending = true;
        if (this.visible) this.updateSelection();
      }),
    );
    this.registerDisposer(
      this.visibility.changed.add(() => {
        if (!this.visible) return;
        if (this.refreshWhenShown) {
          this.refresh();
        } else {
          this.updateSelection();
        }
      }),
    );
  }

  private handleNodesChanged() {
    if (this.visible && this.getInspectedNodes() === this.shownNodes) return;
    this.refresh();
  }

  /** Returns whether it changed, which outdates the rows. */
  private updateInspectionAllowed(): boolean {
    const { layer } = this;
    const inspectionAllowed =
      layer.skeletonSourceConnection.getInspectionDisabledReason() ===
      undefined;
    this.queryInput.disabled = !inspectionAllowed;
    this.filterSelect.disabled = !inspectionAllowed;
    for (const button of this.navigationButtons) {
      button.disabled = !inspectionAllowed;
    }
    const changed = this.inspectionAllowed !== inspectionAllowed;
    this.inspectionAllowed = inspectionAllowed;
    return changed;
  }

  private getInspectedNodes() {
    const { skeletonNodeSelection, skeletonNodeAccess } = this.layer;
    const segmentId = skeletonNodeSelection.inspectedSegmentId.value;
    return segmentId === undefined
      ? undefined
      : skeletonNodeAccess.value?.getSegmentNodes(segmentId);
  }

  // Builds rows in proportion to the size of the skeleton.
  private refresh() {
    if (!this.visible) {
      this.refreshWhenShown = true;
      return;
    }
    this.refreshWhenShown = false;
    const { layer } = this;
    const inspectedSegmentId =
      layer.skeletonNodeSelection.inspectedSegmentId.value;
    this.shownNodes = this.getInspectedNodes();
    const activeSegmentId =
      this.shownNodes === undefined ? undefined : inspectedSegmentId;
    const filterText = layer.displayState.skeletonBrowse.nodeQuery.value
      .trim()
      .toLowerCase();
    const nodeFilterType = layer.displayState.skeletonBrowse.nodeFilter.value;
    const segmentState =
      activeSegmentId === undefined
        ? undefined
        : this.buildSegmentState(activeSegmentId, filterText, nodeFilterType);
    this.updateSummary(segmentState);
    this.updateList(
      segmentState,
      getSkeletonEmptyListText({
        activeSegmentId,
        selectedSegmentDetailsUnavailable:
          inspectedSegmentId !== undefined && activeSegmentId === undefined,
        segmentState,
        filterText,
        nodeFilterType,
        hasPickableNodes:
          layer.skeletonNodeAccess.value?.hasPickableNodes ?? false,
      }),
    );
  }

  private buildSegmentState(
    segmentId: bigint,
    filterText: string,
    nodeFilterType: SkeletonNodeFilterType,
  ): SegmentDisplayState | undefined {
    const graph =
      this.layer.skeletonNodeSelection.navigator.getGraph(segmentId);
    if (graph === undefined) return undefined;
    return {
      ...buildSkeletonSegmentRows(segmentId, graph, {
        filterText,
        nodeFilterType,
        getNodeDescription: (node) => node.description || undefined,
      }),
      segmentLabel: this.getSegmentLabel(segmentId),
    };
  }

  private getSegmentLabel(segmentId: bigint) {
    const groupState = this.layer.displayState.segmentationGroupState.value;
    return groupState.segmentPropertyMap.value?.getSegmentLabel(
      getSegmentEquivalences(groupState).get(segmentId),
    );
  }

  private updateSummary(segmentState: SegmentDisplayState | undefined) {
    const { nodeCounts, disconnectedBadge } = this;
    const connectedPartCount = segmentState?.connectedPartCount ?? 0;
    disconnectedBadge.hidden = connectedPartCount <= 1;
    disconnectedBadge.title = `This skeleton has ${connectedPartCount} separate parts.`;
    const branchCount = segmentState?.branchCount ?? 0;
    const nodeCount = segmentState?.displayedNodeCount ?? 0;
    nodeCounts.textContent = `${branchCount} branch${branchCount === 1 ? "" : "es"}, ${nodeCount} node${
      nodeCount === 1 ? "" : "s"
    }`;
    const parentsInferred =
      this.layer.skeletonNodeAccess.value?.parentsInferred ?? true;
    if (this.shownNodes !== undefined && !parentsInferred) {
      nodeCounts.title = "Using inspected full skeleton data.";
    } else {
      nodeCounts.removeAttribute("title");
    }
  }

  private updateList(
    segmentState: SegmentDisplayState | undefined,
    emptyText: string,
  ) {
    const { items, listIndexByNodeId } = buildSkeletonVirtualListItems(
      segmentState,
      emptyText,
    );
    this.listIndexByNodeId = listIndexByNodeId;
    const { header } = this.virtualList;
    if (segmentState !== undefined && segmentState.displayedNodeCount > 0) {
      header.replaceChildren(this.makeListHeader());
    } else {
      header.replaceChildren();
    }
    this.setListItems(items);
    this.updateSelection();
  }

  private updateSelection() {
    this.updateRowStates();
    if (this.scrollToSelectedPending) this.scrollToSelected();
  }

  private setListItems(items: SkeletonListItem[]) {
    const previousItems = this.listItems;
    const sameItems =
      previousItems.length === items.length &&
      previousItems.every(
        (item, index) => getListItemKey(item) === getListItemKey(items[index]),
      );
    this.listItems = items;
    this.listSource.length = items.length;
    if (sameItems) {
      this.listRenderChanged.dispatch();
      return;
    }
    this.listChanged.dispatch([
      {
        retainCount: 0,
        deleteCount: previousItems.length,
        insertCount: items.length,
      },
    ]);
  }

  // Node IDs repeat across the segments of some skeleton sources.
  private isSelectedNode(node: SkeletonNode) {
    const selected = this.layer.skeletonNodeSelection.selected.value;
    return (
      selected?.nodeId === node.nodeId &&
      (selected.segmentId === undefined ||
        selected.segmentId === node.segmentId)
    );
  }

  private applyRowState(entry: HTMLElement, node: SkeletonNode) {
    entry.dataset.selected = String(this.isSelectedNode(node));
    entry.dataset.listHovered = String(node.nodeId === this.hoveredListNodeId);
  }

  private updateRowStates() {
    this.virtualList.forEachRenderedItem((entry, index) => {
      const item = this.listItems[index];
      if (item?.kind === "node") this.applyRowState(entry, item.row.node);
    });
  }

  private setHoveredNode(nodeId: bigint | undefined) {
    if (this.hoveredListNodeId === nodeId) return;
    this.hoveredListNodeId = nodeId;
    this.updateRowStates();
  }

  private ensureInspectionAllowed() {
    const reason =
      this.layer.skeletonSourceConnection.getInspectionDisabledReason();
    if (reason === undefined) return true;
    StatusMessage.showTemporaryMessage(reason);
    return false;
  }

  private pinNode(node: SkeletonNode) {
    this.scrollToSelectedPending = true;
    this.layer.skeletonNodeSelection.select(node.nodeId, true, node);
    this.updateSelection();
  }

  private moveToAndPinNode(node: SkeletonNode) {
    this.pinNode(node);
    this.layer.skeletonNodeSelection.moveViewTo(node.position);
  }

  private renderListItem(item: SkeletonListItem) {
    switch (item.kind) {
      case "segment":
        return this.makeSegmentEntry(item.segmentState);
      case "node":
        return this.makeNodeEntry(item.row);
      case "empty":
        return makeElement("div", "neuroglancer-skeleton-summary", item.text);
    }
  }

  private makeListHeader() {
    const header = makeElement("div", "neuroglancer-skeleton-list-header");
    const coordinates = makeElement(
      "span",
      "neuroglancer-skeleton-list-header-cell neuroglancer-skeleton-coordinates-flex",
    );
    for (const label of this.getDimensionLabels()) {
      coordinates.appendChild(
        makeElement("span", "neuroglancer-skeleton-coord-dim", label),
      );
    }
    header.append(
      makeElement(
        "span",
        "neuroglancer-skeleton-list-header-spacer neuroglancer-skeleton-list-header-type",
      ),
      makeElement("span", "neuroglancer-skeleton-list-header-cell", "id"),
      coordinates,
    );
    return header;
  }

  private makeSegmentEntry(segmentState: SegmentDisplayState) {
    const { segmentId, segmentLabel, displayedNodeCount, totalNodeCount } =
      segmentState;
    const idCell = makeElement("span", "neuroglancer-skeleton-node-id");
    idCell.appendChild(this.makeSegmentChip(segmentId));
    const metaLine = makeElement(
      "div",
      "neuroglancer-skeleton-segment-meta-line",
    );
    metaLine.append(
      makeElement("span", "neuroglancer-skeleton-segment-name", segmentLabel),
      makeElement(
        "span",
        "neuroglancer-skeleton-node-ratio",
        `${displayedNodeCount}/${totalNodeCount}`,
      ),
    );
    const meta = makeElement(
      "div",
      "neuroglancer-skeleton-node-coordinate-cell neuroglancer-skeleton-segment-meta",
    );
    meta.appendChild(metaLine);
    const row = makeElement(
      "div",
      "neuroglancer-skeleton-tree-row neuroglancer-skeleton-segment-row",
    );
    row.append(
      makeElement(
        "span",
        "neuroglancer-skeleton-list-header-spacer neuroglancer-skeleton-list-header-type",
      ),
      idCell,
      meta,
    );
    const entry = makeElement(
      "div",
      "neuroglancer-skeleton-tree-entry neuroglancer-skeleton-segment-entry",
    );
    entry.appendChild(row);
    return entry;
  }

  private makeSegmentChip(segmentId: bigint) {
    const chip = makeElement(
      "span",
      "neuroglancer-skeleton-node-segment-chip",
      String(segmentId),
    );
    const color = getBaseObjectColor(
      this.layer.displayState,
      segmentId,
      new Float32Array(4),
    );
    const r = Math.round(color[0] * 255);
    const g = Math.round(color[1] * 255);
    const b = Math.round(color[2] * 255);
    const luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    chip.style.backgroundColor = `rgb(${r}, ${g}, ${b})`;
    chip.style.color = luminance > 0.6 ? "#101010" : "#f5f5f5";
    chip.title = getSegmentSelectionTitle(segmentId);
    this.bindSegmentSelection(chip, segmentId);
    return chip;
  }

  private bindSegmentSelection(element: HTMLElement, segmentId: bigint) {
    const hasSegmentSelectionModifiers = (event: MouseEvent) =>
      event.ctrlKey && !event.altKey;
    const selectSegment = (event: MouseEvent) => {
      this.layer.selectSegment(
        segmentId,
        event.shiftKey ? "force-unpin" : true,
      );
    };
    element.addEventListener("mousedown", (event) => {
      if (event.button !== 2 || !hasSegmentSelectionModifiers(event)) return;
      selectSegment(event);
      event.preventDefault();
      event.stopPropagation();
    });
    element.addEventListener("contextmenu", (event) => {
      if (!hasSegmentSelectionModifiers(event)) return;
      // The mousedown listener already handled button 2.
      if (event.button !== 2) selectSegment(event);
      event.preventDefault();
      event.stopPropagation();
    });
  }

  private makeNodeEntry(rowInfo: SkeletonNodeRow) {
    const { node, type } = rowInfo;
    const row = makeElement("div", "neuroglancer-skeleton-tree-row");
    row.dataset.nodeType = type;
    if (this.inspectionAllowed) {
      this.bindNodeRowActions(row, node);
    } else {
      row.setAttribute("aria-disabled", "true");
    }
    const nodeIsTrueEnd = isSkeletonNodeTrueEnd(node);
    const typeTitle = getSkeletonNodeTypeLabel(type, nodeIsTrueEnd);
    const typeIcon = makeElement("span", "neuroglancer-skeleton-node-type");
    typeIcon.title = typeTitle;
    typeIcon.appendChild(
      makeIcon({
        svg: getSkeletonNodeTypeIcon(type, nodeIsTrueEnd),
        title: typeTitle,
        clickable: false,
      }),
    );
    row.append(
      typeIcon,
      makeElement("span", "neuroglancer-skeleton-node-id", String(node.nodeId)),
      this.makeNodeDetailsCell(rowInfo),
    );

    const entry = makeElement("div", "neuroglancer-skeleton-tree-entry");
    this.applyRowState(entry, node);
    entry.addEventListener("mouseenter", () =>
      this.setHoveredNode(node.nodeId),
    );
    entry.addEventListener("mouseleave", () => this.setHoveredNode(undefined));
    entry.appendChild(row);
    return entry;
  }

  private bindNodeRowActions(row: HTMLElement, node: SkeletonNode) {
    row.tabIndex = 0;
    row.setAttribute("role", "button");
    row.title =
      "Click to move to node and pin selection. Right-click to move to node. Ctrl+right-click to pin selection without moving.";
    row.addEventListener("click", (event) => {
      if (isFromLoopNeighbors(event) || !this.ensureInspectionAllowed()) return;
      this.moveToAndPinNode(node);
    });
    row.addEventListener("contextmenu", (event) => {
      if (isFromLoopNeighbors(event)) return;
      event.preventDefault();
      if (!this.ensureInspectionAllowed()) return;
      if (event.ctrlKey) {
        this.pinNode(node);
      } else {
        this.layer.skeletonNodeSelection.moveViewTo(node.position);
      }
    });
    row.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      if (isFromLoopNeighbors(event)) return;
      event.preventDefault();
      if (!this.ensureInspectionAllowed()) return;
      this.moveToAndPinNode(node);
    });
  }

  private makeNodeDetailsCell({ node, loopNeighbors }: SkeletonNodeRow) {
    const cell = makeElement(
      "div",
      "neuroglancer-skeleton-node-coordinate-cell",
    );
    const coordinates = makeElement(
      "div",
      "neuroglancer-skeleton-node-coordinates neuroglancer-skeleton-coordinates-flex",
    );
    for (const coordinate of this.formatCoordinates(node.position)) {
      coordinates.appendChild(
        makeElement("span", "neuroglancer-skeleton-coord-dim", coordinate),
      );
    }
    cell.appendChild(coordinates);
    if (node.description) {
      cell.appendChild(
        makeElement(
          "div",
          "neuroglancer-skeleton-node-description",
          node.description,
        ),
      );
    }
    if (loopNeighbors.length > 0) {
      cell.appendChild(this.makeLoopNeighborLine(loopNeighbors));
    }
    return cell;
  }

  private makeLoopNeighborLine(loopNeighbors: readonly SkeletonNode[]) {
    const line = makeElement(
      "div",
      "neuroglancer-skeleton-node-loop-neighbors",
      "Loop:",
    );
    for (const neighbor of loopNeighbors) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = String(neighbor.nodeId);
      button.title = `Go to node ${neighbor.nodeId} across a loop edge, which parent and child navigation does not follow.`;
      button.disabled = !this.inspectionAllowed;
      button.addEventListener("click", () => {
        if (this.ensureInspectionAllowed()) this.moveToAndPinNode(neighbor);
      });
      line.appendChild(button);
    }
    return line;
  }

  private getTransform() {
    const transform =
      this.layer.skeletonNodeAccess.value?.displayState.transform.value;
    return transform !== undefined && transform.error === undefined
      ? transform
      : undefined;
  }

  private getDimensionLabels(): readonly string[] {
    const transform = this.getTransform();
    if (transform === undefined) return ["x", "y", "z"];
    const { globalToRenderLayerDimensions, localToRenderLayerDimensions } =
      transform;
    const globalSpace = this.layer.manager.root.coordinateSpace.value;
    const localSpace = this.layer.localCoordinateSpace.value;
    return transform.layerDimensionNames.map((name, renderDimension) => {
      const globalDimension =
        globalToRenderLayerDimensions.indexOf(renderDimension);
      const [space, dimension] =
        globalDimension !== -1
          ? [globalSpace, globalDimension]
          : [localSpace, localToRenderLayerDimensions.indexOf(renderDimension)];
      if (dimension === -1) return name;
      const scale = formatScaleWithUnitAsString(
        space.scales[dimension],
        space.units[dimension],
        { precision: 2 },
      );
      return `${name} (${scale})`;
    });
  }

  private formatCoordinates(position: ArrayLike<number>): readonly string[] {
    const transform = this.getTransform();
    if (transform === undefined) {
      return [0, 1, 2].map((dimension) =>
        String(Math.round(position[dimension])),
      );
    }
    const { rank } = transform;
    const modelPosition = new Float32Array(rank);
    for (
      let dimension = 0;
      dimension < Math.min(position.length, rank);
      ++dimension
    ) {
      modelPosition[dimension] = position[dimension];
    }
    const layerPosition = new Float32Array(rank);
    matrix.transformPoint(
      layerPosition,
      transform.modelToRenderLayerTransform,
      rank + 1,
      modelPosition,
      rank,
    );
    return Array.from(layerPosition, (coordinate) =>
      String(Math.round(coordinate)),
    );
  }

  // The area below the sticky header in which rows are visible.
  private getRowViewport() {
    const listRect = this.virtualList.element.getBoundingClientRect();
    const top = listRect.top + this.virtualList.header.offsetHeight;
    return { top, bottom: listRect.bottom, height: listRect.bottom - top };
  }

  // Rows taller than the viewport align their top with the header.
  private getCenteringAnchorClientOffset(rowHeight: number) {
    return (
      this.virtualList.header.offsetHeight +
      Math.max(0, (this.getRowViewport().height - rowHeight) / 2)
    );
  }

  // Rows taller than the viewport count as centered once their top reaches the header.
  private isRowCentered(row: HTMLElement) {
    const viewport = this.getRowViewport();
    const rowRect = row.getBoundingClientRect();
    if (rowRect.height >= viewport.height) {
      return Math.abs(rowRect.top - viewport.top) <= SCROLL_CENTER_EPSILON;
    }
    const rowCenter = rowRect.top + rowRect.height / 2;
    const viewportCenter = viewport.top + viewport.height / 2;
    return Math.abs(rowCenter - viewportCenter) <= SCROLL_CENTER_EPSILON;
  }

  private cancelScrollRetry() {
    if (this.scrollRetryHandle === undefined) return;
    cancelAnimationFrame(this.scrollRetryHandle);
    this.scrollRetryHandle = undefined;
  }

  private scrollToSelected() {
    const selectedNodeId =
      this.layer.skeletonNodeSelection.selected.value?.nodeId;
    if (selectedNodeId === undefined) {
      this.scrollToSelectedPending = false;
      this.cancelScrollRetry();
      return;
    }
    // A loop already converging on this node keeps its retry budget.
    if (
      this.scrollRetryHandle !== undefined &&
      this.scrollRetryNodeId === selectedNodeId
    ) {
      return;
    }
    this.cancelScrollRetry();
    this.scrollRetryNodeId = selectedNodeId;
    this.scrollRetriesRemaining = MAX_SCROLL_RETRY_FRAMES;
    this.attemptScrollToSelected();
  }

  // Centering keeps the row clear of overlays anchored to the bottom of the list.
  // The virtual list renders a frame later from estimated row sizes, so the scroll is corrected over several frames.
  private attemptScrollToSelected() {
    this.scrollRetryHandle = undefined;
    const selectedNodeId =
      this.layer.skeletonNodeSelection.selected.value?.nodeId;
    if (selectedNodeId === undefined) {
      this.scrollToSelectedPending = false;
      return;
    }
    // A newer selection superseded this loop.
    if (selectedNodeId !== this.scrollRetryNodeId) return;

    const index = this.listIndexByNodeId.get(selectedNodeId);
    // The next list update retries without spending the retry budget.
    if (index === undefined) return;

    const row = this.virtualList.getItemElement(index);
    if (row !== undefined && this.isRowCentered(row)) {
      this.scrollToSelectedPending = false;
      return;
    }
    if (this.scrollRetriesRemaining <= 0) {
      // A row near a list edge cannot be centered.
      this.scrollToSelectedPending = false;
      return;
    }
    --this.scrollRetriesRemaining;

    const { state } = this.virtualList;
    state.anchorIndex = index;
    // A row that is not rendered yet is measured and corrected on the next frame.
    state.anchorClientOffset = this.getCenteringAnchorClientOffset(
      row?.getBoundingClientRect().height ?? 0,
    );
    // The virtual list's frame runs before the one below, so the next attempt measures the rendered row.
    this.listRenderChanged.dispatch();
    this.scrollRetryHandle = requestAnimationFrame(() =>
      this.attemptScrollToSelected(),
    );
  }
}

export function registerSkeletonTabs(layer: SegmentationUserLayer) {
  layer.tabs.add("skeleton", {
    label: "Skeleton",
    order: -45,
    getter: () => new SkeletonTab(layer),
    hidden: layer.registerDisposer(
      makeCachedDerivedWatchableValue(
        (nodeAccess) => nodeAccess === undefined,
        [layer.skeletonNodeAccess],
      ),
    ),
  });
}
