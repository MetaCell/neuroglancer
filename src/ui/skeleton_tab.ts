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
 * @file Shows the nodes of the hovered or selected skeleton in the Skeleton tab.
 */

import "#src/ui/skeleton_tab.css";
import svg_arrow_left from "ikonate/icons/arrow-left.svg?raw";
import svg_arrow_right from "ikonate/icons/arrow-right.svg?raw";
import svg_chevron_right from "ikonate/icons/chevron-right.svg?raw";
import svg_chevrons_left from "ikonate/icons/chevrons-left.svg?raw";
import svg_chevrons_right from "ikonate/icons/chevrons-right.svg?raw";
import svg_origin from "ikonate/icons/origin.svg?raw";
import svg_redo from "ikonate/icons/redo.svg?raw";
import svg_retweet from "ikonate/icons/retweet.svg?raw";
import svg_undo from "ikonate/icons/undo.svg?raw";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import {
  SKELETON_EDIT_TOOL_ID,
  SKELETON_FIND_PATH_TOOL_ID,
} from "#src/layer/segmentation/json_keys.js";
import { getSegmentIdFromLayerSelectionValue } from "#src/layer/segmentation/skeleton_node_selection.js";
import {
  getSegmentEquivalences,
  getVisibleSegments,
} from "#src/segmentation_display_state/base.js";
import { getBaseObjectColor } from "#src/segmentation_display_state/frontend.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import {
  runSpatialSkeletonHistoryCommand,
  SPATIAL_SKELETON_UNDO_HISTORY_FULL_MESSAGE,
} from "#src/skeleton/edit/submit_edits.js";
import { DEFAULT_SPATIAL_SKELETON_EDIT_ACTIONS } from "#src/skeleton/edit_queue/edit_commands.js";
import { SkeletonNavigation } from "#src/skeleton/navigation.js";
import {
  getSkeletonNodeFilterLabel,
  getSkeletonNodeTypeLabel,
  isSkeletonNodeFilterForTrueEndsAndDescriptions,
  isSkeletonNodeTrueEnd,
  SkeletonNodeFilterType,
} from "#src/skeleton/node_attributes.js";
import { PROVISIONAL_SEGMENT_COLOR } from "#src/skeleton/provisional_segment_color.js";
import { StatusMessage } from "#src/status.js";
import {
  registerNested,
  registerNestedSync,
  makeCachedDerivedWatchableValue,
  observeWatchable,
} from "#src/trackable_value.js";
import { registerSpatialSkeletonEditQueueTab } from "#src/ui/skeleton_edit_queue_tab.js";
import { SPATIAL_SKELETON_EDIT_TOOL_NAME } from "#src/ui/skeleton_edit_tool_shortcuts.js";
import { getSkeletonNodeTypeIcon } from "#src/ui/skeleton_node_icons.js";
import {
  buildSkeletonSegmentRows,
  buildSkeletonVirtualListItems,
  getSkeletonEmptyListText,
  type SegmentDisplayState,
  type SkeletonListItem,
  type SkeletonNodeRow,
} from "#src/ui/skeleton_tab_rows.js";
import { makeToolButton } from "#src/ui/tool.js";
import type { ArraySpliceOp } from "#src/util/array.js";
import { serializeColor } from "#src/util/color.js";
import * as matrix from "#src/util/matrix.js";
import { formatScaleWithUnitAsString } from "#src/util/si_units.js";
import { Signal } from "#src/util/signal.js";
import { EnumSelectWidget } from "#src/widget/enum_widget.js";
import { makeIcon } from "#src/widget/icon.js";
import { Tab } from "#src/widget/tab_view.js";
import type { VirtualListSource } from "#src/widget/virtual_list.js";
import { VirtualList } from "#src/widget/virtual_list.js";

export class SkeletonTab extends Tab {
  constructor(public layer: SegmentationUserLayer) {
    super();
    const { element } = this;
    element.classList.add("neuroglancer-skeleton-tab");

    const makeIconButton = (
      parent: HTMLElement,
      svg: string,
      title: string,
      onClick: () => void,
    ) => {
      const button = document.createElement("button");
      button.className = "neuroglancer-skeleton-icon-button";
      button.type = "button";
      button.title = title;
      button.setAttribute("aria-label", title);
      button.appendChild(makeIcon({ svg, title, clickable: false }));
      button.addEventListener("click", () => onClick());
      parent.appendChild(button);
      return button;
    };
    const editSession = layer.spatialSkeletonEditSession;
    const historyActions = document.createElement("div");
    historyActions.className = "neuroglancer-skeleton-toolbar-actions";
    const undoButton = makeIconButton(
      historyActions,
      svg_undo,
      "Undo",
      () =>
        void runSpatialSkeletonHistoryCommand(
          layer.skeletonSourceConnection,
          "undo",
        ),
    );
    const redoButton = makeIconButton(
      historyActions,
      svg_redo,
      "Redo",
      () =>
        void runSpatialSkeletonHistoryCommand(
          layer.skeletonSourceConnection,
          "redo",
        ),
    );
    const editModeButton = makeToolButton(this, layer.toolBinder, {
      toolJson: SKELETON_EDIT_TOOL_ID,
      label: "Edit",
      title: `Toggle ${SPATIAL_SKELETON_EDIT_TOOL_NAME}`,
    });
    const findPathButton = makeToolButton(this, layer.toolBinder, {
      toolJson: SKELETON_FIND_PATH_TOOL_ID,
      label: "Find Path",
      title: "Highlight the path between two skeleton nodes",
    });
    const navTools = document.createElement("div");
    navTools.className = "neuroglancer-skeleton-nav-tools";

    const nodesSection = document.createElement("div");
    nodesSection.className = "neuroglancer-skeleton-section";
    const filterInput = document.createElement("input");
    filterInput.type = "text";
    filterInput.placeholder = "Enter node ID or description";
    filterInput.className = "neuroglancer-skeleton-filter";
    const nodeQuery = layer.displayState.skeletonBrowse.nodeQuery;
    const nodeFilterTypeModel = layer.displayState.skeletonBrowse.nodeFilter;
    filterInput.value = nodeQuery.value;
    const nodeFilterTypeWidget = this.registerDisposer(
      new EnumSelectWidget(nodeFilterTypeModel),
    );
    nodeFilterTypeWidget.element.classList.add(
      "neuroglancer-layer-control-control",
      "neuroglancer-skeleton-filter-select",
    );
    nodeFilterTypeWidget.element.title = "Filter loaded nodes by node type";
    nodeFilterTypeWidget.element.setAttribute(
      "aria-label",
      nodeFilterTypeWidget.element.title,
    );
    const trueEndAndDescriptionFilterOptions: HTMLOptionElement[] = [];
    for (const option of nodeFilterTypeWidget.element.options) {
      const filterType = nodeFilterTypeModel.enumType[
        option.value.toUpperCase()
      ] as SkeletonNodeFilterType;
      option.textContent = getSkeletonNodeFilterLabel(filterType);
      if (isSkeletonNodeFilterForTrueEndsAndDescriptions(filterType)) {
        trueEndAndDescriptionFilterOptions.push(option);
      }
    }
    const recordsTrueEndsAndDescriptions = () =>
      layer.skeletonNodeAccess.value?.recordsTrueEndsAndDescriptions ?? false;
    // Keeps a saved true end or description filter, so that it applies once a source that records them loads.
    const getNodeFilterType = () => {
      const filterType = nodeFilterTypeModel.value;
      return isSkeletonNodeFilterForTrueEndsAndDescriptions(filterType) &&
        !recordsTrueEndsAndDescriptions()
        ? SkeletonNodeFilterType.DEFAULT
        : filterType;
    };
    const updateFilterOptions = () => {
      const hidden = !recordsTrueEndsAndDescriptions();
      for (const option of trueEndAndDescriptionFilterOptions) {
        option.hidden = hidden;
      }
    };
    updateFilterOptions();
    const nodeFilterTypeRow = document.createElement("label");
    nodeFilterTypeRow.className = "neuroglancer-skeleton-filter-row";
    const nodeFilterTypeLabel = document.createElement("span");
    nodeFilterTypeLabel.className = "neuroglancer-skeleton-filter-label";
    nodeFilterTypeLabel.textContent = "Filter";
    nodeFilterTypeRow.appendChild(nodeFilterTypeLabel);
    nodeFilterTypeRow.appendChild(nodeFilterTypeWidget.element);
    nodeFilterTypeRow.appendChild(editModeButton);
    nodeFilterTypeRow.appendChild(findPathButton);
    const nodesNavigationBar = document.createElement("div");
    nodesNavigationBar.className = "neuroglancer-skeleton-navigation-bar";
    const nodesSummaryBar = document.createElement("div");
    nodesSummaryBar.className = "neuroglancer-skeleton-summary-bar";
    const nodesSummary = document.createElement("div");
    nodesSummary.className = "neuroglancer-skeleton-summary";
    const disconnectedBadge = document.createElement("div");
    disconnectedBadge.className = "neuroglancer-skeleton-disconnected";
    disconnectedBadge.textContent = "Disconnected";
    disconnectedBadge.hidden = true;
    let virtualItems: SkeletonListItem[] = [];
    let renderVirtualListItem = (
      _item: SkeletonListItem | undefined,
    ): HTMLElement => document.createElement("div");
    const virtualListChanged = new Signal<(splices: ArraySpliceOp[]) => void>();
    const virtualListRenderChanged = new Signal();
    const virtualListSource: VirtualListSource = {
      length: 0,
      render: (index) => renderVirtualListItem(virtualItems[index]),
      changed: virtualListChanged,
      renderChanged: virtualListRenderChanged,
    };
    const nodesList = this.registerDisposer(
      new VirtualList({ source: virtualListSource }),
    );
    nodesList.element.className = "neuroglancer-skeleton-tree";
    nodesSection.appendChild(filterInput);
    nodesSection.appendChild(nodeFilterTypeRow);
    nodesNavigationBar.appendChild(navTools);
    nodesNavigationBar.appendChild(historyActions);
    nodesSection.appendChild(nodesNavigationBar);
    nodesSummaryBar.appendChild(nodesSummary);
    nodesSummaryBar.appendChild(disconnectedBadge);
    nodesSection.appendChild(nodesSummaryBar);
    nodesSection.appendChild(nodesList.element);
    element.appendChild(nodesSection);

    let activeSegmentId: bigint | undefined;
    let selectedSegmentDetailsUnavailable = false;
    let nodesBySegment = new Map<bigint, readonly SkeletonNode[]>();
    let inspectionAllowed = false;
    let pendingScrollToSelectedNode = false;
    const MAX_SCROLL_RETRY_FRAMES = 6;
    const SCROLL_CENTER_EPSILON = 2;
    let scrollRetryHandle: number | undefined;
    let scrollRetriesRemaining = 0;
    let scrollRetryNodeId: bigint | undefined;
    let loadedNodeSummarySuffix = "";
    let hoveredViewerNodeId: bigint | undefined;
    let hoveredListNodeId: bigint | undefined;
    const listIndexByNodeId = new Map<bigint, number>();
    const skeletonState = layer.skeletonStore;
    const segmentColorScratch = new Float32Array(4);

    const getSkeletonTransform = () => {
      const transform =
        layer.skeletonNodeAccess.value?.displayState.transform.value;
      return transform !== undefined && transform.error === undefined
        ? transform
        : undefined;
    };

    const getCoordinateDimensionHeaders = (): string[] => {
      const transform = getSkeletonTransform();
      if (transform === undefined) return ["x", "y", "z"];
      const globalCoordSpace = layer.manager.root.coordinateSpace.value;
      const localCoordSpace = layer.localCoordinateSpace.value;
      return transform.layerDimensionNames.map((name, renderDim) => {
        for (
          let g = 0;
          g < transform.globalToRenderLayerDimensions.length;
          g++
        ) {
          if (transform.globalToRenderLayerDimensions[g] === renderDim) {
            return `${name} (${formatScaleWithUnitAsString(globalCoordSpace.scales[g], globalCoordSpace.units[g], { precision: 2 })})`;
          }
        }
        for (
          let l = 0;
          l < transform.localToRenderLayerDimensions.length;
          l++
        ) {
          if (transform.localToRenderLayerDimensions[l] === renderDim) {
            return `${name} (${formatScaleWithUnitAsString(localCoordSpace.scales[l], localCoordSpace.units[l], { precision: 2 })})`;
          }
        }
        return name;
      });
    };

    const formatNodeCoordinates = (position: ArrayLike<number>): string[] => {
      const transform = getSkeletonTransform();
      if (transform !== undefined) {
        const { rank } = transform;
        const modelPos = new Float32Array(rank);
        for (let i = 0; i < Math.min(position.length, rank); i++) {
          modelPos[i] = Number(position[i]);
        }
        const layerPos = new Float32Array(rank);
        matrix.transformPoint(
          layerPos,
          transform.modelToRenderLayerTransform,
          rank + 1,
          modelPos,
          rank,
        );
        return Array.from({ length: rank }, (_, i) =>
          String(Math.round(layerPos[i])),
        );
      }
      return [0, 1, 2].map((i) => String(Math.round(Number(position[i]))));
    };

    const getFilterText = () => nodeQuery.value.trim().toLowerCase();

    const ensureInspectionAllowed = () => {
      const reason =
        layer.skeletonSourceConnection.getInspectionDisabledReason();
      if (reason !== undefined) {
        StatusMessage.showTemporaryMessage(reason);
        return false;
      }
      return true;
    };

    const selectNode = (
      node: SkeletonNode | undefined,
      options: {
        moveView?: boolean;
        pin?: boolean;
      } = {},
    ) => {
      if (node === undefined) return;
      const moveView = options.moveView ?? false;
      const pin = options.pin ?? false;
      pendingScrollToSelectedNode = true;
      layer.skeletonNodeSelection.select(node.nodeId, pin, {
        segmentId: node.segmentId,
        position: node.position,
      });
      if (moveView) {
        moveViewToNodePosition(node.position);
      }
      applyRowInteractionState({ scrollSelectedIntoView: true });
    };

    const moveViewToNodePosition = (position: ArrayLike<number>) => {
      layer.skeletonNodeSelection.moveViewTo(position);
    };

    const getSegmentChipColors = (segmentId: bigint) => {
      const color = getBaseObjectColor(
        layer.displayState,
        segmentId,
        segmentColorScratch,
      );
      const r = Math.round(color[0] * 255);
      const g = Math.round(color[1] * 255);
      const b = Math.round(color[2] * 255);
      const luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
      return {
        background: `rgb(${r}, ${g}, ${b})`,
        foreground: luminance > 0.6 ? "#101010" : "#f5f5f5",
      };
    };

    const bindSegmentSelectionControls = (
      element: HTMLElement,
      segmentId: bigint,
    ) => {
      const hasSegmentSelectionModifiers = (event: MouseEvent) =>
        event.ctrlKey && !event.altKey;
      element.addEventListener("mousedown", (event: MouseEvent) => {
        if (event.button !== 2 || !hasSegmentSelectionModifiers(event)) {
          return;
        }
        layer.selectSegment(segmentId, event.shiftKey ? "force-unpin" : true);
        event.preventDefault();
        event.stopPropagation();
      });
      element.addEventListener("contextmenu", (event: MouseEvent) => {
        if (!hasSegmentSelectionModifiers(event)) return;
        if (event.button !== 2) {
          layer.selectSegment(segmentId, event.shiftKey ? "force-unpin" : true);
        }
        event.preventDefault();
        event.stopPropagation();
      });
    };

    const getSegmentSelectionTitle = (segmentId: bigint) =>
      `segment ${segmentId}\n` +
      `Ctrl+right-click to pin selection\n` +
      `Ctrl+shift+right-click to unpin`;

    const getNodeDescriptionText = (node: SkeletonNode) =>
      node.description?.length ? node.description : undefined;

    const getHoveredNodeIdFromViewer = () => {
      return layer.skeletonNodeSelection.hovered.value?.nodeId;
    };

    const getSelectedSegmentId = () => {
      const layerSelectionState =
        layer.manager.root.selectionState.value?.layers.find(
          (entry) => entry.layer === layer,
        )?.state;
      return getSegmentIdFromLayerSelectionValue(layerSelectionState);
    };

    const addVisibleSegmentIds = (segmentIds: Set<bigint>) => {
      const visibleSegments = getVisibleSegments(
        layer.displayState.segmentationGroupState.value,
      );
      for (const segmentId of visibleSegments.keys()) {
        if (segmentId !== 0n) {
          segmentIds.add(segmentId);
        }
      }
    };

    const cancelScrollRetry = () => {
      if (scrollRetryHandle !== undefined) {
        cancelAnimationFrame(scrollRetryHandle);
        scrollRetryHandle = undefined;
      }
    };

    // The area below the sticky header in which rows are visible.
    const getRowViewport = () => {
      const listRect = nodesList.element.getBoundingClientRect();
      const top = listRect.top + nodesList.header.offsetHeight;
      return { top, bottom: listRect.bottom, height: listRect.bottom - top };
    };

    // Rows taller than the viewport align their top with the header.
    const getCenteringAnchorClientOffset = (rowHeight: number) => {
      const headerHeight = nodesList.header.offsetHeight;
      const availableHeight = getRowViewport().height;
      return headerHeight + Math.max(0, (availableHeight - rowHeight) / 2);
    };

    // Rows taller than the viewport count as centered once their top reaches the header.
    const isRowCentered = (element: HTMLElement) => {
      const viewport = getRowViewport();
      const rowRect = element.getBoundingClientRect();
      if (rowRect.height >= viewport.height) {
        return Math.abs(rowRect.top - viewport.top) <= SCROLL_CENTER_EPSILON;
      }
      const rowCenter = rowRect.top + rowRect.height / 2;
      const viewportCenter = viewport.top + viewport.height / 2;
      return Math.abs(rowCenter - viewportCenter) <= SCROLL_CENTER_EPSILON;
    };

    // Centering keeps the row clear of overlays anchored to the bottom of the list.
    // The virtual list renders a frame later from estimated row sizes, so the scroll is corrected over several frames.
    const attemptScrollToSelectedNode = () => {
      scrollRetryHandle = undefined;
      const selectedNodeId = layer.skeletonNodeSelection.selected.value?.nodeId;
      if (selectedNodeId === undefined) {
        pendingScrollToSelectedNode = false;
        return;
      }
      // A newer selection superseded this loop.
      if (selectedNodeId !== scrollRetryNodeId) return;

      const index = listIndexByNodeId.get(selectedNodeId);
      if (index === undefined) {
        // The next list rebuild retries without spending the retry budget.
        return;
      }

      const renderedElement = nodesList.getItemElement(index);
      if (renderedElement !== undefined && isRowCentered(renderedElement)) {
        pendingScrollToSelectedNode = false;
        return;
      }
      if (scrollRetriesRemaining <= 0) {
        // A row near a list edge cannot be centered.
        pendingScrollToSelectedNode = false;
        return;
      }
      scrollRetriesRemaining--;

      nodesList.state.anchorIndex = index;
      if (renderedElement === undefined) {
        // The next frame measures the row's height and corrects the center.
        nodesList.state.anchorClientOffset = getCenteringAnchorClientOffset(0);
      } else {
        const rowRect = renderedElement.getBoundingClientRect();
        nodesList.state.anchorClientOffset = getCenteringAnchorClientOffset(
          rowRect.height,
        );
      }
      // The virtual list's frame runs before the one below, so the next attempt measures the rendered row.
      virtualListRenderChanged.dispatch();
      scrollRetryHandle = requestAnimationFrame(attemptScrollToSelectedNode);
    };

    const scrollSelectedNodeIntoView = () => {
      const selectedNodeId = layer.skeletonNodeSelection.selected.value?.nodeId;
      if (selectedNodeId === undefined) {
        pendingScrollToSelectedNode = false;
        cancelScrollRetry();
        return;
      }
      // A loop already converging on this node keeps its retry budget.
      if (
        scrollRetryHandle !== undefined &&
        scrollRetryNodeId === selectedNodeId
      ) {
        return;
      }
      cancelScrollRetry();
      scrollRetryNodeId = selectedNodeId;
      scrollRetriesRemaining = MAX_SCROLL_RETRY_FRAMES;
      attemptScrollToSelectedNode();
    };

    // Node IDs repeat across the segments of some skeleton sources.
    const isSelectedNode = (node: SkeletonNode) => {
      const selected = layer.skeletonNodeSelection.selected.value;
      return (
        selected?.nodeId === node.nodeId &&
        (selected.segmentId === undefined ||
          selected.segmentId === node.segmentId)
      );
    };

    const applyRowInteractionState = (
      options: { scrollSelectedIntoView?: boolean } = {},
    ) => {
      nodesList.forEachRenderedItem((entry, index) => {
        const item = virtualItems[index];
        if (item?.kind !== "node") return;
        const { nodeId } = item.row.node;
        const isSelected = isSelectedNode(item.row.node);
        const isHovered = nodeId === hoveredViewerNodeId;
        const isListHovered = nodeId === hoveredListNodeId;
        entry.dataset.selected = String(isSelected);
        entry.dataset.viewerHovered = String(isHovered);
        entry.dataset.listHovered = String(isListHovered);
      });
      if (options.scrollSelectedIntoView) {
        scrollSelectedNodeIntoView();
      }
    };

    const updateHoveredViewerNode = () => {
      const nextHoveredNodeId = getHoveredNodeIdFromViewer();
      if (hoveredViewerNodeId === nextHoveredNodeId) return;
      hoveredViewerNodeId = nextHoveredNodeId;
      applyRowInteractionState();
    };

    const updateHoveredListNode = (nextHoveredNodeId: bigint | undefined) => {
      if (hoveredListNodeId === nextHoveredNodeId) return;
      hoveredListNodeId = nextHoveredNodeId;
      applyRowInteractionState();
    };

    const goRootButton = makeIconButton(
      navTools,
      svg_origin,
      "Go to root",
      () => layer.skeletonNodeSelection.navigate(SkeletonNavigation.ROOT),
    );
    const goBranchStartButton = makeIconButton(
      navTools,
      svg_chevrons_left,
      "Go to start of branch",
      () =>
        layer.skeletonNodeSelection.navigate(SkeletonNavigation.BRANCH_START),
    );
    const goTreeEndButton = makeIconButton(
      navTools,
      svg_chevrons_right,
      "Go to end of branch",
      () => layer.skeletonNodeSelection.navigate(SkeletonNavigation.BRANCH_END),
    );
    const cycleBranchesButton = makeIconButton(
      navTools,
      svg_retweet,
      "Cycle through level nodes",
      () =>
        layer.skeletonNodeSelection.navigate(
          SkeletonNavigation.NEXT_LEVEL_NODE,
        ),
    );
    const goParentButton = makeIconButton(
      navTools,
      svg_arrow_left,
      "Go to parent",
      () => layer.skeletonNodeSelection.navigate(SkeletonNavigation.PARENT),
    );
    const goChildButton = makeIconButton(
      navTools,
      svg_arrow_right,
      "Go to child",
      () => layer.skeletonNodeSelection.navigate(SkeletonNavigation.CHILD),
    );
    const goUnfinishedBranchButton = makeIconButton(
      navTools,
      svg_chevron_right,
      "Go to nearest unfinished leaf node",
      () =>
        layer.skeletonNodeSelection.navigate(
          SkeletonNavigation.NEAREST_OPEN_LEAF,
        ),
    );
    const gatedControls = [
      goRootButton,
      goBranchStartButton,
      goTreeEndButton,
      cycleBranchesButton,
      goParentButton,
      goChildButton,
      goUnfinishedBranchButton,
    ];
    const getSegmentDisplayLabel = (segmentId: bigint) => {
      const segmentationGroupState =
        layer.displayState.segmentationGroupState.value;
      const segmentPropertyMap =
        segmentationGroupState.segmentPropertyMap.value;
      if (segmentPropertyMap === undefined) {
        return undefined;
      }
      const mappedSegmentId = getSegmentEquivalences(
        segmentationGroupState,
      ).get(segmentId);
      return segmentPropertyMap.getSegmentLabel(mappedSegmentId);
    };

    const buildSegmentDisplayState = (): SegmentDisplayState | undefined => {
      const segmentId = activeSegmentId;
      if (segmentId === undefined) return undefined;
      const graph = layer.skeletonNodeSelection.navigator.getGraph(segmentId);
      const segmentRows =
        graph === undefined
          ? {
              segmentId,
              totalNodeCount: 0,
              matchedNodeCount: 0,
              displayedNodeCount: 0,
              branchCount: 0,
              connectedPartCount: 0,
              rows: [],
            }
          : buildSkeletonSegmentRows(segmentId, graph, {
              filterText: getFilterText(),
              nodeFilterType: getNodeFilterType(),
              getNodeDescription: getNodeDescriptionText,
            });
      return {
        ...segmentRows,
        segmentLabel: getSegmentDisplayLabel(segmentId),
      };
    };

    const makeListHeader = () => {
      const listHeader = document.createElement("div");
      listHeader.className = "neuroglancer-skeleton-list-header";
      const headerTypeSpacer = document.createElement("span");
      headerTypeSpacer.className =
        "neuroglancer-skeleton-list-header-spacer neuroglancer-skeleton-list-header-type";
      const headerId = document.createElement("span");
      headerId.className = "neuroglancer-skeleton-list-header-cell";
      headerId.textContent = "id";
      const headerCoordinates = document.createElement("span");
      headerCoordinates.className =
        "neuroglancer-skeleton-list-header-cell neuroglancer-skeleton-coordinates-flex";
      for (const dimLabel of getCoordinateDimensionHeaders()) {
        const dimSpan = document.createElement("span");
        dimSpan.className = "neuroglancer-skeleton-coord-dim";
        dimSpan.textContent = dimLabel;
        headerCoordinates.appendChild(dimSpan);
      }
      listHeader.appendChild(headerTypeSpacer);
      listHeader.appendChild(headerId);
      listHeader.appendChild(headerCoordinates);
      return listHeader;
    };

    const updateListHeader = (show: boolean) => {
      nodesList.header.textContent = "";
      if (show) {
        nodesList.header.appendChild(makeListHeader());
      }
    };

    const makeSegmentEntry = (segmentState: SegmentDisplayState) => {
      const segmentEntry = document.createElement("div");
      segmentEntry.className =
        "neuroglancer-skeleton-tree-entry neuroglancer-skeleton-segment-entry";
      const segmentRow = document.createElement("div");
      segmentRow.className =
        "neuroglancer-skeleton-tree-row neuroglancer-skeleton-segment-row";
      const segmentTypeSpacer = document.createElement("span");
      segmentTypeSpacer.className =
        "neuroglancer-skeleton-list-header-spacer neuroglancer-skeleton-list-header-type";
      const segmentIdCell = document.createElement("span");
      segmentIdCell.className = "neuroglancer-skeleton-node-id";
      const segmentChip = document.createElement("span");
      segmentChip.className = "neuroglancer-skeleton-node-segment-chip";
      const provisional =
        layer.spatialSkeletonEditSession.display.provisionalSegmentIds.has(
          segmentState.segmentId,
        );
      const segmentChipColors = provisional
        ? {
            background: serializeColor(PROVISIONAL_SEGMENT_COLOR),
            foreground: "#ffffff",
          }
        : getSegmentChipColors(segmentState.segmentId);
      segmentChip.textContent = provisional
        ? "Preview"
        : String(segmentState.segmentId);
      segmentChip.style.backgroundColor = segmentChipColors.background;
      segmentChip.style.color = segmentChipColors.foreground;
      segmentChip.title = provisional
        ? "Preview skeleton. Red means the skeleton source has not yet confirmed its permanent skeleton ID."
        : getSegmentSelectionTitle(segmentState.segmentId);
      bindSegmentSelectionControls(segmentChip, segmentState.segmentId);
      segmentIdCell.appendChild(segmentChip);
      const segmentMeta = document.createElement("div");
      segmentMeta.className =
        "neuroglancer-skeleton-node-coordinate-cell neuroglancer-skeleton-segment-meta";
      const segmentMetaLine = document.createElement("div");
      segmentMetaLine.className = "neuroglancer-skeleton-segment-meta-line";
      const segmentName = document.createElement("span");
      segmentName.className = "neuroglancer-skeleton-segment-name";
      segmentName.textContent = segmentState.segmentLabel ?? "";
      const segmentRatio = document.createElement("span");
      segmentRatio.className = "neuroglancer-skeleton-node-ratio";
      segmentRatio.textContent = `${segmentState.displayedNodeCount}/${segmentState.totalNodeCount}`;
      segmentMetaLine.appendChild(segmentName);
      segmentMetaLine.appendChild(segmentRatio);
      segmentMeta.appendChild(segmentMetaLine);
      segmentRow.appendChild(segmentTypeSpacer);
      segmentRow.appendChild(segmentIdCell);
      segmentRow.appendChild(segmentMeta);
      segmentEntry.appendChild(segmentRow);
      return segmentEntry;
    };

    const makeLoopNeighborLine = (
      loopNeighbors: readonly SkeletonNode[],
    ): HTMLElement => {
      const line = document.createElement("div");
      line.className = "neuroglancer-skeleton-node-loop-neighbors";
      line.textContent = "Loop:";
      for (const neighbor of loopNeighbors) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = String(neighbor.nodeId);
        button.title = `Go to node ${neighbor.nodeId} across a loop edge, which parent and child navigation does not follow.`;
        button.disabled = !inspectionAllowed;
        button.addEventListener("click", () => {
          if (!ensureInspectionAllowed()) return;
          selectNode(neighbor, { moveView: true, pin: true });
        });
        line.appendChild(button);
      }
      return line;
    };

    const makeNodeEntry = (rowInfo: SkeletonNodeRow) => {
      const { node, type } = rowInfo;
      const entry = document.createElement("div");
      entry.className = "neuroglancer-skeleton-tree-entry";
      entry.dataset.selected = String(isSelectedNode(node));
      entry.dataset.viewerHovered = String(node.nodeId === hoveredViewerNodeId);
      entry.dataset.listHovered = String(node.nodeId === hoveredListNodeId);
      entry.addEventListener("mouseenter", () => {
        updateHoveredListNode(node.nodeId);
      });
      entry.addEventListener("mouseleave", () => {
        updateHoveredListNode(undefined);
      });

      const row = document.createElement("div");
      row.className = "neuroglancer-skeleton-tree-row";
      row.dataset.nodeType = type;
      if (inspectionAllowed) {
        row.tabIndex = 0;
        row.setAttribute("role", "button");
        row.title =
          "Click to move to node and pin selection. Right-click to move to node. Ctrl+right-click to pin selection without moving.";
        row.addEventListener("click", (event: MouseEvent) => {
          const { target } = event;
          if (
            target instanceof HTMLElement &&
            target.closest(".neuroglancer-skeleton-node-loop-neighbors") !==
              null
          ) {
            return;
          }
          if (!ensureInspectionAllowed()) {
            return;
          }
          selectNode(node, { moveView: true, pin: true });
        });
        row.addEventListener("contextmenu", (event: MouseEvent) => {
          const { target } = event;
          if (
            target instanceof HTMLElement &&
            target.closest(".neuroglancer-skeleton-node-loop-neighbors") !==
              null
          ) {
            return;
          }
          event.preventDefault();
          if (!ensureInspectionAllowed()) {
            return;
          }
          if (event.ctrlKey) {
            selectNode(node, { moveView: false, pin: true });
            return;
          }
          moveViewToNodePosition(node.position);
        });
        row.addEventListener("keydown", (event: KeyboardEvent) => {
          if (event.key !== "Enter" && event.key !== " ") return;
          const { target } = event;
          if (
            target instanceof HTMLElement &&
            target.closest(".neuroglancer-skeleton-node-loop-neighbors") !==
              null
          ) {
            return;
          }
          event.preventDefault();
          if (!ensureInspectionAllowed()) {
            return;
          }
          selectNode(node, { moveView: true, pin: true });
        });
      } else {
        row.setAttribute("aria-disabled", "true");
      }

      const nodeIsTrueEnd = isSkeletonNodeTrueEnd(node);
      const typeIconSvg = getSkeletonNodeTypeIcon(type, nodeIsTrueEnd);
      const typeIconTitle = getSkeletonNodeTypeLabel(type, {
        nodeIsTrueEnd,
        recordsTrueEndsAndDescriptions: recordsTrueEndsAndDescriptions(),
      });
      const typeIcon = document.createElement("span");
      typeIcon.className = "neuroglancer-skeleton-node-type";
      typeIcon.title = typeIconTitle;
      typeIcon.appendChild(
        makeIcon({
          svg: typeIconSvg,
          title: typeIconTitle,
          clickable: false,
        }),
      );

      const idCell = document.createElement("span");
      idCell.className = "neuroglancer-skeleton-node-id";
      idCell.textContent = String(node.nodeId);

      const coordinatesCell = document.createElement("div");
      coordinatesCell.className = "neuroglancer-skeleton-node-coordinate-cell";
      const coordinatesLine = document.createElement("div");
      coordinatesLine.className =
        "neuroglancer-skeleton-node-coordinates neuroglancer-skeleton-coordinates-flex";
      for (const val of formatNodeCoordinates(node.position)) {
        const valSpan = document.createElement("span");
        valSpan.className = "neuroglancer-skeleton-coord-dim";
        valSpan.textContent = val;
        coordinatesLine.appendChild(valSpan);
      }
      coordinatesCell.appendChild(coordinatesLine);
      const description = getNodeDescriptionText(node);
      if (description !== undefined) {
        const descriptionLine = document.createElement("div");
        descriptionLine.className = "neuroglancer-skeleton-node-description";
        descriptionLine.textContent = description;
        coordinatesCell.appendChild(descriptionLine);
      }
      if (rowInfo.loopNeighbors.length > 0) {
        coordinatesCell.appendChild(
          makeLoopNeighborLine(rowInfo.loopNeighbors),
        );
      }

      row.appendChild(typeIcon);
      row.appendChild(idCell);
      row.appendChild(coordinatesCell);
      entry.appendChild(row);
      return entry;
    };

    const makeEmptyEntry = (text: string) => {
      const empty = document.createElement("div");
      empty.className = "neuroglancer-skeleton-summary";
      empty.textContent = text;
      return empty;
    };

    renderVirtualListItem = (item: SkeletonListItem | undefined) => {
      switch (item?.kind) {
        case "segment":
          return makeSegmentEntry(item.segmentState);
        case "node":
          return makeNodeEntry(item.row);
        case "empty":
          return makeEmptyEntry(item.text);
        default:
          return document.createElement("div");
      }
    };

    const getListItemKey = (item: SkeletonListItem) => {
      switch (item.kind) {
        case "segment":
          return `segment:${item.segmentState.segmentId}`;
        case "node":
          return `node:${item.row.node.nodeId}`;
        case "empty":
          return `empty:${item.text}`;
      }
    };

    const setVirtualItems = (nextItems: SkeletonListItem[]) => {
      const oldItems = virtualItems;
      const sameItems =
        oldItems.length === nextItems.length &&
        oldItems.every(
          (item, index) =>
            getListItemKey(item) === getListItemKey(nextItems[index]),
        );
      virtualItems = nextItems;
      virtualListSource.length = virtualItems.length;
      if (sameItems) {
        virtualListRenderChanged.dispatch();
      } else {
        virtualListChanged.dispatch([
          {
            retainCount: 0,
            deleteCount: oldItems.length,
            insertCount: nextItems.length,
          },
        ]);
      }
    };

    const getEmptyListText = (segmentState: SegmentDisplayState | undefined) =>
      getSkeletonEmptyListText({
        activeSegmentId,
        selectedSegmentDetailsUnavailable,
        segmentState,
        filterText: getFilterText(),
        nodeFilterType: getNodeFilterType(),
        hasPickableNodes:
          layer.skeletonNodeAccess.value?.hasPickableNodes ?? false,
      });

    const updateList = (segmentState: SegmentDisplayState | undefined) => {
      const flattened = buildSkeletonVirtualListItems(
        segmentState,
        getEmptyListText(segmentState),
      );
      listIndexByNodeId.clear();
      for (const [nodeId, index] of flattened.listIndexByNodeId) {
        listIndexByNodeId.set(nodeId, index);
      }
      updateListHeader(
        segmentState !== undefined && segmentState.displayedNodeCount > 0,
      );
      setVirtualItems(flattened.items);
      if (pendingScrollToSelectedNode) {
        applyRowInteractionState({ scrollSelectedIntoView: true });
      } else {
        applyRowInteractionState();
      }
    };

    const updateDisconnectedBadge = (connectedPartCount: number) => {
      disconnectedBadge.hidden = connectedPartCount <= 1;
      disconnectedBadge.title = `This skeleton has ${connectedPartCount} separate parts.`;
    };

    const summarizeNodeState = (
      segmentState: SegmentDisplayState | undefined,
      summarySuffix = "",
    ) => {
      updateDisconnectedBadge(segmentState?.connectedPartCount ?? 0);
      const branchCount = segmentState?.branchCount ?? 0;
      const nodeCount = segmentState?.displayedNodeCount ?? 0;
      nodesSummary.textContent = `${branchCount} branch${branchCount === 1 ? "" : "es"}, ${nodeCount} node${
        nodeCount === 1 ? "" : "s"
      }`;
      if (summarySuffix.trim().length > 0) {
        nodesSummary.title = summarySuffix.trim();
      } else {
        nodesSummary.removeAttribute("title");
      }
    };

    const updateDisplay = (summarySuffix = loadedNodeSummarySuffix) => {
      const segmentState = buildSegmentDisplayState();
      summarizeNodeState(segmentState, summarySuffix);
      updateList(segmentState);
    };

    const applyNodesBySegment = (
      nextNodesBySegment: Map<bigint, readonly SkeletonNode[]>,
      summarySuffix = "",
    ) => {
      loadedNodeSummarySuffix = summarySuffix;
      nodesBySegment = nextNodesBySegment;
      updateDisplay(summarySuffix);
    };

    const refreshNodes = () => {
      const skeletonLayer = layer.spatiallyIndexedSkeletonLayer.value;
      const selectedSegmentId = getSelectedSegmentId();
      const cachedSelectedSegmentNodes =
        selectedSegmentId === undefined
          ? undefined
          : layer.skeletonNodeAccess.value?.getSegmentNodes(selectedSegmentId);
      activeSegmentId =
        cachedSelectedSegmentNodes === undefined
          ? undefined
          : selectedSegmentId;
      selectedSegmentDetailsUnavailable =
        selectedSegmentId !== undefined &&
        cachedSelectedSegmentNodes === undefined;
      loadedNodeSummarySuffix = "";
      const parentsInferred =
        layer.skeletonNodeAccess.value?.parentsInferred ?? false;
      if (
        activeSegmentId === undefined ||
        cachedSelectedSegmentNodes === undefined
      ) {
        nodesBySegment = new Map();
        updateDisplay();
        return;
      }

      const segmentId = activeSegmentId;
      if (skeletonLayer !== undefined) {
        const cachedSegmentIds = new Set<bigint>([segmentId]);
        addVisibleSegmentIds(cachedSegmentIds);
        for (const retainedSegmentId of layer.skeletonOverlaySegments.getRetainedSegmentIds()) {
          cachedSegmentIds.add(retainedSegmentId);
        }
        skeletonState.evictInactive(cachedSegmentIds);
      }
      applyNodesBySegment(
        new Map<bigint, readonly SkeletonNode[]>([
          [segmentId, cachedSelectedSegmentNodes],
        ]),
        parentsInferred ? "" : " Using inspected full skeleton data.",
      );
    };

    const updateGateStatus = () => {
      findPathButton.hidden =
        layer.skeletonSourceConnection.getFindPath() === undefined;
      const nextInspectionAllowed =
        layer.skeletonSourceConnection.getInspectionDisabledReason() ===
        undefined;
      const gateStateChanged = inspectionAllowed !== nextInspectionAllowed;

      inspectionAllowed = nextInspectionAllowed;

      filterInput.disabled = !inspectionAllowed;
      nodeFilterTypeWidget.element.disabled = !inspectionAllowed;
      for (const control of gatedControls) {
        control.disabled = !inspectionAllowed;
      }
      if (gateStateChanged) {
        updateDisplay();
      }
    };

    const updateHistoryButtons = () => {
      const { commandHistory } = editSession;
      const disabledReason =
        layer.skeletonSourceConnection.getActionsDisabledReason(
          DEFAULT_SPATIAL_SKELETON_EDIT_ACTIONS,
        );
      const canUndo = disabledReason === undefined && editSession.canUndoEdit();
      const canRedo = disabledReason === undefined && editSession.canRedoEdit();
      const undoLabel = commandHistory.undoLabel.value;
      const redoLabel = commandHistory.redoLabel.value;
      undoButton.disabled = !canUndo;
      redoButton.disabled = !canRedo;
      undoButton.title =
        disabledReason ??
        (!canUndo
          ? !commandHistory.canUndo.value &&
            commandHistory.olderEditsDropped.value
            ? SPATIAL_SKELETON_UNDO_HISTORY_FULL_MESSAGE
            : "Nothing to undo."
          : undoLabel === undefined
            ? "Undo latest edit."
            : `Undo ${undoLabel}`);
      redoButton.title =
        disabledReason ??
        (!canRedo
          ? "Nothing to redo."
          : redoLabel === undefined
            ? "Redo latest edit."
            : `Redo ${redoLabel}`);
      undoButton.setAttribute("aria-label", undoButton.title);
      redoButton.setAttribute("aria-label", redoButton.title);
    };
    this.registerDisposer(
      observeWatchable((editableSource) => {
        const readOnly = editableSource === undefined;
        undoButton.hidden = readOnly;
        redoButton.hidden = readOnly;
        editModeButton.hidden = readOnly;
      }, layer.editableSkeletonSource),
    );
    for (const changed of [
      editSession.commandHistory.canUndo.changed,
      editSession.commandHistory.canRedo.changed,
      editSession.commandHistory.undoLabel.changed,
      editSession.commandHistory.redoLabel.changed,
      editSession.commandHistory.olderEditsDropped.changed,
      editSession.editQueueVersion.changed,
      layer.skeletonSourceConnection.actionsDisabledReasonChanged,
    ]) {
      this.registerDisposer(changed.add(updateHistoryButtons));
    }
    updateHistoryButtons();

    filterInput.addEventListener("input", () => {
      nodeQuery.value = filterInput.value;
    });
    this.registerDisposer(
      nodeQuery.changed.add(() => {
        if (filterInput.value !== nodeQuery.value) {
          filterInput.value = nodeQuery.value;
        }
        updateDisplay();
      }),
    );
    this.registerDisposer(
      nodeFilterTypeModel.changed.add(() => {
        updateDisplay();
      }),
    );

    this.registerDisposer(
      layer.layersChanged.add(() => {
        updateGateStatus();
      }),
    );
    this.registerDisposer(
      layer.manager.root.selectionState.changed.add(() => {
        const nextActiveSegmentId = getSelectedSegmentId();
        if (nextActiveSegmentId !== activeSegmentId) {
          refreshNodes();
        } else {
          // The rows do not depend on the selection.
          applyRowInteractionState();
        }
        updateGateStatus();
      }),
    );
    this.registerDisposer(
      registerNested((context, colorGroupState) => {
        context.registerDisposer(
          colorGroupState.segmentColorHash.changed.add(() => {
            updateDisplay();
          }),
        );
        context.registerDisposer(
          colorGroupState.segmentDefaultColor.changed.add(() => {
            updateDisplay();
          }),
        );
        context.registerDisposer(
          colorGroupState.segmentStatedColors.changed.add(() => {
            updateDisplay();
          }),
        );
      }, layer.displayState.segmentationColorGroupState),
    );
    this.registerDisposer(() => cancelScrollRetry());
    this.registerDisposer(
      layer.skeletonNodeSelection.selected.changed.add(() => {
        pendingScrollToSelectedNode = true;
        applyRowInteractionState({ scrollSelectedIntoView: true });
      }),
    );
    this.registerDisposer(
      layer.skeletonNodeSelection.hovered.changed.add(() => {
        updateHoveredViewerNode();
      }),
    );
    this.registerDisposer(
      layer.layersChanged.add(() => {
        refreshNodes();
      }),
    );
    this.registerDisposer(
      layer.manager.chunkManager.layerChunkStatisticsUpdated.add(() => {
        updateGateStatus();
      }),
    );
    this.registerDisposer(
      registerNestedSync((context, nodeAccess) => {
        if (nodeAccess === undefined) return;
        context.registerDisposer(
          nodeAccess.nodesChanged.add(() => {
            const selectedSegmentId = getSelectedSegmentId();
            const selectedSegmentNodes =
              selectedSegmentId === undefined
                ? undefined
                : nodeAccess.getSegmentNodes(selectedSegmentId);
            const shownNodes =
              activeSegmentId === undefined
                ? undefined
                : nodesBySegment.get(activeSegmentId);
            if (selectedSegmentNodes !== shownNodes) refreshNodes();
          }),
        );
      }, layer.skeletonNodeAccess),
    );
    this.registerDisposer(
      layer.skeletonNodeAccess.changed.add(() => {
        updateFilterOptions();
        updateDisplay();
      }),
    );
    this.registerDisposer(
      layer.manager.root.coordinateSpace.changed.add(() => {
        updateDisplay();
      }),
    );
    this.registerDisposer(
      layer.localCoordinateSpace.changed.add(() => {
        updateDisplay();
      }),
    );
    updateGateStatus();
    refreshNodes();
    updateHoveredViewerNode();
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
  registerSpatialSkeletonEditQueueTab(
    layer,
    layer.registerDisposer(
      makeCachedDerivedWatchableValue(
        (editableSource) => editableSource === undefined,
        [layer.editableSkeletonSource],
      ),
    ),
  );
}
