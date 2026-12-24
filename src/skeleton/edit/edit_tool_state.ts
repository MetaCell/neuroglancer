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
 * @file Holds the mode, the merge anchor and the dragged node of the skeleton
 * edit tool, and whether the selected node is highlighted.
 */

import type { SkeletonNode } from "#src/skeleton/api.js";
import { WatchableValue } from "#src/trackable_value.js";

export type SpatialSkeletonEditToolMode =
  | "inactive"
  | "edit"
  | "merge"
  | "split"
  | "insert"
  | "delete"
  | "new-skeleton";

/** A node that the pointer is moving, before its move is queued. */
export interface SpatialSkeletonDraggedNode {
  readonly nodeId: bigint;
  readonly position: Float32Array;
}

export class SpatialSkeletonEditToolState {
  readonly mode = new WatchableValue<SpatialSkeletonEditToolMode>("inactive");
  readonly mergeAnchorNodeId = new WatchableValue<bigint | undefined>(
    undefined,
  );
  readonly selectedNodeHighlightHidden = new WatchableValue(false);
  readonly draggedNode = new WatchableValue<
    SpatialSkeletonDraggedNode | undefined
  >(undefined);

  setMergeAnchor(nodeId: bigint | undefined) {
    this.mergeAnchorNodeId.value = nodeId === 0n ? undefined : nodeId;
  }

  getDraggedPosition(nodeId: bigint) {
    const draggedNode = this.draggedNode.value;
    return draggedNode?.nodeId === nodeId ? draggedNode.position : undefined;
  }

  /** `storedNode` at the position it is dragged to. */
  getDisplayedNode(
    storedNode: SkeletonNode | undefined,
  ): SkeletonNode | undefined {
    if (storedNode === undefined) return undefined;
    const position = this.getDraggedPosition(storedNode.nodeId);
    return position === undefined ? storedNode : { ...storedNode, position };
  }

  setDraggedPosition(nodeId: bigint, position: ArrayLike<number>) {
    const [x, y, z] = [position[0], position[1], position[2]];
    if (
      nodeId === 0n ||
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      !Number.isFinite(z)
    ) {
      return false;
    }
    const existing = this.draggedNode.value;
    if (
      existing?.nodeId === nodeId &&
      existing.position[0] === x &&
      existing.position[1] === y &&
      existing.position[2] === z
    ) {
      return false;
    }
    this.draggedNode.value = {
      // A saved edit may have replaced the picked id since the drag started.
      nodeId: existing?.nodeId ?? nodeId,
      position: Float32Array.of(x, y, z),
    };
    return true;
  }

  remapDraggedNode(remappings: ReadonlyMap<bigint, bigint>) {
    const draggedNode = this.draggedNode.value;
    if (draggedNode === undefined) return;
    const nodeId = remappings.get(draggedNode.nodeId);
    if (nodeId === undefined || nodeId === 0n || nodeId === draggedNode.nodeId)
      return;
    this.draggedNode.value = { nodeId, position: draggedNode.position };
  }

  clearDraggedNode() {
    this.draggedNode.value = undefined;
  }

  /** Leaves every mode. An active tool stays active. */
  clear() {
    if (this.mode.value !== "inactive") this.mode.value = "edit";
    this.mergeAnchorNodeId.value = undefined;
    this.selectedNodeHighlightHidden.value = false;
    this.draggedNode.value = undefined;
  }
}
