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
 * @file Builds the status text and shortcut hints of the skeleton edit tool for
 * each of its modes.
 */

import type { SpatialSkeletonShortcut } from "#src/ui/skeleton_edit_tool_shortcuts.js";
import { SKELETON_EDIT_SHORTCUTS } from "#src/ui/skeleton_edit_tool_shortcuts.js";

export interface SpatialSkeletonToolStatusText {
  /** What is true now. */
  readonly status: string;
  /** What can be done now. */
  readonly actions: SpatialSkeletonShortcut[];
}

export type SpatialSkeletonDefaultSelectionState =
  | "none"
  | "selected-visible"
  | "selected-hidden";

export function getSpatialSkeletonDefaultStatusText(
  state: SpatialSkeletonDefaultSelectionState,
  shiftHeld: boolean,
): SpatialSkeletonToolStatusText {
  switch (state) {
    case "none":
      return {
        status: "No selection",
        actions: [
          SKELETON_EDIT_SHORTCUTS.select,
          SKELETON_EDIT_SHORTCUTS.move,
          SKELETON_EDIT_SHORTCUTS.merge,
          SKELETON_EDIT_SHORTCUTS.insert,
          SKELETON_EDIT_SHORTCUTS.split,
          SKELETON_EDIT_SHORTCUTS.newSkeleton,
          SKELETON_EDIT_SHORTCUTS.deleteMode,
          SKELETON_EDIT_SHORTCUTS.rotatePan,
        ],
      };
    case "selected-visible":
      return {
        status: shiftHeld ? "Ready to place new node" : "Node selected",
        actions: [
          SKELETON_EDIT_SHORTCUTS.select,
          SKELETON_EDIT_SHORTCUTS.move,
          SKELETON_EDIT_SHORTCUTS.addNode,
          SKELETON_EDIT_SHORTCUTS.merge,
          SKELETON_EDIT_SHORTCUTS.insert,
          SKELETON_EDIT_SHORTCUTS.split,
          SKELETON_EDIT_SHORTCUTS.newSkeleton,
          SKELETON_EDIT_SHORTCUTS.deleteMode,
          SKELETON_EDIT_SHORTCUTS.rotatePan,
        ],
      };
    case "selected-hidden":
      return {
        status: "Node selected from non-visible skeleton",
        actions: [
          SKELETON_EDIT_SHORTCUTS.show,
          SKELETON_EDIT_SHORTCUTS.merge,
          SKELETON_EDIT_SHORTCUTS.insert,
          SKELETON_EDIT_SHORTCUTS.split,
          SKELETON_EDIT_SHORTCUTS.newSkeleton,
          SKELETON_EDIT_SHORTCUTS.deleteMode,
          SKELETON_EDIT_SHORTCUTS.rotatePan,
        ],
      };
  }
}

export function getSpatialSkeletonMovingStatusText(): SpatialSkeletonToolStatusText {
  return {
    status: "Moving node",
    actions: [SKELETON_EDIT_SHORTCUTS.rotatePan],
  };
}

function withExitHint(
  action: SpatialSkeletonShortcut,
  canExitWithKey: boolean,
  exitAction: SpatialSkeletonShortcut,
): SpatialSkeletonShortcut[] {
  return canExitWithKey
    ? [action, exitAction, SKELETON_EDIT_SHORTCUTS.rotatePan]
    : [action, SKELETON_EDIT_SHORTCUTS.rotatePan];
}

export type SpatialSkeletonMergeState =
  | "no-anchor"
  | "anchor-visible"
  | "anchor-hidden";

export function getSpatialSkeletonMergeStatusText(
  state: SpatialSkeletonMergeState,
  canExitWithKey: boolean,
): SpatialSkeletonToolStatusText {
  switch (state) {
    case "no-anchor":
      return {
        status: "Merge · click a node to merge from",
        actions: withExitHint(
          SKELETON_EDIT_SHORTCUTS.select,
          canExitWithKey,
          SKELETON_EDIT_SHORTCUTS.exitMerge,
        ),
      };
    case "anchor-visible":
      return {
        status: "Merge · click a node to merge to",
        actions: withExitHint(
          SKELETON_EDIT_SHORTCUTS.select,
          canExitWithKey,
          SKELETON_EDIT_SHORTCUTS.exitMerge,
        ),
      };
    case "anchor-hidden":
      return {
        status: "Merge · make the merge anchor's skeleton visible",
        actions: withExitHint(
          SKELETON_EDIT_SHORTCUTS.show,
          canExitWithKey,
          SKELETON_EDIT_SHORTCUTS.exitMerge,
        ),
      };
  }
}

export type SpatialSkeletonInsertState = "no-first-node" | "first-node-picked";

export function getSpatialSkeletonInsertStatusText(
  state: SpatialSkeletonInsertState,
  canExitWithKey: boolean,
): SpatialSkeletonToolStatusText {
  return {
    status:
      state === "no-first-node"
        ? "Insert · click the first node"
        : "Insert · click the parent or a child of the first node",
    actions: withExitHint(
      SKELETON_EDIT_SHORTCUTS.select,
      canExitWithKey,
      SKELETON_EDIT_SHORTCUTS.exitInsert,
    ),
  };
}

export function getSpatialSkeletonSplitStatusText(
  canExitWithKey: boolean,
): SpatialSkeletonToolStatusText {
  return {
    status: "Split · click a node to form the root of a new skeleton",
    actions: withExitHint(
      SKELETON_EDIT_SHORTCUTS.select,
      canExitWithKey,
      SKELETON_EDIT_SHORTCUTS.exitSplit,
    ),
  };
}

export function getSpatialSkeletonDeleteStatusText(
  canExitWithKey: boolean,
): SpatialSkeletonToolStatusText {
  return {
    status: "Delete · no selected nodes",
    actions: withExitHint(
      SKELETON_EDIT_SHORTCUTS.deleteNode,
      canExitWithKey,
      SKELETON_EDIT_SHORTCUTS.exitDelete,
    ),
  };
}

export function getSpatialSkeletonNewSkeletonStatusText(
  canExitWithKey: boolean,
): SpatialSkeletonToolStatusText {
  return {
    status: "New skeleton · ready to place",
    actions: withExitHint(
      SKELETON_EDIT_SHORTCUTS.place,
      canExitWithKey,
      SKELETON_EDIT_SHORTCUTS.exitNewSkeleton,
    ),
  };
}

const PENDING_STATUS_TEXTS = {
  insert: "Insert · inserting node…",
  delete: "Delete · deleting node…",
  "new-skeleton": "New skeleton · creating skeleton…",
} as const;

export function getSpatialSkeletonPendingStatusText(
  mode: keyof typeof PENDING_STATUS_TEXTS,
): SpatialSkeletonToolStatusText {
  return {
    status: PENDING_STATUS_TEXTS[mode],
    actions: [SKELETON_EDIT_SHORTCUTS.rotatePan],
  };
}
