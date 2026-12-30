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
 * @file Builds the markers and connectors that show queued edits whose result
 * is not shown yet.
 */

import type { SpatialSkeletonPendingEdit } from "#src/skeleton/edit/spatial_skeleton_edit_display.js";
import type { SpatialSkeletonPendingEditDescriptor } from "#src/skeleton/edit_queue/api.js";
import type {
  SkeletonNodeRing,
  SkeletonPendingEditConnector,
  SkeletonPendingEditMarker,
} from "#src/skeleton/spatial/skeleton_panel_overlay.js";

export type PendingEditGlyph =
  | {
      readonly type: "marker";
      readonly label: string;
      readonly nodeId: bigint;
      readonly position: Float32Array;
    }
  | {
      readonly type: "connector";
      readonly fromNodeId: bigint;
      readonly from: Float32Array;
      readonly toNodeId: bigint;
      readonly to: Float32Array;
    };

const OPERATION_LABELS: Record<
  SpatialSkeletonPendingEditDescriptor["operation"],
  string
> = {
  delete: "×",
  reroot: "R",
  split: "S",
  merge: "M",
};

function getMarkerLabel({ kind, descriptor }: SpatialSkeletonPendingEdit) {
  if (descriptor.operation === "delete" && kind === "undo") return "+";
  return OPERATION_LABELS[descriptor.operation];
}

/** Omits a node whose position is unknown rather than guessing one. */
export function buildPendingEditGlyphs(
  pendingEdits: readonly SpatialSkeletonPendingEdit[],
  getLivePosition: (nodeId: bigint) => ArrayLike<number> | undefined,
): PendingEditGlyph[] {
  const glyphs: PendingEditGlyph[] = [];
  for (const pendingEdit of pendingEdits) {
    const { descriptor } = pendingEdit;
    const label = getMarkerLabel(pendingEdit);
    const lastKnownPositions =
      descriptor.operation === "merge" || descriptor.operation === "delete"
        ? descriptor.lastKnownPositions
        : undefined;
    const resolvedPositions = new Map<bigint, Float32Array>();
    const resolve = (nodeId: bigint) => {
      const existing = resolvedPositions.get(nodeId);
      if (existing !== undefined) return existing;
      const candidate =
        getLivePosition(nodeId) ??
        lastKnownPositions?.find((known) => known.nodeId === nodeId)?.position;
      if (candidate === undefined) return undefined;
      const position = new Float32Array([
        Number(candidate[0]),
        Number(candidate[1]),
        Number(candidate[2]),
      ]);
      if (!position.every(Number.isFinite)) return undefined;
      resolvedPositions.set(nodeId, position);
      return position;
    };
    const markedNodeIds = new Set<bigint>();
    const addMarker = (nodeId: bigint) => {
      if (markedNodeIds.has(nodeId)) return;
      const position = resolve(nodeId);
      if (position === undefined) return;
      markedNodeIds.add(nodeId);
      glyphs.push({ type: "marker", label, nodeId, position });
    };
    const addConnector = (fromNodeId: bigint, toNodeId: bigint) => {
      if (fromNodeId === toNodeId) return;
      const from = resolve(fromNodeId);
      const to = resolve(toNodeId);
      if (from === undefined || to === undefined) return;
      glyphs.push({ type: "connector", fromNodeId, from, toNodeId, to });
    };

    switch (descriptor.operation) {
      case "merge": {
        const [firstNodeId, secondNodeId] = descriptor.endpointNodeIds;
        if (firstNodeId !== undefined) addMarker(firstNodeId);
        if (secondNodeId !== undefined) addMarker(secondNodeId);
        if (firstNodeId !== undefined && secondNodeId !== undefined) {
          addConnector(firstNodeId, secondNodeId);
        }
        break;
      }
      case "split":
        addMarker(descriptor.cutNodeId);
        addMarker(descriptor.cutParentNodeId);
        addConnector(descriptor.cutParentNodeId, descriptor.cutNodeId);
        break;
      case "delete":
        addMarker(descriptor.nodeId);
        break;
      case "reroot":
        addMarker(descriptor.nodeId);
        addMarker(descriptor.rootNodeId);
        break;
    }
  }
  return glyphs;
}

export function getPendingEditGlyphPrimitives(
  glyphs: readonly PendingEditGlyph[],
  ring: SkeletonNodeRing,
  toGlobalPosition: (
    modelPosition: ArrayLike<number>,
    nodeId: bigint,
  ) => Float32Array | undefined,
): (SkeletonPendingEditMarker | SkeletonPendingEditConnector)[] {
  // Outside the selection ring of the same node.
  const markerRing = {
    diameter: ring.diameter + 6,
    borderWidth: Math.max(2, ring.borderWidth * 0.75),
  };
  const primitives: (
    | SkeletonPendingEditMarker
    | SkeletonPendingEditConnector
  )[] = [];
  for (const glyph of glyphs) {
    if (glyph.type === "marker") {
      const position = toGlobalPosition(glyph.position, glyph.nodeId);
      if (position === undefined) continue;
      primitives.push({
        kind: "pendingEditMarker",
        position,
        label: glyph.label,
        ring: markerRing,
      });
    } else {
      const from = toGlobalPosition(glyph.from, glyph.fromNodeId);
      const to = toGlobalPosition(glyph.to, glyph.toNodeId);
      if (from === undefined || to === undefined) continue;
      primitives.push({
        kind: "pendingEditConnector",
        from,
        to,
        width: Math.max(2, ring.borderWidth * 0.65),
      });
    }
  }
  return primitives;
}
