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
 * @file Resolves the logical id handles in the selection, visibility and view
 * hints of an applied preview to current IDs.
 */

import type { SkeletonVector } from "#src/skeleton/api.js";
import type {
  SpatialSkeletonPreviewSelectionPin,
  SpatialSkeletonPreviewUiHints,
} from "#src/skeleton/edit_queue/api.js";
import { SpatialSkeletonEditPreviewError } from "#src/skeleton/edit_queue/edit_errors.js";
import type {
  SpatialSkeletonLogicalIdMap,
  SpatialSkeletonLogicalNodeHandle,
  SpatialSkeletonLogicalSegmentHandle,
} from "#src/skeleton/edit_queue/logical_id_map.js";

export interface SegmentVisibilityState {
  readonly visible: boolean;
  readonly temporaryVisible: boolean;
  readonly starred: boolean;
}

export interface SpatialSkeletonResolvedPreviewUiHints {
  readonly nodeIdRemappings: ReadonlyMap<bigint, bigint>;
  readonly segmentIdRemappings: ReadonlyMap<bigint, bigint>;
  readonly segmentVisibility: readonly {
    readonly segmentId: bigint;
    readonly visible: boolean;
    readonly unlessHiddenSegmentsDrawn?: true;
    readonly temporaryVisible?: boolean;
    readonly starred?: boolean;
    readonly deselect: boolean;
    readonly select?: SpatialSkeletonPreviewSelectionPin;
  }[];
  readonly selectedNode?:
    | {
        readonly kind: "select" | "refresh-if-selected";
        readonly nodeId: bigint;
        readonly segmentId?: bigint;
        readonly position?: SkeletonVector;
        readonly pin: SpatialSkeletonPreviewSelectionPin;
        readonly moveView: boolean;
      }
    | { readonly kind: "clear" };
  readonly retainSegmentIds: readonly bigint[];
}

/** Best-effort selection and visibility changes. */
export interface SpatialSkeletonPreviewUiHintHook {
  apply(hints: SpatialSkeletonResolvedPreviewUiHints): void;
  readSegmentVisibilityState?(segmentId: bigint): SegmentVisibilityState;
}

export function cloneSpatialSkeletonPreviewUiHints(
  hints: SpatialSkeletonPreviewUiHints | undefined,
): SpatialSkeletonPreviewUiHints | undefined {
  if (hints === undefined) return undefined;
  const segmentVisibilityStateRemaps = hints.segmentVisibilityStateRemaps?.map(
    ({ from, to }) =>
      Object.freeze({
        from: Object.freeze({ ...from }),
        to: Object.freeze({ ...to }),
      }),
  );
  const segmentVisibility = hints.segmentVisibility?.map((hint) =>
    Object.freeze(
      "segment" in hint
        ? { ...hint, segment: Object.freeze({ ...hint.segment }) }
        : { ...hint },
    ),
  );
  const selectedNode =
    hints.selectedNode === undefined
      ? undefined
      : hints.selectedNode.kind === "clear"
        ? Object.freeze({ kind: "clear" as const })
        : Object.freeze({
            ...hints.selectedNode,
            node: Object.freeze({ ...hints.selectedNode.node }),
            ...(hints.selectedNode.segment === undefined
              ? {}
              : {
                  segment: Object.freeze({
                    ...hints.selectedNode.segment,
                  }),
                }),
            ...(hints.selectedNode.position === undefined
              ? {}
              : {
                  position: Object.freeze(
                    Array.from(hints.selectedNode.position, Number),
                  ),
                }),
          });
  const retainSegments = hints.retainSegments?.map((segment) =>
    Object.freeze({ ...segment }),
  );
  return Object.freeze({
    ...(segmentVisibilityStateRemaps === undefined
      ? {}
      : {
          segmentVisibilityStateRemaps: Object.freeze(
            segmentVisibilityStateRemaps,
          ),
        }),
    ...(segmentVisibility === undefined
      ? {}
      : { segmentVisibility: Object.freeze(segmentVisibility) }),
    ...(selectedNode === undefined ? {} : { selectedNode }),
    ...(retainSegments === undefined
      ? {}
      : { retainSegments: Object.freeze(retainSegments) }),
  });
}

export function mergeSpatialSkeletonPreviewUiHints(
  hints: readonly (SpatialSkeletonPreviewUiHints | undefined)[],
): SpatialSkeletonPreviewUiHints | undefined {
  const present = hints.filter(
    (value): value is SpatialSkeletonPreviewUiHints => value !== undefined,
  );
  if (present.length === 0) return undefined;
  return cloneSpatialSkeletonPreviewUiHints({
    segmentVisibilityStateRemaps: present.flatMap(
      (value) => value.segmentVisibilityStateRemaps ?? [],
    ),
    segmentVisibility: present.flatMap(
      (value) => value.segmentVisibility ?? [],
    ),
    selectedNode: [...present]
      .reverse()
      .find((value) => value.selectedNode !== undefined)?.selectedNode,
    retainSegments: present.flatMap((value) => value.retainSegments ?? []),
  });
}

interface SpatialSkeletonPreviewUiHintApplicationOptions {
  readonly uiHintHook: SpatialSkeletonPreviewUiHintHook | undefined;
  readonly hints: SpatialSkeletonPreviewUiHints | undefined;
  readonly idMap: SpatialSkeletonLogicalIdMap<bigint, bigint>;
  readonly fallbackMappings?: SpatialSkeletonLogicalIdMap<bigint, bigint>;
  readonly nodeIdRemappings?: ReadonlyMap<bigint, bigint>;
  readonly segmentIdRemappings?: ReadonlyMap<bigint, bigint>;
  readonly reportError: (error: unknown) => void;
}

function resolveSpatialSkeletonPreviewUiHints(
  options: SpatialSkeletonPreviewUiHintApplicationOptions,
): SpatialSkeletonResolvedPreviewUiHints {
  const { hints, idMap, fallbackMappings } = options;
  const resolveNode = (handle: SpatialSkeletonLogicalNodeHandle) => {
    const nodeId =
      idMap.resolveNode(handle) ?? fallbackMappings?.resolveNode(handle);
    if (nodeId === undefined) {
      throw new SpatialSkeletonEditPreviewError(
        `UI hint references unresolved logical node ${handle.logicalId}.`,
      );
    }
    return nodeId;
  };
  const resolveSegment = (handle: SpatialSkeletonLogicalSegmentHandle) => {
    const segmentId =
      idMap.resolveSegment(handle) ?? fallbackMappings?.resolveSegment(handle);
    if (segmentId === undefined) {
      throw new SpatialSkeletonEditPreviewError(
        `UI hint references unresolved logical segment ${handle.logicalId}.`,
      );
    }
    return segmentId;
  };

  const resolvedSegmentRemappings = new Map(options.segmentIdRemappings ?? []);
  for (const { from, to } of hints?.segmentVisibilityStateRemaps ?? []) {
    const fromId = resolveSegment(from);
    const toId = resolveSegment(to);
    if (fromId !== toId) resolvedSegmentRemappings.set(fromId, toId);
  }

  const visibilityHints = hints?.segmentVisibility ?? [];
  const discardedProvisionalIds = new Set(
    visibilityHints.flatMap((hint) =>
      "provisionalSegmentId" in hint && !hint.visible
        ? [hint.provisionalSegmentId]
        : [],
    ),
  );
  const segmentVisibility = visibilityHints.flatMap((hint) => {
    const { visible } = hint;
    const segmentId =
      "provisionalSegmentId" in hint
        ? hint.provisionalSegmentId
        : resolveSegment(hint.segment);
    const removesProvisional = "provisionalSegmentId" in hint && !visible;
    // Removing a discarded provisional segment overrides an older rollback hint.
    if (discardedProvisionalIds.has(segmentId) && !removesProvisional) {
      return [];
    }
    return [
      Object.freeze({
        segmentId,
        visible,
        unlessHiddenSegmentsDrawn: hint.unlessHiddenSegmentsDrawn,
        temporaryVisible: hint.temporaryVisible,
        starred: hint.starred,
        deselect: hint.deselect ?? !visible,
        select: hint.select,
      }),
    ];
  });
  const selectedNode =
    hints?.selectedNode === undefined
      ? undefined
      : hints.selectedNode.kind === "clear"
        ? Object.freeze({ kind: "clear" as const })
        : Object.freeze({
            kind: hints.selectedNode.kind,
            nodeId: resolveNode(hints.selectedNode.node),
            ...(hints.selectedNode.segment === undefined
              ? {}
              : {
                  segmentId: resolveSegment(hints.selectedNode.segment),
                }),
            ...(hints.selectedNode.position === undefined
              ? {}
              : {
                  position: Object.freeze(
                    Array.from(hints.selectedNode.position, Number),
                  ),
                }),
            pin:
              hints.selectedNode.kind === "select"
                ? (hints.selectedNode.pin ?? "preserve")
                : "preserve",
            moveView:
              hints.selectedNode.kind === "select"
                ? (hints.selectedNode.moveView ?? false)
                : false,
          });
  const retainSegmentIds = Object.freeze([
    ...new Set(
      (hints?.retainSegments ?? [])
        .map(resolveSegment)
        .filter((segmentId) => !discardedProvisionalIds.has(segmentId)),
    ),
  ]);
  return Object.freeze({
    nodeIdRemappings: new Map(options.nodeIdRemappings ?? []),
    segmentIdRemappings: resolvedSegmentRemappings,
    segmentVisibility: Object.freeze(segmentVisibility),
    ...(selectedNode === undefined ? {} : { selectedNode }),
    retainSegmentIds,
  });
}

/** Reports an error instead of throwing it. */
export function applySpatialSkeletonPreviewUiHints(
  options: SpatialSkeletonPreviewUiHintApplicationOptions,
) {
  if (
    options.uiHintHook === undefined ||
    (options.hints === undefined &&
      (options.nodeIdRemappings?.size ?? 0) === 0 &&
      (options.segmentIdRemappings?.size ?? 0) === 0)
  ) {
    return;
  }
  try {
    options.uiHintHook.apply(resolveSpatialSkeletonPreviewUiHints(options));
  } catch (error) {
    options.reportError(error);
  }
}
