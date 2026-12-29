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

import { describe, expect, it } from "vitest";

import type { AnnotationLayerState } from "#src/annotation/annotation_layer_state.js";
import {
  type Annotation,
  AnnotationType,
  LocalAnnotationSource,
} from "#src/annotation/index.js";
import {
  makeCoordinateSpace,
  makeIdentityTransform,
  WatchableCoordinateSpaceTransform,
} from "#src/coordinate_transform.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import { SpatialSkeletonFindPathState } from "#src/skeleton/find_path/find_path.js";
import { SpatialSkeletonFindPath } from "#src/skeleton/find_path/spatial_skeleton_find_path.js";
import { SkeletonNavigator } from "#src/skeleton/navigation.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import { WatchableValue } from "#src/trackable_value.js";

function makeNode(
  nodeId: bigint,
  segmentId: bigint,
  position: readonly number[],
  parentNodeId?: bigint,
): SkeletonNode {
  return {
    nodeId,
    segmentId,
    parentNodeId,
    position: new Float32Array(position),
  };
}

function makeFindPath(segments: readonly [bigint, readonly SkeletonNode[]][]) {
  const skeletonStore = new CompleteSkeletonStore();
  skeletonStore.replaceSegmentNodes(segments);
  const navigator = new SkeletonNavigator(
    new WatchableValue({
      getSegmentNodes: (segmentId: bigint) =>
        skeletonStore.getSegmentNodes(segmentId),
      hasPickableNodes: false,
    }),
  );
  const annotationSource = new LocalAnnotationSource(
    new WatchableCoordinateSpaceTransform(
      makeIdentityTransform(
        makeCoordinateSpace({
          names: ["x", "y", "z"],
          units: ["m", "m", "m"],
          scales: Float64Array.of(1, 1, 1),
        }),
      ),
    ),
    new WatchableValue([]),
    ["associated segments"],
  );
  const findPath = new SpatialSkeletonFindPath({
    state: new SpatialSkeletonFindPathState(),
    annotationLayerState: {
      source: annotationSource,
    } as unknown as AnnotationLayerState,
    navigator,
    skeletonStore,
  });
  return { findPath, skeletonStore, annotationSource };
}

function selectNodes(
  findPath: SpatialSkeletonFindPath,
  ...nodes: readonly SkeletonNode[]
) {
  for (const node of nodes) {
    findPath.selectNode({
      nodeId: node.nodeId,
      segmentId: node.segmentId,
      position: new Float32Array(node.position),
    });
  }
}

function getPathNodeIds(findPath: SpatialSkeletonFindPath) {
  return findPath.path?.map(({ nodeId }) => nodeId);
}

function readPoints(annotation: Annotation) {
  switch (annotation.type) {
    case AnnotationType.POINT:
      return [Array.from(annotation.point)];
    case AnnotationType.POLYLINE:
      return annotation.points.map((point) => Array.from(point));
    default:
      return [];
  }
}

function readShownPoints(annotationSource: LocalAnnotationSource) {
  return Array.from(annotationSource, readPoints);
}

function deleteAnnotationStartingAt(
  annotationSource: LocalAnnotationSource,
  type: AnnotationType,
  point: readonly number[],
) {
  const annotation = Array.from(annotationSource).find(
    (candidate) =>
      candidate.type === type &&
      readPoints(candidate)[0].join() === point.join(),
  )!;
  const reference = annotationSource.getReference(annotation.id);
  annotationSource.delete(reference);
  reference.dispose();
}

describe("SpatialSkeletonFindPath", () => {
  const firstNode = makeNode(1n, 11n, [10, 50, 50]);
  const secondNode = makeNode(2n, 11n, [20, 50, 50], 1n);
  const thirdNode = makeNode(3n, 11n, [30, 50, 50], 2n);
  const chain = [firstNode, secondNode, thirdNode];

  it("endpoints follow their skeleton when an edit preview renames it", () => {
    const { findPath } = makeFindPath([[11n, chain]]);
    selectNodes(findPath, firstNode, thirdNode);

    findPath.applyPreviewUiHints({
      nodeIdRemappings: new Map(),
      segmentIdRemappings: new Map([[11n, 12n]]),
    });

    expect([findPath.source?.segmentId, findPath.target?.segmentId]).toEqual([
      12n,
      12n,
    ]);
  });

  it("a merge that moves both nodes to another skeleton keeps the path", () => {
    const { findPath, skeletonStore } = makeFindPath([
      [11n, chain],
      [22n, [makeNode(9n, 22n, [90, 50, 50])]],
    ]);
    selectNodes(findPath, firstNode, thirdNode);

    skeletonStore.replaceSegmentNodes([
      [11n, undefined],
      [
        22n,
        [
          makeNode(9n, 22n, [90, 50, 50]),
          ...chain.map((node) => ({ ...node, segmentId: 22n })),
        ],
      ],
    ]);

    expect([findPath.source?.segmentId, findPath.target?.segmentId]).toEqual([
      22n,
      22n,
    ]);
    expect(getPathNodeIds(findPath)).toEqual([1n, 2n, 3n]);
  });

  it("a change to another skeleton leaves the path as it is", () => {
    const { findPath, skeletonStore } = makeFindPath([
      [11n, chain],
      [22n, [makeNode(9n, 22n, [90, 50, 50])]],
    ]);
    selectNodes(findPath, firstNode, thirdNode);
    const pathBefore = findPath.path;

    skeletonStore.replaceSegmentNodes([
      [22n, [makeNode(8n, 22n, [80, 50, 50])]],
    ]);

    expect(findPath.path).toBe(pathBefore);
  });

  it("removing the second node clears that endpoint and the path", () => {
    const { findPath, skeletonStore } = makeFindPath([[11n, chain]]);
    selectNodes(findPath, firstNode, thirdNode);

    skeletonStore.replaceSegmentNodes([[11n, [firstNode, secondNode]]]);

    expect(findPath.source?.nodeId).toBe(1n);
    expect(findPath.target).toBeUndefined();
    expect(findPath.path).toBeUndefined();
  });

  it("deleting the first-node marker clears only that endpoint and the path", () => {
    const { findPath, annotationSource } = makeFindPath([[11n, chain]]);
    selectNodes(findPath, firstNode, thirdNode);

    deleteAnnotationStartingAt(
      annotationSource,
      AnnotationType.POINT,
      [10, 50, 50],
    );

    expect(readShownPoints(annotationSource)).toEqual([[[30, 50, 50]]]);
    expect(findPath.target?.nodeId).toBe(3n);
  });

  it("deleting the path line clears Find Path", () => {
    const { findPath, annotationSource } = makeFindPath([[11n, chain]]);
    selectNodes(findPath, firstNode, thirdNode);

    deleteAnnotationStartingAt(
      annotationSource,
      AnnotationType.POLYLINE,
      [10, 50, 50],
    );

    expect(readShownPoints(annotationSource)).toEqual([]);
    expect([findPath.source, findPath.target]).toEqual([undefined, undefined]);
  });
});
