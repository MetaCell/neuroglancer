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

import {
  AnnotationType,
  LocalAnnotationSource,
} from "#src/annotation/index.js";
import {
  makeCoordinateSpace,
  makeIdentityTransform,
  WatchableCoordinateSpaceTransform,
} from "#src/coordinate_transform.js";
import type { SpatialSkeletonFindPathEndpoint } from "#src/skeleton/find_path/find_path.js";
import { SpatialSkeletonFindPathAnnotations } from "#src/skeleton/find_path/find_path_annotations.js";
import { WatchableValue } from "#src/trackable_value.js";

function makeEndpoint(
  nodeId: bigint,
  position: readonly number[],
): SpatialSkeletonFindPathEndpoint {
  return { nodeId, segmentId: 100n, position: new Float32Array(position) };
}

function makeAnnotations() {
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
  const findPathAnnotations = new SpatialSkeletonFindPathAnnotations({
    annotationSource,
    onSourceDeleted: () => {},
    onTargetDeleted: () => {},
    onPathDeleted: () => {},
  });
  return { findPathAnnotations, annotationSource };
}

function readShownPoints(annotationSource: LocalAnnotationSource) {
  return Array.from(annotationSource, (annotation) => {
    switch (annotation.type) {
      case AnnotationType.POINT:
        return { type: "point", points: [Array.from(annotation.point)] };
      case AnnotationType.POLYLINE:
        return {
          type: "line",
          points: annotation.points.map((point) => Array.from(point)),
        };
      default:
        return { type: "other", points: [] };
    }
  });
}

describe("SpatialSkeletonFindPathAnnotations", () => {
  const path = [
    { nodeId: 1n, position: new Float32Array([1, 2, 3]) },
    { nodeId: 2n, position: new Float32Array([2, 3, 4]) },
    { nodeId: 3n, position: new Float32Array([3, 4, 5]) },
  ];

  it("shows a marker on each node and a line through the path", () => {
    const { findPathAnnotations, annotationSource } = makeAnnotations();

    findPathAnnotations.show(
      makeEndpoint(1n, [1, 2, 3]),
      makeEndpoint(3n, [3, 4, 5]),
      path,
    );

    expect(readShownPoints(annotationSource)).toEqual([
      { type: "point", points: [[1, 2, 3]] },
      { type: "point", points: [[3, 4, 5]] },
      {
        type: "line",
        points: [
          [1, 2, 3],
          [2, 3, 4],
          [3, 4, 5],
        ],
      },
    ]);
  });

  it("links the markers and the line to the skeleton's segment", () => {
    const { findPathAnnotations, annotationSource } = makeAnnotations();

    findPathAnnotations.show(
      makeEndpoint(1n, [1, 2, 3]),
      makeEndpoint(3n, [3, 4, 5]),
      path,
    );

    expect(
      Array.from(annotationSource, (annotation) =>
        annotation.relatedSegments?.map((segments) => Array.from(segments)),
      ),
    ).toEqual([[[100n]], [[100n]], [[100n]]]);
  });

  it("a new first node moves its marker and keeps the second-node marker", () => {
    const { findPathAnnotations, annotationSource } = makeAnnotations();
    const target = makeEndpoint(3n, [3, 4, 5]);
    findPathAnnotations.show(makeEndpoint(1n, [1, 2, 3]), target, undefined);

    findPathAnnotations.show(
      makeEndpoint(11n, [11, 12, 13]),
      target,
      undefined,
    );

    expect(readShownPoints(annotationSource)).toEqual([
      { type: "point", points: [[3, 4, 5]] },
      { type: "point", points: [[11, 12, 13]] },
    ]);
  });
});
