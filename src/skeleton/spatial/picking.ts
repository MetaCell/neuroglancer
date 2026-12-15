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
 * @file Resolves a pick in skeleton geometry to the picked skeleton.
 */

import type { SkeletonPickGeometry } from "#src/skeleton/spatial/frontend.js";

export function resolveSpatiallyIndexedSkeletonSegmentPick(
  geometry: Pick<
    SkeletonPickGeometry,
    "indices" | "numVertices" | "segmentIds"
  >,
  pickedOffset: number,
  kind: "node" | "edge",
): bigint | undefined {
  const { indices, segmentIds } = geometry;
  let segmentId: bigint | undefined;
  if (kind === "node") {
    if (pickedOffset < 0 || pickedOffset >= geometry.numVertices) {
      return undefined;
    }
    segmentId = segmentIds[pickedOffset];
  } else {
    const indexOffset = pickedOffset * 2;
    if (pickedOffset < 0 || indexOffset + 1 >= indices.length) {
      return undefined;
    }
    segmentId =
      segmentIds[indices[indexOffset]] || segmentIds[indices[indexOffset + 1]];
  }
  return segmentId === 0n ? undefined : segmentId;
}
