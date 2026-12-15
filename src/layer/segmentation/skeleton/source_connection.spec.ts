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

import { describe, expect, it, vi } from "vitest";

import { SkeletonSourceConnection } from "#src/layer/segmentation/skeleton/source_connection.js";
import { SpatialSkeletonEditSession } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type { SkeletonNodeAccess } from "#src/skeleton/navigation.js";
import type { MultiscaleSpatiallyIndexedSkeletonSource } from "#src/skeleton/spatial/frontend.js";
import type { SkeletonOverlaySegments } from "#src/skeleton/spatial/overlay_segments.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";
import { WatchableValue } from "#src/trackable_value.js";

function makeConnection() {
  const spatialSkeletonEditSession = new SpatialSkeletonEditSession();
  const overlaySegments = {
    clear: vi.fn(),
  } as unknown as SkeletonOverlaySegments;
  const connection = new SkeletonSourceConnection({
    spatialSkeletonEditSession,
    overlaySegments,
    skeletonNodeAccess: new WatchableValue<SkeletonNodeAccess | undefined>(
      undefined,
    ),
    getSkeletonSourceCount: () => 0,
    spatiallyIndexedSkeletonLayer: new WatchableValue<
      SpatiallyIndexedSkeletonLayer | undefined
    >(undefined),
  });
  return { connection, overlaySegments, spatialSkeletonEditSession };
}

describe("SkeletonSourceConnection", () => {
  it("only a change to a different skeleton source forgets loaded skeletons", () => {
    const { connection, spatialSkeletonEditSession, overlaySegments } =
      makeConnection();
    const firstSource = {} as MultiscaleSpatiallyIndexedSkeletonSource;
    const secondSource = {} as MultiscaleSpatiallyIndexedSkeletonSource;
    const loadSkeleton = () =>
      spatialSkeletonEditSession.replaceCachedSegmentSnapshots([
        [11n, [{ nodeId: 7n, segmentId: 11n, position: [1, 2, 3] }]],
      ]);

    connection.sourceChanged(firstSource);
    loadSkeleton();
    connection.sourceChanged(firstSource);
    expect(spatialSkeletonEditSession.getCachedNode(7n)).toBeDefined();
    expect(overlaySegments.clear).not.toHaveBeenCalled();

    connection.sourceChanged(secondSource);
    expect(spatialSkeletonEditSession.getCachedNode(7n)).toBeUndefined();
    expect(overlaySegments.clear).toHaveBeenCalledOnce();

    loadSkeleton();
    connection.sourceChanged(undefined);
    expect(spatialSkeletonEditSession.getCachedNode(7n)).toBeUndefined();
  });
});
