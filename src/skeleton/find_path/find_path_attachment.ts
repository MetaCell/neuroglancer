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
 * @file Attaches Find Path to one loaded spatial skeleton subsource and shows
 * its annotations as a white annotation layer.
 */

import {
  AnnotationDisplayState,
  AnnotationLayerState,
} from "#src/annotation/annotation_layer_state.js";
import { LocalAnnotationSource } from "#src/annotation/index.js";
import type { LoadedDataSubsource } from "#src/layer/layer_data_source.js";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { RenderLayerRole } from "#src/renderlayer.js";
import { SpatialSkeletonDataSourceState } from "#src/skeleton/find_path/find_path.js";
import { SPATIAL_SKELETON_FIND_PATH_ASSOCIATED_SEGMENTS_RELATIONSHIP } from "#src/skeleton/find_path/find_path_annotations.js";
import { SpatialSkeletonFindPath } from "#src/skeleton/find_path/spatial_skeleton_find_path.js";
import { TrackableBoolean } from "#src/trackable_boolean.js";
import { WatchableValue } from "#src/trackable_value.js";

const SPATIAL_SKELETON_FIND_PATH_SUBSUBSOURCE_ID = "spatialSkeletonFindPath";

function makeSpatialSkeletonFindPathAnnotationLayerState(
  layer: SegmentationUserLayer,
  loadedSubsource: LoadedDataSubsource,
) {
  const annotationSource = new LocalAnnotationSource(
    loadedSubsource.loadedDataSource.transform,
    new WatchableValue([]),
    [SPATIAL_SKELETON_FIND_PATH_ASSOCIATED_SEGMENTS_RELATIONSHIP],
  );
  const displayState = new AnnotationDisplayState();
  displayState.color.value.set([1, 1, 1]);
  displayState.relationshipStates.set(
    SPATIAL_SKELETON_FIND_PATH_ASSOCIATED_SEGMENTS_RELATIONSHIP,
    {
      segmentationState: new WatchableValue(layer.displayState),
      showMatches: new TrackableBoolean(false),
    },
  );
  const annotationLayerState = new AnnotationLayerState({
    localPosition: layer.localPosition,
    transform: loadedSubsource.getRenderLayerTransform(),
    source: annotationSource,
    displayState,
    dataSource: loadedSubsource.loadedDataSource.layerDataSource,
    subsourceIndex: loadedSubsource.subsourceIndex,
    subsourceId: loadedSubsource.subsourceEntry.id,
    subsubsourceId: SPATIAL_SKELETON_FIND_PATH_SUBSUBSOURCE_ID,
    role: RenderLayerRole.ANNOTATION,
  });
  annotationLayerState.registerDisposer(displayState);
  return annotationLayerState;
}

export function attachFindPath(
  layer: SegmentationUserLayer,
  loadedSubsource: LoadedDataSubsource,
) {
  const { activated } = loadedSubsource;
  const dataSourceState = loadedSubsource.loadedDataSource.dataSource.state;
  if (
    activated === undefined ||
    !(dataSourceState instanceof SpatialSkeletonDataSourceState)
  ) {
    return;
  }
  const annotationLayerState = activated.registerDisposer(
    makeSpatialSkeletonFindPathAnnotationLayerState(layer, loadedSubsource),
  );
  layer.addAnnotationLayerState(annotationLayerState, loadedSubsource);
  const findPath = activated.registerDisposer(
    new SpatialSkeletonFindPath({
      state: dataSourceState.findPathState,
      annotationLayerState,
      navigator: layer.skeletonNodeSelection.navigator,
      skeletonStore: layer.skeletonStore,
    }),
  );
  layer.skeletonSourceConnection.attachFindPath(findPath, activated);
}
