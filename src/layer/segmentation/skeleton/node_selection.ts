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
 * @file Tracks the selected skeleton node through the viewer's selection state.
 */

import { debounce } from "lodash-es";
import type { UserLayer, UserLayerSelectionState } from "#src/layer/index.js";
import type { SegmentationLayerSelectionState } from "#src/layer/segmentation/index.js";
import type { RenderLayerTransform } from "#src/render_coordinate_transform.js";
import type { VisibleSegmentsState } from "#src/segmentation_display_state/base.js";
import {
  getVisibleObjectId,
  onTemporaryVisibleSegmentsStateChanged,
  onVisibleSegmentsStateChanged,
  Uint64MapEntry,
} from "#src/segmentation_display_state/base.js";
import {
  type SkeletonNavigation,
  SkeletonNavigator,
  type SkeletonNodeAccess,
} from "#src/skeleton/navigation.js";
import { StatusMessage } from "#src/status.js";
import {
  registerNested,
  WatchableValue,
  type WatchableValueInterface,
} from "#src/trackable_value.js";
import { gatherUpdate } from "#src/util/array.js";
import { RefCounted } from "#src/util/disposable.js";
import { parseUint64, verifyOptionalObjectProperty } from "#src/util/json.js";
import * as matrix from "#src/util/matrix.js";

function parseSelectionStateId(value: unknown) {
  try {
    return parseUint64(value);
  } catch {
    return undefined;
  }
}

// Node 0 is a valid node.
export function getNodeIdFromLayerSelectionState(
  state: { nodeId?: unknown; value?: unknown } | undefined,
) {
  const nodeId = state?.nodeId;
  return typeof nodeId === "bigint" ? nodeId : undefined;
}

// Longer than the interval at which hover updates an unpinned selection.
const HOVER_DWELL_MILLISECONDS = 200;

export interface SelectedSkeletonNodeInfo {
  readonly nodeId: bigint;
  readonly segmentId?: bigint;
}

type SkeletonNodeSelectionState = Pick<
  SegmentationLayerSelectionState,
  "nodeId" | "value"
>;

export interface SkeletonNodeSelectionOptions {
  readonly layer: UserLayer;
  readonly skeletonNodeAccess: WatchableValueInterface<
    SkeletonNodeAccess | undefined
  >;
  readonly segmentationGroupState: WatchableValueInterface<VisibleSegmentsState>;
}

export class SkeletonNodeSelection extends RefCounted {
  readonly navigator: SkeletonNavigator;
  private readonly selectedValue = new WatchableValue<
    SelectedSkeletonNodeInfo | undefined
  >(undefined);
  readonly selected: Readonly<
    WatchableValueInterface<SelectedSkeletonNodeInfo | undefined>
  > = this.selectedValue;
  private readonly inspectedSegmentIdValue = new WatchableValue<
    bigint | undefined
  >(undefined);
  /**
   * The selected segment, once the selection is pinned or hover stays on that segment.
   * Work in proportion to the size of a skeleton follows this, not the selection.
   */
  readonly inspectedSegmentId: Readonly<
    WatchableValueInterface<bigint | undefined>
  > = this.inspectedSegmentIdValue;
  private latestSegmentId: bigint | undefined;
  private readonly inspectLatestSegmentAfterDwell = this.registerCancellable(
    debounce(() => {
      this.inspectedSegmentIdValue.value = this.latestSegmentId;
    }, HOVER_DWELL_MILLISECONDS),
  );

  constructor(private readonly options: SkeletonNodeSelectionOptions) {
    super();
    const { layer } = options;
    this.navigator = new SkeletonNavigator(options.skeletonNodeAccess);
    const update = () => {
      this.updateSelected();
      this.updateInspectedSegment();
    };
    this.registerDisposer(
      layer.manager.root.selectionState.changed.add(update),
    );
    this.registerDisposer(
      registerNested((context, groupState) => {
        onVisibleSegmentsStateChanged(context, groupState, update);
        onTemporaryVisibleSegmentsStateChanged(context, groupState, update);
        update();
      }, options.segmentationGroupState),
    );
  }

  /** Returns the segment whose skeleton is drawn for the picked segment. */
  getSegmentId(state: { value?: unknown } | undefined): bigint | undefined {
    const value = state?.value;
    const pickedId =
      value instanceof Uint64MapEntry
        ? value.key
        : parseSelectionStateId(value);
    if (pickedId === undefined || pickedId === 0n) return undefined;
    return getVisibleObjectId(
      this.options.segmentationGroupState.value,
      pickedId,
    );
  }

  select(
    nodeId: bigint,
    node: { segmentId?: bigint; position?: ArrayLike<number> } = {},
  ): void {
    const { layer } = this.options;
    layer.manager.root.selectionState.captureSingleLayerState(
      layer,
      (state: UserLayerSelectionState & { nodeId?: bigint }) => {
        state.nodeId = nodeId;
        state.value = undefinedIfZero(node.segmentId);
        return true;
      },
      true,
      this.toGlobalPosition(node.position),
    );
  }

  navigate(navigation: SkeletonNavigation): void {
    const selected = this.selected.value;
    const result = this.navigator.navigate(navigation, {
      segmentId:
        this.getSegmentId(this.getLayerEntryState()) ?? selected?.segmentId,
      nodeId: selected?.nodeId,
    });
    if (typeof result === "number") {
      StatusMessage.showTemporaryMessage(
        this.navigator.describeFailure(navigation, result),
      );
      return;
    }
    this.select(result.nodeId, result);
    this.moveViewTo(result.position);
  }

  moveViewTo(modelPosition: ArrayLike<number>): void {
    const transform = this.getRenderLayerTransform();
    if (transform === undefined) return;
    this.options.layer.setLayerPosition(
      transform,
      transformModelPosition(transform, modelPosition),
    );
  }

  toGlobalPosition(
    modelPosition: ArrayLike<number> | undefined,
  ): Float32Array | undefined {
    if (modelPosition === undefined) return undefined;
    const transform = this.getRenderLayerTransform();
    if (transform === undefined) return undefined;
    const globalPosition =
      this.options.layer.manager.root.globalPosition.value.slice();
    gatherUpdate(
      globalPosition,
      transformModelPosition(transform, modelPosition),
      transform.globalToRenderLayerDimensions,
    );
    return globalPosition;
  }

  initializeSelectionState(state: SkeletonNodeSelectionState): void {
    state.nodeId = undefined;
  }

  resetSelectionState(state: SkeletonNodeSelectionState): void {
    state.nodeId = undefined;
  }

  copySelectionState(
    dest: SkeletonNodeSelectionState,
    source: SkeletonNodeSelectionState,
  ): void {
    dest.nodeId = source.nodeId;
  }

  restoreSelectionState(state: SkeletonNodeSelectionState, json: unknown) {
    try {
      state.nodeId = verifyOptionalObjectProperty(json, "nodeId", parseUint64);
    } catch {
      state.nodeId = undefined;
    }
  }

  writeSelectionState(
    state: SkeletonNodeSelectionState,
    json: Record<string, unknown>,
  ) {
    if (state.nodeId !== undefined) {
      json.nodeId = state.nodeId.toString();
    }
  }

  private getLayerEntry() {
    const { layer } = this.options;
    return layer.manager.root.selectionState.value?.layers.find(
      (entry) => entry.layer === layer,
    );
  }

  private getLayerEntryState(): SkeletonNodeSelectionState | undefined {
    return this.getLayerEntry()?.state as
      | SkeletonNodeSelectionState
      | undefined;
  }

  private getRenderLayerTransform() {
    const transform =
      this.options.skeletonNodeAccess.value?.displayState.transform.value;
    if (transform === undefined || transform.error !== undefined) {
      return undefined;
    }
    return transform;
  }

  private updateInspectedSegment() {
    const segmentId = this.getSegmentId(this.getLayerEntryState());
    const segmentChanged = segmentId !== this.latestSegmentId;
    this.latestSegmentId = segmentId;
    const { pin } = this.options.layer.manager.root.selectionState;
    if (pin.value || segmentId === this.inspectedSegmentIdValue.value) {
      this.inspectLatestSegmentAfterDwell.cancel();
      this.inspectedSegmentIdValue.value = segmentId;
    } else if (segmentChanged) {
      this.inspectLatestSegmentAfterDwell();
    }
  }

  private updateSelected() {
    const entryState = this.getLayerEntryState();
    const nodeId = getNodeIdFromLayerSelectionState(entryState);
    if (nodeId === undefined) {
      this.selectedValue.value = undefined;
      return;
    }
    const segmentId = this.getSegmentId(entryState);
    const previous = this.selectedValue.value;
    if (previous?.nodeId === nodeId && previous.segmentId === segmentId) {
      return;
    }
    this.selectedValue.value = { nodeId, segmentId };
  }
}

function undefinedIfZero(value: bigint | undefined) {
  return value === 0n ? undefined : value;
}

function transformModelPosition(
  transform: RenderLayerTransform,
  modelPosition: ArrayLike<number>,
) {
  const { rank } = transform;
  const paddedModelPosition = new Float32Array(rank);
  for (let i = 0; i < Math.min(modelPosition.length, rank); ++i) {
    paddedModelPosition[i] = Number(modelPosition[i]);
  }
  const layerPosition = new Float32Array(rank);
  matrix.transformPoint(
    layerPosition,
    transform.modelToRenderLayerTransform,
    rank + 1,
    paddedModelPosition,
    rank,
  );
  return layerPosition;
}
