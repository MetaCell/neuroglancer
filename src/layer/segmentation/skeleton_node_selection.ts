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
import { Uint64MapEntry } from "#src/segmentation_display_state/base.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import {
  type SkeletonNavigation,
  SkeletonNavigator,
  type SkeletonNodeAccess,
} from "#src/skeleton/navigation.js";
import { StatusMessage } from "#src/status.js";
import {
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

export function getSegmentIdFromLayerSelectionValue(
  state: { nodeId?: unknown; value?: unknown } | undefined,
) {
  const value = state?.value;
  // A merged segment's members keep their own skeletons, so the picked id is the lookup key.
  const segmentId =
    value instanceof Uint64MapEntry ? value.key : parseSelectionStateId(value);
  return segmentId === 0n ? undefined : segmentId;
}

function positionsEqual(
  a: Float32Array | undefined,
  b: Float32Array | undefined,
) {
  if (a === b) return true;
  if (a === undefined || b === undefined || a.length !== b.length) return false;
  for (let i = 0; i < a.length; ++i) if (a[i] !== b[i]) return false;
  return true;
}

// Longer than the interval at which hover updates an unpinned selection.
const HOVER_DWELL_MILLISECONDS = 200;

export type SkeletonSelectionPin = boolean | "toggle" | "force-unpin";

export interface SelectedSkeletonNodeInfo {
  readonly nodeId: bigint;
  readonly segmentId?: bigint;
  readonly position?: Float32Array;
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
  private knownPosition:
    | { readonly nodeId: bigint; readonly position: Float32Array }
    | undefined;

  constructor(private readonly options: SkeletonNodeSelectionOptions) {
    super();
    const { layer } = options;
    this.navigator = new SkeletonNavigator(options.skeletonNodeAccess);
    this.registerDisposer(
      layer.manager.root.selectionState.changed.add(() => {
        this.updateSelected();
        this.updateInspectedSegment();
      }),
    );
    this.updateSelected();
    this.updateInspectedSegment();
  }

  select(
    nodeId: bigint,
    pin: SkeletonSelectionPin = false,
    node: { segmentId?: bigint; position?: ArrayLike<number> } = {},
  ): void {
    const segmentId = undefinedIfZero(node.segmentId);
    const position = node.position ?? this.getKnownPosition(nodeId);
    if (position !== undefined) {
      this.knownPosition = { nodeId, position: new Float32Array(position) };
    }
    this.captureState(
      (state) => {
        state.nodeId = nodeId;
        state.value = segmentId;
        return true;
      },
      pin,
      this.toGlobalPosition(position),
    );
  }

  clear(pin: SkeletonSelectionPin = false): void {
    this.captureState((state) => {
      state.nodeId = undefined;
      state.value = undefined;
      return true;
    }, pin);
  }

  navigate(navigation: SkeletonNavigation): void {
    const selected = this.selected.value;
    const result = this.navigator.navigate(navigation, {
      segmentId:
        getSegmentIdFromLayerSelectionValue(this.getLayerEntryState()) ??
        selected?.segmentId,
      nodeId: selected?.nodeId,
    });
    if (typeof result === "number") {
      StatusMessage.showTemporaryMessage(
        this.navigator.describeFailure(navigation, result),
      );
      return;
    }
    this.selectAndMoveTo(result, true);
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

  private selectAndMoveTo(
    node: Pick<SkeletonNode, "nodeId" | "segmentId" | "position"> | undefined,
    pin: boolean | "toggle" = this.options.layer.manager.root.selectionState.pin
      .value,
  ): boolean {
    if (node === undefined) {
      this.clear(pin);
      return false;
    }
    this.select(node.nodeId, pin, node);
    this.moveViewTo(node.position);
    return true;
  }

  private captureState(
    capture: (state: UserLayerSelectionState & { nodeId?: bigint }) => boolean,
    pin: SkeletonSelectionPin,
    globalPosition?: Float32Array,
  ) {
    const { layer } = this.options;
    const { selectionState } = layer.manager.root;
    if (pin === false && selectionState.pin.value) return;
    const state = {} as UserLayerSelectionState;
    layer.initializeSelectionState(state);
    if (!capture(state)) return;
    if (pin !== false) {
      selectionState.location.visible = true;
      if (pin === true) {
        selectionState.pin.value = true;
      } else if (pin === "toggle") {
        selectionState.pin.value = !selectionState.pin.value;
      } else {
        selectionState.pin.value = false;
      }
    }
    selectionState.value = {
      layers: [{ layer, state }],
      coordinateSpace: selectionState.coordinateSpace.value,
      position: globalPosition,
    };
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

  private getKnownPosition(nodeId: bigint) {
    const { knownPosition } = this;
    return knownPosition?.nodeId === nodeId
      ? knownPosition.position
      : undefined;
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
    const segmentId = getSegmentIdFromLayerSelectionValue(
      this.getLayerEntryState(),
    );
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
    const segmentId = getSegmentIdFromLayerSelectionValue(entryState);
    const position = this.getKnownPosition(nodeId);
    const previous = this.selectedValue.value;
    if (
      previous?.nodeId === nodeId &&
      previous.segmentId === segmentId &&
      positionsEqual(previous.position, position)
    ) {
      return;
    }
    this.selectedValue.value = { nodeId, segmentId, position };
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
