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
 * @file Registers the viewer commands that navigate from the selected skeleton
 * node.
 */

import type { UserLayer } from "#src/layer/index.js";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { SkeletonNavigation } from "#src/skeleton/navigation.js";
import { StatusMessage } from "#src/status.js";
import { ActionCommand } from "#src/ui/command.js";
import { RefCounted } from "#src/util/disposable.js";
import { registerActionListener } from "#src/util/event_action_map.js";
import type { Viewer } from "#src/viewer.js";

type SkeletonNodeViewer = Pick<
  Viewer,
  | "commandRegistry"
  | "element"
  | "layerManager"
  | "selectedLayer"
  | "selectionDetailsState"
  | "registerDisposer"
>;

type SkeletonNodeCommandLayer = Pick<
  SegmentationUserLayer,
  "skeletonNodeSelection" | "skeletonSourceConnection"
>;

function isSkeletonNodeCommandLayer(
  layer: UserLayer | null | undefined,
): layer is UserLayer & SkeletonNodeCommandLayer {
  return (
    layer != null &&
    ("skeletonSourceConnection" satisfies keyof SkeletonNodeCommandLayer) in
      layer
  );
}

interface SkeletonNodeCommandDefinition {
  readonly id: string;
  readonly label: string;
  readonly run: (
    layer: SkeletonNodeCommandLayer,
    viewer: SkeletonNodeViewer,
  ) => void | Promise<unknown>;
}

function defineNavigation(
  id: string,
  label: string,
  navigation: SkeletonNavigation,
): SkeletonNodeCommandDefinition {
  return {
    id,
    label,
    run: (layer) => layer.skeletonNodeSelection.navigate(navigation),
  };
}

const COMMAND_DEFINITIONS: readonly SkeletonNodeCommandDefinition[] = [
  defineNavigation(
    "skeleton-go-root",
    "Skeleton: Go to Root Node",
    SkeletonNavigation.ROOT,
  ),
  defineNavigation(
    "skeleton-go-parent",
    "Skeleton: Go to Parent Node",
    SkeletonNavigation.PARENT,
  ),
  defineNavigation(
    "skeleton-go-child",
    "Skeleton: Go to Child Node",
    SkeletonNavigation.CHILD,
  ),
  defineNavigation(
    "skeleton-go-branch-start",
    "Skeleton: Go to Branch Start Node",
    SkeletonNavigation.BRANCH_START,
  ),
  defineNavigation(
    "skeleton-go-branch-end",
    "Skeleton: Go to Branch End Node",
    SkeletonNavigation.BRANCH_END,
  ),
  defineNavigation(
    "skeleton-cycle-branches",
    "Skeleton: Cycle Through Level Nodes",
    SkeletonNavigation.NEXT_LEVEL_NODE,
  ),
  defineNavigation(
    "skeleton-go-unfinished-branch",
    "Skeleton: Go to Nearest Unfinished End Node",
    SkeletonNavigation.NEAREST_OPEN_LEAF,
  ),
];

/**
 * Registers the commands that act on the selected skeleton node. Each command
 * acts on the one visible skeleton layer that supports it. When several do, it
 * acts on the selected layer only if that layer is one of them.
 */
export function bindSkeletonNodeCommands(viewer: SkeletonNodeViewer): void {
  viewer.registerDisposer(new SkeletonNodeCommands(viewer));
}

class SkeletonNodeCommands extends RefCounted {
  private readonly enabledUpdaters: (() => void)[] = [];

  constructor(private readonly viewer: SkeletonNodeViewer) {
    super();
    for (const definition of COMMAND_DEFINITIONS) {
      const command = new ActionCommand(definition.id, definition.label);
      this.registerDisposer(viewer.commandRegistry.register(command));
      this.registerDisposer(
        registerActionListener(
          viewer.element,
          definition.id,
          () => void this.run(definition),
        ),
      );
      this.enabledUpdaters.push(() => {
        command.enabled = this.layersSupporting().length > 0;
      });
    }
    const updateEnabled = () => {
      for (const update of this.enabledUpdaters) update();
    };
    updateEnabled();
    this.registerDisposer(viewer.layerManager.layersChanged.add(updateEnabled));
    this.registerDisposer(
      viewer.layerManager.readyStateChanged.add(updateEnabled),
    );
  }

  private layersSupporting(): (UserLayer & SkeletonNodeCommandLayer)[] {
    const layers: (UserLayer & SkeletonNodeCommandLayer)[] = [];
    for (const managedLayer of this.viewer.layerManager.managedLayers) {
      const { layer } = managedLayer;
      if (
        managedLayer.visible &&
        isSkeletonNodeCommandLayer(layer) &&
        layer.skeletonSourceConnection.getInspectionDisabledReason() ===
          undefined
      ) {
        layers.push(layer);
      }
    }
    return layers;
  }

  private targetLayer(): SkeletonNodeCommandLayer | undefined {
    const supportingLayers = this.layersSupporting();
    if (supportingLayers.length === 1) return supportingLayers[0];
    const selected = this.viewer.selectedLayer.layer?.layer;
    return supportingLayers.find((layer) => layer === selected);
  }

  private async run(definition: SkeletonNodeCommandDefinition): Promise<void> {
    const layer = this.targetLayer();
    if (layer === undefined) {
      StatusMessage.showTemporaryMessage(
        "Select a visible skeleton layer that supports this command.",
      );
      return;
    }
    await definition.run(layer, this.viewer);
  }
}
