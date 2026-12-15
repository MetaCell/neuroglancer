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

import { SkeletonNavigation } from "#src/skeleton/navigation.js";
import { CommandRegistry } from "#src/ui/command_registry.js";
import { bindSkeletonNodeCommands } from "#src/ui/skeleton_node_commands.js";
import { NullarySignal } from "#src/util/signal.js";

function makeSkeletonLayer(selectedNodeId: bigint) {
  const skeletonNodeSelection = {
    selected: { value: { nodeId: selectedNodeId, segmentId: 42n } },
    navigate: vi.fn(),
  };
  const skeletonSourceConnection = {
    getInspectionDisabledReason: () => undefined,
  };
  const layer = {
    skeletonNodeSelection,
    skeletonSourceConnection,
  };
  return { layer, skeletonNodeSelection };
}

function makeViewer(
  layers: object[],
  selectedLayer: object | undefined = undefined,
) {
  const layersChanged = new NullarySignal();
  const managedLayers = layers.map((layer) => ({ layer, visible: true }));
  const viewer = {
    commandRegistry: new CommandRegistry(),
    element: new EventTarget(),
    layerManager: {
      managedLayers,
      layersChanged,
      readyStateChanged: new NullarySignal(),
    },
    selectedLayer: {
      layer: selectedLayer === undefined ? undefined : { layer: selectedLayer },
    },
    selectionDetailsState: { value: undefined },
    registerDisposer: <T>(disposable: T) => disposable,
  };
  return { viewer, managedLayers, layersChanged };
}

describe("skeleton node commands", () => {
  it("offers skeleton commands only while a skeleton layer is visible", () => {
    const { viewer, managedLayers, layersChanged } = makeViewer([]);
    bindSkeletonNodeCommands(viewer as any);
    const goToParent = viewer.commandRegistry.get("skeleton-go-parent")!;
    expect(goToParent.enabled).toBe(false);

    managedLayers.push({ layer: makeSkeletonLayer(3n).layer, visible: true });
    layersChanged.dispatch();
    expect(goToParent.enabled).toBe(true);
  });

  it("moves to the parent of the selected node", () => {
    const { layer, skeletonNodeSelection } = makeSkeletonLayer(3n);
    const { viewer } = makeViewer([layer]);
    bindSkeletonNodeCommands(viewer as any);

    viewer.commandRegistry
      .get("skeleton-go-parent")!
      .invoke({ dispatchTarget: viewer.element });

    expect(skeletonNodeSelection.navigate).toHaveBeenCalledWith(
      SkeletonNavigation.PARENT,
    );
  });

  it("moves to the root when a key bound to skeleton-go-root is pressed", () => {
    const { layer, skeletonNodeSelection } = makeSkeletonLayer(3n);
    const { viewer } = makeViewer([layer]);
    bindSkeletonNodeCommands(viewer as any);

    viewer.element.dispatchEvent(
      new CustomEvent("action:skeleton-go-root", { detail: {} }),
    );

    expect(skeletonNodeSelection.navigate).toHaveBeenCalledWith(
      SkeletonNavigation.ROOT,
    );
  });

  it("acts on the selected layer when several skeleton layers are visible", () => {
    const first = makeSkeletonLayer(3n);
    const second = makeSkeletonLayer(3n);
    const { viewer } = makeViewer([first.layer, second.layer], second.layer);
    bindSkeletonNodeCommands(viewer as any);

    viewer.commandRegistry
      .get("skeleton-go-root")!
      .invoke({ dispatchTarget: viewer.element });

    expect(first.skeletonNodeSelection.navigate).not.toHaveBeenCalled();
    expect(second.skeletonNodeSelection.navigate).toHaveBeenCalledWith(
      SkeletonNavigation.ROOT,
    );
  });

  it("hides skeleton commands while the only skeleton layer is hidden", () => {
    const { viewer, managedLayers, layersChanged } = makeViewer([
      makeSkeletonLayer(3n).layer,
    ]);
    bindSkeletonNodeCommands(viewer as any);
    const goToParent = viewer.commandRegistry.get("skeleton-go-parent")!;
    expect(goToParent.enabled).toBe(true);

    managedLayers[0].visible = false;
    layersChanged.dispatch();
    expect(goToParent.enabled).toBe(false);
  });
});
