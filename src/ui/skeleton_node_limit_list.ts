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
 * @file Lists the skeletons that show less detail because the node limit is reached.
 */

import "#src/ui/skeleton_node_limit_list.css";
import type { SegmentationDisplayState } from "#src/segmentation_display_state/frontend.js";
import {
  bindSegmentListWidth,
  registerCallbackWhenSegmentationDisplayStateChanged,
  SegmentWidgetFactory,
} from "#src/segmentation_display_state/frontend.js";
import type { WatchableValueInterface } from "#src/trackable_value.js";
import { RefCounted } from "#src/util/disposable.js";

const MAX_ROWS = 100;

export class SkeletonNodeLimitList extends RefCounted {
  readonly element = document.createElement("details");
  private readonly summary = document.createElement("summary");
  private readonly rowContainer = document.createElement("div");
  private readonly hiddenRowCount = document.createElement("div");
  private readonly rows = new Map<bigint, HTMLElement>();
  private readonly rowFactory;

  constructor(
    displayState: SegmentationDisplayState,
    private readonly segmentIds: Readonly<
      WatchableValueInterface<readonly bigint[]>
    >,
  ) {
    super();
    this.rowFactory = SegmentWidgetFactory.make(
      displayState,
      /*includeUnmapped=*/ false,
    );
    const { element, rowContainer } = this;
    element.className = "neuroglancer-skeleton-node-limit";
    rowContainer.className = "neuroglancer-skeleton-node-limit-rows";
    const hint = document.createElement("div");
    hint.textContent = "Hide other skeletons to load these in full.";
    element.append(this.summary, rowContainer, this.hiddenRowCount, hint);
    this.registerDisposer(bindSegmentListWidth(displayState, rowContainer));
    this.registerDisposer(segmentIds.changed.add(() => this.update()));
    this.registerEventListener(element, "toggle", () => this.update());
    registerCallbackWhenSegmentationDisplayStateChanged(
      displayState,
      this,
      () => this.rowFactory.updateMany(this.rows.values()),
    );
    this.update();
  }

  private update() {
    const segmentIds = this.segmentIds.value;
    const { element, rows } = this;
    const count = segmentIds.length;
    element.hidden = count === 0;
    this.summary.textContent = `${count} skeleton${count === 1 ? " shows" : "s show"} less detail (node limit reached)`;
    const shownSegmentIds = element.open ? segmentIds.slice(0, MAX_ROWS) : [];
    const hiddenRowCount = count - shownSegmentIds.length;
    this.hiddenRowCount.hidden = hiddenRowCount === 0;
    this.hiddenRowCount.textContent = `and ${hiddenRowCount} more`;
    const previousRows = new Map(rows);
    rows.clear();
    for (const segmentId of shownSegmentIds) {
      rows.set(
        segmentId,
        previousRows.get(segmentId) ?? this.rowFactory.get(segmentId),
      );
    }
    this.rowContainer.replaceChildren(...rows.values());
  }
}
