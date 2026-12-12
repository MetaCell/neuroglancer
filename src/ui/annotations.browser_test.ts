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
import { VirtualList } from "#src/widget/virtual_list.js";
import "#src/ui/annotations.css";

function makeAnnotationList(length: number) {
  const list = new VirtualList({
    source: {
      length,
      render(index) {
        const row = document.createElement("div");
        row.className = "neuroglancer-annotation-list-entry";
        row.textContent = `Annotation ${index}`;
        return row;
      },
    },
  });
  list.element.classList.add("neuroglancer-annotation-list");
  return list;
}

describe("annotation list", () => {
  it("shows the last annotation in full when scrolled to the end", async () => {
    const panel = document.createElement("div");
    panel.style.cssText =
      "display: flex; flex-direction: column; height: 200px; width: 300px";
    const list = makeAnnotationList(30);
    panel.appendChild(list.element);
    document.body.appendChild(panel);

    try {
      await expect
        .poll(() => list.element.scrollHeight)
        .toBeGreaterThan(list.element.clientHeight);
      list.element.scrollTop = list.element.scrollHeight;
      await expect
        .poll(() => list.element.textContent)
        .toContain("Annotation 29");
      await new Promise((resolve) => requestAnimationFrame(resolve));

      const lastRow = list.getItemElement(29)!;
      expect(lastRow.getBoundingClientRect().bottom).toBeLessThanOrEqual(
        list.element.getBoundingClientRect().bottom,
      );
    } finally {
      list.dispose();
      panel.remove();
    }
  });
});
