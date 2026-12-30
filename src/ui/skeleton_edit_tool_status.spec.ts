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

import { getSpatialSkeletonMergeStatusText } from "#src/ui/skeleton_edit_tool_status.js";

describe("skeleton edit tool status", () => {
  it("asks to show a hidden merge anchor's skeleton, and offers Show in place of Select", () => {
    const canExitWithKey = true;
    const { status, actions } = getSpatialSkeletonMergeStatusText(
      "anchor-hidden",
      canExitWithKey,
    );

    expect(status).toBe("Merge · make the merge anchor's skeleton visible");
    expect(actions.map(({ label }) => label)).toEqual([
      "Show",
      "Exit merge",
      "Rotate/pan",
    ]);
  });
});
