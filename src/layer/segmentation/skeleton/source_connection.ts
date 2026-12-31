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

import type { SkeletonNodeAccess } from "#src/skeleton/navigation.js";
import type { WatchableValueInterface } from "#src/trackable_value.js";
import { RefCounted } from "#src/util/disposable.js";

export interface SkeletonSourceConnectionOptions {
  readonly skeletonNodeAccess: WatchableValueInterface<
    SkeletonNodeAccess | undefined
  >;
  readonly getSkeletonSourceCount: () => number;
}

export class SkeletonSourceConnection extends RefCounted {
  constructor(private readonly options: SkeletonSourceConnectionOptions) {
    super();
  }

  getInspectionDisabledReason(): string | undefined {
    if (this.options.skeletonNodeAccess.value !== undefined) return undefined;
    const sourceCount = this.options.getSkeletonSourceCount();
    return sourceCount > 1
      ? `Skeleton nodes cannot be listed because this layer has ${sourceCount} skeleton sources. Keep only one enabled in the Source tab.`
      : "This layer has no loaded skeleton source.";
  }
}
