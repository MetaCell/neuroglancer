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

import { HashMapUint64 } from "#src/gpu_hash/hash_table.js";
import { SkeletonSegmentState } from "#src/skeleton/frontend.js";
import type { Uint64Set } from "#src/uint64_set.js";

export class SpatialSkeletonSegmentStates {
  readonly hashMap = new HashMapUint64();
  private excludedGeneration = Number.NaN;

  constructor(private readonly excludedFromChunks: Uint64Set) {}

  update() {
    const excludedGeneration = this.excludedFromChunks.hashTable.generation;
    if (excludedGeneration === this.excludedGeneration) return;
    this.excludedGeneration = excludedGeneration;
    const { hashMap } = this;
    hashMap.clear();
    for (const segmentId of this.excludedFromChunks) {
      hashMap.set(segmentId, BigInt(SkeletonSegmentState.EXCLUDED_FROM_CHUNKS));
    }
  }
}
