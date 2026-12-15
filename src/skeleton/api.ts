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
 * @file Defines the contract of a skeleton datasource: nodes and edges.
 */

// One number per dimension of the model space, in its units, such as a position or a chunk size.
export type SkeletonVector = ArrayLike<number>;
// Keyed by vertex attribute id. Each value has one number per component.
export type SkeletonNodeAttributes = Readonly<
  Record<string, ArrayLike<number>>
>;

export enum KnownSkeletonNodeAttribute {
  RADIUS = "radius",
  CONFIDENCE_PERCENT = "confidence",
  // On a leaf where the branch is confirmed to end.
  IS_TRUE_END = "true_end",
}

export interface SkeletonNode {
  readonly nodeId: bigint;
  readonly segmentId: bigint;
  readonly position: SkeletonVector;
  readonly parentNodeId?: bigint;
  readonly attributes?: SkeletonNodeAttributes;
  readonly description?: string;
}

export interface SkeletonEdge {
  readonly firstNodeId: bigint;
  readonly secondNodeId: bigint;
}
