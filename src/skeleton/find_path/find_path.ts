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
 * @file Holds the saved Find Path state of one spatial skeleton datasource: the
 * two nodes that the path joins.
 */

import { RefCounted } from "#src/util/disposable.js";
import {
  parseUint64,
  verify3dVec,
  verifyObject,
  verifyObjectProperty,
  verifyOptionalObjectProperty,
} from "#src/util/json.js";
import { NullarySignal } from "#src/util/signal.js";
import type { Trackable } from "#src/util/trackable.js";

export interface SpatialSkeletonFindPathEndpoint {
  readonly nodeId: bigint;
  readonly segmentId: bigint;
  readonly position: Float32Array;
}

export interface SpatialSkeletonFindPathEndpointJson {
  nodeId: string;
  segmentId: string;
  position: number[];
}

export interface SpatialSkeletonFindPathStateJson {
  source?: SpatialSkeletonFindPathEndpointJson;
  target?: SpatialSkeletonFindPathEndpointJson;
}

export interface SpatialSkeletonDataSourceStateJson {
  findPath?: SpatialSkeletonFindPathStateJson;
}

function parseSkeletonId(value: unknown): bigint {
  const id = parseUint64(value);
  if (id === 0n) {
    throw new Error("Expected a nonzero ID, but received 0.");
  }
  return id;
}

function restoreEndpoint(value: unknown): SpatialSkeletonFindPathEndpoint {
  return {
    nodeId: verifyObjectProperty(value, "nodeId", parseSkeletonId),
    segmentId: verifyObjectProperty(value, "segmentId", parseSkeletonId),
    position: verifyObjectProperty(value, "position", verify3dVec),
  };
}

function endpointToJson(
  endpoint: SpatialSkeletonFindPathEndpoint,
): SpatialSkeletonFindPathEndpointJson {
  return {
    nodeId: endpoint.nodeId.toString(),
    segmentId: endpoint.segmentId.toString(),
    position: Array.from(endpoint.position),
  };
}

export class SpatialSkeletonFindPathState extends RefCounted {
  readonly changed = new NullarySignal();
  private sourceValue: SpatialSkeletonFindPathEndpoint | undefined;
  private targetValue: SpatialSkeletonFindPathEndpoint | undefined;

  get source() {
    return this.sourceValue;
  }

  get target() {
    return this.targetValue;
  }

  setSource(value: SpatialSkeletonFindPathEndpoint | undefined) {
    if (this.sourceValue === value) return;
    this.sourceValue = value;
    this.changed.dispatch();
  }

  setTarget(value: SpatialSkeletonFindPathEndpoint | undefined) {
    if (this.targetValue === value) return;
    this.targetValue = value;
    this.changed.dispatch();
  }

  setEndpoints(
    source: SpatialSkeletonFindPathEndpoint | undefined,
    target: SpatialSkeletonFindPathEndpoint | undefined,
  ) {
    if (this.sourceValue === source && this.targetValue === target) return;
    this.sourceValue = source;
    this.targetValue = target;
    this.changed.dispatch();
  }

  clear() {
    if (this.sourceValue === undefined && this.targetValue === undefined) {
      return;
    }
    this.sourceValue = undefined;
    this.targetValue = undefined;
    this.changed.dispatch();
  }

  toJSON(): SpatialSkeletonFindPathStateJson | undefined {
    const { source, target } = this;
    if (source === undefined && target === undefined) return undefined;
    return {
      source: source === undefined ? undefined : endpointToJson(source),
      target: target === undefined ? undefined : endpointToJson(target),
    };
  }

  restoreState(value: unknown) {
    if (value === undefined) {
      this.clear();
      return;
    }
    const objectValue = verifyObject(value);
    const source = verifyOptionalObjectProperty(
      objectValue,
      "source",
      restoreEndpoint,
    );
    const target = verifyOptionalObjectProperty(
      objectValue,
      "target",
      restoreEndpoint,
    );
    this.sourceValue = source;
    this.targetValue = target;
    this.changed.dispatch();
  }
}

export class SpatialSkeletonDataSourceState
  extends RefCounted
  implements Trackable
{
  readonly changed = new NullarySignal();
  readonly findPathState = this.registerDisposer(
    new SpatialSkeletonFindPathState(),
  );

  constructor(value?: unknown) {
    super();
    this.registerDisposer(
      this.findPathState.changed.add(this.changed.dispatch),
    );
    if (value !== undefined) {
      this.restoreState(value);
    }
  }

  reset() {
    this.findPathState.clear();
  }

  toJSON(): SpatialSkeletonDataSourceStateJson | undefined {
    const findPath = this.findPathState.toJSON();
    return findPath === undefined ? undefined : { findPath };
  }

  restoreState(value: unknown) {
    const objectValue = verifyObject(value);
    verifyOptionalObjectProperty(objectValue, "findPath", (findPath) => {
      this.findPathState.restoreState(findPath);
    });
  }
}
