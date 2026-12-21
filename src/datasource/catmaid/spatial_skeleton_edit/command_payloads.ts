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
 * @file Defines the payload of each CATMAID edit command and rejects a payload
 * that does not match it.
 */

import type { SkeletonNode, SkeletonVector } from "#src/skeleton/api.js";

export interface CatmaidSpatialSkeletonAddNodeCommandOptions {
  readonly skeletonId: bigint;
  readonly parentNodeId: bigint | undefined;
  readonly positionInModelSpace: SkeletonVector;
}

export interface CatmaidSpatialSkeletonInsertNodeCommandOptions {
  readonly skeletonId: bigint;
  readonly parentNodeId: bigint;
  readonly positionInModelSpace: SkeletonVector;
  readonly childNodeIds: readonly bigint[];
}

export interface CatmaidSpatialSkeletonMoveNodeCommandOptions {
  readonly node: SkeletonNode;
  readonly nextPositionInModelSpace: SkeletonVector;
}

export interface CatmaidSpatialSkeletonNodeDescriptionCommandOptions {
  readonly node: SkeletonNode;
  readonly nextDescription?: string;
}

export interface CatmaidSpatialSkeletonNodeTrueEndCommandOptions {
  readonly node: SkeletonNode;
  readonly nextIsTrueEnd: boolean;
}

export interface CatmaidSpatialSkeletonNodeRadiusCommandOptions {
  readonly node: SkeletonNode;
  readonly nextRadius: number;
}

export interface CatmaidSpatialSkeletonNodeConfidenceCommandOptions {
  readonly node: SkeletonNode;
  readonly nextConfidence: number;
}

export type CatmaidSpatialSkeletonNodeReference = Pick<
  SkeletonNode,
  "nodeId" | "segmentId" | "parentNodeId"
> &
  Partial<Pick<SkeletonNode, "position">>;

export interface CatmaidSpatialSkeletonMergeEndpoint {
  readonly nodeId: bigint;
  readonly segmentId: bigint;
  readonly position?: SkeletonVector;
}

export interface CatmaidSpatialSkeletonMergeCommandPayload {
  readonly firstNode: CatmaidSpatialSkeletonMergeEndpoint;
  readonly secondNode: CatmaidSpatialSkeletonMergeEndpoint;
}

export type CatmaidSpatialSkeletonCommandPayload =
  | {
      readonly operation: "add-node";
      readonly options: CatmaidSpatialSkeletonAddNodeCommandOptions;
    }
  | {
      readonly operation: "insert-node";
      readonly options: CatmaidSpatialSkeletonInsertNodeCommandOptions;
    }
  | {
      readonly operation: "move-node";
      readonly options: CatmaidSpatialSkeletonMoveNodeCommandOptions;
    }
  | {
      readonly operation: "delete-node";
      readonly node: SkeletonNode;
    }
  | {
      readonly operation: "reroot";
      readonly node: CatmaidSpatialSkeletonNodeReference;
    }
  | {
      readonly operation: "split";
      readonly node: CatmaidSpatialSkeletonNodeReference;
    }
  | {
      readonly operation: "description";
      readonly options: CatmaidSpatialSkeletonNodeDescriptionCommandOptions;
    }
  | {
      readonly operation: "true-end";
      readonly options: CatmaidSpatialSkeletonNodeTrueEndCommandOptions;
    }
  | {
      readonly operation: "radius";
      readonly options: CatmaidSpatialSkeletonNodeRadiusCommandOptions;
    }
  | {
      readonly operation: "confidence";
      readonly options: CatmaidSpatialSkeletonNodeConfidenceCommandOptions;
    }
  | {
      readonly operation: "merge";
      readonly options: CatmaidSpatialSkeletonMergeCommandPayload;
    };

function isFiniteNumber(value: number | undefined) {
  return typeof value === "number" && Number.isFinite(value);
}

function isId(value: bigint | undefined) {
  return typeof value === "bigint";
}

function isOptionalId(value: bigint | undefined) {
  return value === undefined || isId(value);
}

function isSkeletonVector(value: object | undefined): value is SkeletonVector {
  // Coordinates are checked where they are used, not here.
  return value !== undefined;
}

function isSkeletonNodePayload(
  value: object | undefined,
): value is SkeletonNode {
  if (value === undefined) return false;
  const candidate = value as {
    nodeId?: bigint;
    segmentId?: bigint;
    position?: object;
    parentNodeId?: bigint;
    attributes?: object;
    description?: string;
  };
  return (
    isId(candidate.nodeId) &&
    isId(candidate.segmentId) &&
    isSkeletonVector(candidate.position) &&
    isOptionalId(candidate.parentNodeId) &&
    (candidate.attributes === undefined ||
      (typeof candidate.attributes === "object" &&
        candidate.attributes !== null)) &&
    (candidate.description === undefined ||
      typeof candidate.description === "string")
  );
}

function isCatmaidMergeEndpoint(
  value: object | undefined,
): value is CatmaidSpatialSkeletonMergeEndpoint {
  if (value === undefined) return false;
  const candidate = value as {
    nodeId?: bigint;
    segmentId?: bigint;
    position?: object;
  };
  return (
    isId(candidate.nodeId) &&
    isId(candidate.segmentId) &&
    (candidate.position === undefined || isSkeletonVector(candidate.position))
  );
}

function requireCatmaidCommandPayload<T extends object>(
  payload: object,
  label: string,
  isValid: (payload: object) => payload is T,
) {
  if (!isValid(payload)) {
    throw new Error(`CATMAID ${label} command received an invalid payload.`);
  }
  return payload;
}

export function requireCatmaidAddNodeCommandOptions(payload: object) {
  return requireCatmaidCommandPayload(
    payload,
    "add-node",
    (candidate): candidate is CatmaidSpatialSkeletonAddNodeCommandOptions => {
      const options = candidate as {
        skeletonId?: bigint;
        parentNodeId?: bigint;
        positionInModelSpace?: object;
      };
      return (
        isId(options.skeletonId) &&
        isOptionalId(options.parentNodeId) &&
        isSkeletonVector(options.positionInModelSpace)
      );
    },
  );
}

export function requireCatmaidInsertNodeCommandOptions(
  payload: object,
): CatmaidSpatialSkeletonInsertNodeCommandOptions {
  const options = requireCatmaidAddNodeCommandOptions(
    payload,
  ) as Partial<CatmaidSpatialSkeletonInsertNodeCommandOptions>;
  if (
    options.parentNodeId === undefined ||
    !Array.isArray(options.childNodeIds) ||
    options.childNodeIds.length === 0 ||
    !options.childNodeIds.every(isId) ||
    new Set(options.childNodeIds).size !== options.childNodeIds.length
  ) {
    throw new Error("CATMAID insert-node command received an invalid payload.");
  }
  return options as CatmaidSpatialSkeletonInsertNodeCommandOptions;
}

export function requireCatmaidMoveNodeCommandOptions(payload: object) {
  return requireCatmaidCommandPayload(
    payload,
    "move-node",
    (candidate): candidate is CatmaidSpatialSkeletonMoveNodeCommandOptions => {
      const options = candidate as {
        node?: object;
        nextPositionInModelSpace?: object;
      };
      return (
        isSkeletonNodePayload(options.node) &&
        isSkeletonVector(options.nextPositionInModelSpace)
      );
    },
  );
}

export function requireCatmaidDeleteNodeCommandPayload(payload: object) {
  return requireCatmaidCommandPayload(
    payload,
    "delete-node",
    isSkeletonNodePayload,
  );
}

export function requireCatmaidNodeDescriptionCommandOptions(payload: object) {
  return requireCatmaidCommandPayload(
    payload,
    "node-description",
    (
      candidate,
    ): candidate is CatmaidSpatialSkeletonNodeDescriptionCommandOptions => {
      const options = candidate as {
        node?: object;
        nextDescription?: string;
      };
      return (
        isSkeletonNodePayload(options.node) &&
        (options.nextDescription === undefined ||
          typeof options.nextDescription === "string")
      );
    },
  );
}

export function requireCatmaidNodeTrueEndCommandOptions(payload: object) {
  return requireCatmaidCommandPayload(
    payload,
    "node-true-end",
    (
      candidate,
    ): candidate is CatmaidSpatialSkeletonNodeTrueEndCommandOptions => {
      const options = candidate as {
        node?: object;
        nextIsTrueEnd?: boolean;
      };
      return (
        isSkeletonNodePayload(options.node) &&
        typeof options.nextIsTrueEnd === "boolean"
      );
    },
  );
}

export function requireCatmaidNodeRadiusCommandOptions(payload: object) {
  return requireCatmaidCommandPayload(
    payload,
    "node-radius",
    (
      candidate,
    ): candidate is CatmaidSpatialSkeletonNodeRadiusCommandOptions => {
      const options = candidate as {
        node?: object;
        nextRadius?: number;
      };
      return (
        isSkeletonNodePayload(options.node) &&
        isFiniteNumber(options.nextRadius)
      );
    },
  );
}

export function requireCatmaidNodeConfidenceCommandOptions(payload: object) {
  return requireCatmaidCommandPayload(
    payload,
    "node-confidence",
    (
      candidate,
    ): candidate is CatmaidSpatialSkeletonNodeConfidenceCommandOptions => {
      const options = candidate as {
        node?: object;
        nextConfidence?: number;
      };
      return (
        isSkeletonNodePayload(options.node) &&
        isFiniteNumber(options.nextConfidence)
      );
    },
  );
}

export function requireCatmaidNodeReferenceCommandPayload(
  payload: object,
  label: "reroot" | "split",
) {
  return requireCatmaidCommandPayload(
    payload,
    label,
    (candidate): candidate is CatmaidSpatialSkeletonNodeReference => {
      const node = candidate as {
        nodeId?: bigint;
        segmentId?: bigint;
        parentNodeId?: bigint;
        position?: object;
      };
      return (
        isId(node.nodeId) &&
        isId(node.segmentId) &&
        isOptionalId(node.parentNodeId) &&
        (node.position === undefined || isSkeletonVector(node.position))
      );
    },
  );
}

export function requireCatmaidMergeCommandPayload(payload: object) {
  return requireCatmaidCommandPayload(
    payload,
    "merge",
    (candidate): candidate is CatmaidSpatialSkeletonMergeCommandPayload => {
      const options = candidate as {
        firstNode?: object;
        secondNode?: object;
      };
      return (
        isCatmaidMergeEndpoint(options.firstNode) &&
        isCatmaidMergeEndpoint(options.secondNode)
      );
    },
  );
}
