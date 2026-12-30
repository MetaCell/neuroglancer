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
 * @file Sends each CATMAID edit request through the CATMAID client and
 * classifies its failure as not started, rejected or indeterminate. Its edit
 * request scope is one CATMAID server and project.
 */

import type {
  CatmaidAddNodeResult,
  CatmaidClient,
  CatmaidDescriptionUpdateResult,
  CatmaidInsertNodeResult,
  CatmaidMergeResult,
  CatmaidSplitResult,
} from "#src/datasource/catmaid/api.js";
import {
  CatmaidEditNotSentError,
  CatmaidNotFoundError,
} from "#src/datasource/catmaid/api.js";
import type { SkeletonVector } from "#src/skeleton/api.js";
import type {
  SpatialSkeletonEditRequestAdapter,
  SpatialSkeletonEditRequestFailureDisposition,
} from "#src/skeleton/edit_queue/api.js";
import { SpatialSkeletonEditConflictError } from "#src/skeleton/edit_queue/api.js";
import { HttpError } from "#src/util/http_request.js";

export interface CatmaidSpatialSkeletonAddNodeRequest {
  readonly position: SkeletonVector;
  readonly parentNodeId?: bigint;
}

export interface CatmaidSpatialSkeletonInsertNodeRequest {
  readonly position: SkeletonVector;
  readonly parentNodeId: bigint;
  readonly childNodeIds: readonly bigint[];
}

export interface CatmaidSpatialSkeletonMoveNodeRequest {
  readonly nodeId: bigint;
  readonly position: SkeletonVector;
}

export interface CatmaidSpatialSkeletonDeleteNodeRequest {
  readonly nodeId: bigint;
}

export interface CatmaidSpatialSkeletonSplitRequest {
  readonly nodeId: bigint;
}

export interface CatmaidSpatialSkeletonMergeRequest {
  readonly fromNodeId: bigint;
  readonly toNodeId: bigint;
}

export interface CatmaidSpatialSkeletonRerootRequest {
  readonly nodeId: bigint;
}

export interface CatmaidSpatialSkeletonDescriptionUpdateRequest {
  readonly nodeId: bigint;
  readonly description: string;
  readonly previousDescription: string | undefined;
  /** Adds the true-end label, for a restored node. */
  readonly isTrueEnd: boolean;
}

export interface CatmaidSpatialSkeletonTrueEndUpdateRequest {
  readonly nodeId: bigint;
  readonly isTrueEnd: boolean;
}

export interface CatmaidSpatialSkeletonRadiusUpdateRequest {
  readonly nodeId: bigint;
  readonly radius: number;
}

export interface CatmaidSpatialSkeletonConfidenceUpdateRequest {
  readonly nodeId: bigint;
  readonly confidence: number;
}

/** Leaves out transport flags such as `nocheck`, which the CATMAID client sets. */
export interface CatmaidEditRequestMap {
  "add-node": {
    request: CatmaidSpatialSkeletonAddNodeRequest;
    result: CatmaidAddNodeResult;
  };
  "insert-node": {
    request: CatmaidSpatialSkeletonInsertNodeRequest;
    result: CatmaidInsertNodeResult;
  };
  "move-node": {
    request: CatmaidSpatialSkeletonMoveNodeRequest;
    result: void;
  };
  "delete-node": {
    request: CatmaidSpatialSkeletonDeleteNodeRequest;
    result: void;
  };
  reroot: {
    request: CatmaidSpatialSkeletonRerootRequest;
    result: void;
  };
  description: {
    request: CatmaidSpatialSkeletonDescriptionUpdateRequest;
    result: CatmaidDescriptionUpdateResult;
  };
  "true-end": {
    request: CatmaidSpatialSkeletonTrueEndUpdateRequest;
    result: void;
  };
  radius: {
    request: CatmaidSpatialSkeletonRadiusUpdateRequest;
    result: void;
  };
  confidence: {
    request: CatmaidSpatialSkeletonConfidenceUpdateRequest;
    result: void;
  };
  merge: {
    request: CatmaidSpatialSkeletonMergeRequest;
    result: CatmaidMergeResult;
  };
  split: {
    request: CatmaidSpatialSkeletonSplitRequest;
    result: CatmaidSplitResult;
  };
}

export type CatmaidEditRequestKind = keyof CatmaidEditRequestMap;

export type CatmaidEditRequest<
  TKind extends CatmaidEditRequestKind = CatmaidEditRequestKind,
> = {
  [K in TKind]: {
    readonly kind: K;
    readonly request: CatmaidEditRequestMap[K]["request"];
  } & (K extends "merge"
    ? { readonly inputSegmentIds: readonly [bigint, bigint] }
    : object);
}[TKind];

export type CatmaidEditRequestResult<
  TKind extends CatmaidEditRequestKind = CatmaidEditRequestKind,
> = CatmaidEditRequestMap[TKind]["result"];

export function getCatmaidEditPosition(
  position: SkeletonVector,
): readonly [number, number, number] {
  const value = Array.from(position, Number);
  return Object.freeze([value[0]!, value[1]!, value[2]!] as const);
}

export class CatmaidEditRequests implements SpatialSkeletonEditRequestAdapter<
  CatmaidEditRequest,
  CatmaidEditRequestResult
> {
  constructor(
    private readonly getClient: () => CatmaidClient,
    readonly editRequestScope: object,
  ) {}

  commit<TKind extends CatmaidEditRequestKind>(
    editRequest: CatmaidEditRequest<TKind>,
  ): Promise<CatmaidEditRequestResult<TKind>>;
  commit(editRequest: CatmaidEditRequest): Promise<CatmaidEditRequestResult> {
    const client = this.getClient();
    switch (editRequest.kind) {
      case "add-node": {
        const { position, parentNodeId } = editRequest.request;
        const [x, y, z] = getCatmaidEditPosition(position);
        return client.addNode(x, y, z, parentNodeId);
      }
      case "insert-node": {
        const { position, parentNodeId, childNodeIds } = editRequest.request;
        const [x, y, z] = getCatmaidEditPosition(position);
        return client.insertNode(x, y, z, parentNodeId, childNodeIds);
      }
      case "move-node": {
        const { nodeId, position } = editRequest.request;
        const [x, y, z] = getCatmaidEditPosition(position);
        return client.moveNode(nodeId, x, y, z);
      }
      case "delete-node":
        return client.deleteNode(editRequest.request.nodeId);
      case "reroot":
        return client.rerootSkeleton(editRequest.request.nodeId);
      case "description": {
        const { nodeId, description, previousDescription, isTrueEnd } =
          editRequest.request;
        return client.updateDescription(nodeId, description, {
          previousDescription,
          isTrueEnd,
        });
      }
      case "true-end": {
        const { nodeId, isTrueEnd } = editRequest.request;
        return client.toggleTrueEnd(nodeId, isTrueEnd);
      }
      case "radius": {
        const { nodeId, radius } = editRequest.request;
        return client.updateRadius(nodeId, radius);
      }
      case "confidence": {
        const { nodeId, confidence } = editRequest.request;
        return client.updateConfidence(nodeId, confidence);
      }
      case "merge": {
        const { fromNodeId, toNodeId } = editRequest.request;
        return client.mergeSkeletons(fromNodeId, toNodeId);
      }
      case "split":
        return client.splitSkeleton(editRequest.request.nodeId);
    }
  }

  classifyFailure(
    error: unknown,
  ): SpatialSkeletonEditRequestFailureDisposition {
    if (error instanceof CatmaidEditNotSentError) return "not-started";
    if (
      error instanceof SpatialSkeletonEditConflictError ||
      error instanceof CatmaidNotFoundError
    ) {
      return "rejected";
    }
    // Assumes CATMAID sets ATOMIC_REQUESTS, so a refused request saved nothing.
    if (
      error instanceof HttpError &&
      error.status >= 400 &&
      error.status < 500
    ) {
      return "rejected";
    }
    return "indeterminate";
  }
}
