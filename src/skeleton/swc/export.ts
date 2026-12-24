/**
 * @license
 * Copyright 2026 Google Inc.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *      http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import type { SkeletonEdge, SkeletonNode } from "#src/skeleton/api.js";
import {
  serializeSwc,
  type SwcRow,
  type XYZ,
} from "#src/skeleton/swc/serialize.js";
import { bigintCompare } from "#src/util/bigint.js";
import { formatErrorMessage } from "#src/util/error.js";

export interface SwcNodeAttributes {
  readonly type: number;
  readonly radiusMicrometers: number;
}

export interface SwcExportOptions {
  readonly headers?: readonly string[];
  readonly resolveNodeAttributes?: (context: {
    readonly node: SkeletonNode;
    readonly defaults: SwcNodeAttributes;
    readonly parent: SwcNodeAttributes | undefined;
  }) => Partial<SwcNodeAttributes> | undefined;
}

export interface SwcSample {
  readonly node: SkeletonNode;
  readonly xyz: XYZ;
  readonly radiusMicrometers: number | undefined;
}

export interface SwcSnapshot {
  readonly samples: readonly SwcSample[];
  readonly loopEdges: readonly SkeletonEdge[];
  readonly parentsInferred: boolean;
}

function orderTree(snapshot: SwcSnapshot): SwcSample[] {
  if (snapshot.loopEdges.length !== 0) {
    throw new Error("Cannot export a skeleton with extra loop edges as SWC");
  }
  const byId = new Map<bigint, SwcSample>();
  const children = new Map<bigint, bigint[]>();
  let root: bigint | undefined;
  for (const sample of snapshot.samples) {
    const { node, xyz, radiusMicrometers } = sample;
    const { nodeId, parentNodeId } = node;
    if (
      typeof nodeId !== "bigint" ||
      (parentNodeId !== undefined && typeof parentNodeId !== "bigint")
    ) {
      throw new Error("SWC node and parent IDs must be bigint");
    }
    if (byId.has(nodeId)) {
      throw new Error(`Duplicate skeleton node ${nodeId}`);
    }
    if (parentNodeId === nodeId) {
      throw new Error(`Skeleton node ${nodeId} is its own parent`);
    }
    if (
      xyz?.length !== 3 ||
      !Number.isFinite(xyz[0]) ||
      !Number.isFinite(xyz[1]) ||
      !Number.isFinite(xyz[2])
    ) {
      throw new Error(`Invalid SWC coordinates for node ${nodeId}`);
    }
    if (
      radiusMicrometers !== undefined &&
      (!Number.isFinite(radiusMicrometers) || radiusMicrometers < 0)
    ) {
      throw new Error(`Invalid SWC radius for node ${nodeId}`);
    }
    byId.set(nodeId, sample);
    if (parentNodeId === undefined) {
      if (root !== undefined) {
        throw new Error("SWC export requires exactly one skeleton root");
      }
      root = nodeId;
    } else {
      let siblings = children.get(parentNodeId);
      if (siblings === undefined) {
        siblings = [];
        children.set(parentNodeId, siblings);
      }
      siblings.push(nodeId);
    }
  }
  for (const [parent, siblings] of children) {
    if (!byId.has(parent)) {
      throw new Error(
        `Skeleton node ${siblings[0]} has missing parent ${parent}`,
      );
    }
  }
  if (root === undefined) {
    throw new Error("SWC export requires a nonempty skeleton with one root");
  }

  const ordered: SwcSample[] = [];
  const stack = [root];
  while (stack.length !== 0) {
    const nodeId = stack.pop()!;
    ordered.push(byId.get(nodeId)!);
    const siblings = children.get(nodeId);
    if (siblings === undefined) continue;
    siblings.sort(bigintCompare);
    for (let i = siblings.length - 1; i >= 0; --i) {
      stack.push(siblings[i]);
    }
  }
  // Every indexed node has at most one parent, so reachability from the
  // unique root also rules out cycles and repeated visits.
  if (ordered.length !== byId.size) {
    throw new Error("Cannot export a disconnected or cyclic skeleton as SWC");
  }
  return ordered;
}

function copyNode(node: SkeletonNode): SkeletonNode {
  const { nodeId, segmentId, parentNodeId, position, attributes, description } =
    node;
  return Object.freeze({
    nodeId,
    segmentId,
    parentNodeId,
    description,
    labels:
      node.labels === undefined ? undefined : Object.freeze([...node.labels]),
    position: Object.freeze(Array.from(position)),
    attributes:
      attributes === undefined
        ? undefined
        : Object.freeze(
            Object.fromEntries(
              Object.entries(attributes).map(([key, values]) => [
                key,
                Object.freeze(Array.from(values)),
              ]),
            ),
          ),
  });
}

function resolveAttributes(
  resolver: NonNullable<SwcExportOptions["resolveNodeAttributes"]>,
  node: SkeletonNode,
  defaults: SwcNodeAttributes,
  parent: SwcNodeAttributes | undefined,
): SwcNodeAttributes {
  try {
    const result = resolver({ node, defaults, parent });
    if (result === undefined) return defaults;
    if (
      result === null ||
      typeof result !== "object" ||
      Object.prototype.toString.call(result) !== "[object Object]" ||
      ("then" in result && typeof result.then === "function")
    ) {
      // Handle rejections across realms without invoking a custom thenable.
      try {
        void Promise.prototype.then.call(result, undefined, () => undefined);
      } catch {
        // Non-promises fail the native brand check.
      }
      throw new Error("Expected synchronous SWC node attributes or undefined");
    }
    const {
      type = defaults.type,
      radiusMicrometers = defaults.radiusMicrometers,
    } = result;
    if (!Number.isSafeInteger(type) || type < 0) {
      throw new Error("SWC type must be a nonnegative safe integer");
    }
    if (!Number.isFinite(radiusMicrometers) || radiusMicrometers < 0) {
      throw new Error("SWC radius must be finite and nonnegative");
    }
    return Object.freeze({ type, radiusMicrometers });
  } catch (cause) {
    throw new Error(
      `Cannot resolve SWC attributes for node ${node.nodeId}: ${formatErrorMessage(cause)}`,
      { cause },
    );
  }
}

export function exportSwc(
  snapshot: SwcSnapshot,
  options?: SwcExportOptions,
): string {
  const ordered = orderTree(snapshot);
  const headers = ["Local skeleton snapshot", "Units: um"];
  if (snapshot.parentsInferred) headers.push("Parents inferred");
  if (
    ordered.some(({ radiusMicrometers }) => radiusMicrometers === undefined)
  ) {
    headers.push("Missing radius: 0 um");
  }
  if (options?.headers !== undefined) {
    if (!Array.isArray(options.headers)) {
      throw new Error("SWC headers must be an array of strings");
    }
    for (const header of options.headers) {
      if (typeof header !== "string") {
        throw new Error("SWC headers must be strings");
      }
      headers.push(header);
    }
  }

  const rowIds = new Map<bigint, number>();
  const rows = ordered.map(({ node, xyz, radiusMicrometers }, i): SwcRow => {
    const id = i + 1;
    rowIds.set(node.nodeId, id);
    const parent =
      node.parentNodeId === undefined ? -1 : rowIds.get(node.parentNodeId)!;
    return [id, 0, xyz[0], xyz[1], xyz[2], radiusMicrometers ?? 0, parent];
  });
  const resolver = options?.resolveNodeAttributes;
  if (resolver !== undefined) {
    // Capture every callback input before running caller code, including any
    // nested buffers owned by the skeleton cache. Plain export needs no copy.
    const nodes = ordered.map(({ node }) => copyNode(node));
    const resolved = new Map<bigint, SwcNodeAttributes>();
    for (let i = 0; i < nodes.length; ++i) {
      const node = nodes[i];
      const [id, type, x, y, z, radiusMicrometers, parentId] = rows[i];
      const defaults = Object.freeze({ type, radiusMicrometers });
      const parent =
        node.parentNodeId === undefined
          ? undefined
          : resolved.get(node.parentNodeId)!;
      const attributes = resolveAttributes(resolver, node, defaults, parent);
      resolved.set(node.nodeId, attributes);
      rows[i] = [
        id,
        attributes.type,
        x,
        y,
        z,
        attributes.radiusMicrometers,
        parentId,
      ];
    }
  }
  return serializeSwc(rows, headers);
}
