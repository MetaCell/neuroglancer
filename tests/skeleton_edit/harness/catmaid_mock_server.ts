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
 * @file Serves an in-memory stand-in for the CATMAID HTTP API on a loopback
 * port.
 */

import type { IncomingMessage, ServerResponse } from "node:http";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";

/** CATMAID units: coordinates/radius in nm, confidence from 1 through 5. */
export interface TestNode {
  id: number;
  parentId: number | null;
  skeletonId: number;
  x: number;
  y: number;
  z: number;
  radius: number;
  confidence: number;
  labels: string[];
}

export function makeCatmaidTestNodes(): TestNode[] {
  return [10, 20].flatMap((skeletonId, chain) =>
    [1, 2, 3].map((index) => ({
      id: (chain + 1) * 100 + index,
      parentId: index === 1 ? null : (chain + 1) * 100 + index - 1,
      skeletonId,
      x: index * 1000,
      y: 1000 + chain * 2000,
      z: 1000,
      radius: 40,
      confidence: 5,
      labels: [],
    })),
  );
}

const EDITION_TIME = "2026-01-01T00:00:00.000Z";

// Simulates neither CATMAID permissions nor the CATMAID write endpoints.
export async function startCatmaidMockServer() {
  let nodes = new Map<number, TestNode>();
  const unknownRequests: string[] = [];

  function reset(initialNodes = makeCatmaidTestNodes()) {
    nodes = new Map(
      initialNodes.map((node) => [node.id, structuredClone(node)]),
    );
    unknownRequests.length = 0;
    assertGraph();
  }

  function node(id: number): TestNode {
    const result = nodes.get(id);
    if (result === undefined) throw new Error(`Unknown node ${id}`);
    return result;
  }

  function skeleton(id: number): TestNode[] {
    return [...nodes.values()].filter((testNode) => testNode.skeletonId === id);
  }

  function assertGraph() {
    for (const skeletonId of new Set(
      [...nodes.values()].map((testNode) => testNode.skeletonId),
    )) {
      const members = skeleton(skeletonId);
      const roots = members.filter((testNode) => testNode.parentId === null);
      if (roots.length !== 1)
        throw new Error(`Skeleton ${skeletonId} has ${roots.length} roots`);
      for (const member of members) {
        const seen = new Set<number>();
        let current = member;
        while (current.parentId !== null) {
          if (seen.has(current.id))
            throw new Error("Cycle in test backend parent graph");
          seen.add(current.id);
          current = node(current.parentId);
          if (current.skeletonId !== skeletonId)
            throw new Error("Cross-skeleton parent link");
        }
      }
    }
  }

  function getLabels(members: TestNode[]) {
    const labels: Record<string, [number, string][]> = {};
    for (const member of members) {
      for (const label of member.labels) {
        (labels[label] ??= []).push([member.id, EDITION_TIME]);
      }
    }
    return labels;
  }

  function send(response: ServerResponse, status: number, value: unknown) {
    response.writeHead(status, { "Content-Type": "application/json" });
    response.end(JSON.stringify(value));
  }

  function handle(request: IncomingMessage, response: ServerResponse) {
    response.setHeader("Access-Control-Allow-Origin", "*");
    response.setHeader(
      "Access-Control-Allow-Headers",
      "Content-Type, X-Authorization, Authorization",
    );
    response.setHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
    response.setHeader("Cache-Control", "no-store");
    if (request.method === "OPTIONS") {
      response.writeHead(204).end();
      return;
    }
    const url = new URL(request.url ?? "/", "http://localhost");
    const path = url.pathname.replace(/^\/1\//, "").replace(/\/$/, "");
    if (request.method === "GET") {
      if (url.pathname === "/accounts/anonymous-api-token") {
        send(response, 200, { token: "local-test-token" });
        return;
      }
      if (path === "stacks") {
        send(response, 200, [{ id: 1 }]);
        return;
      }
      if (path === "stack/1/info") {
        send(response, 200, {
          dimension: { x: 10000, y: 10000, z: 10000 },
          resolution: { x: 1, y: 1, z: 1 },
          translation: { x: 0, y: 0, z: 0 },
          metadata: {
            spatial: [{ chunk_size: [10000, 10000, 10000], limit: 0 }],
          },
        });
        return;
      }
      const compactMatch = path.match(/^skeletons\/(\d+)\/compact-detail$/);
      if (compactMatch !== null) {
        const members = skeleton(Number(compactMatch[1]));
        if (members.length === 0) {
          send(response, 404, { error: "Skeleton not found" });
          return;
        }
        send(response, 200, [
          members.map((testNode) => [
            testNode.id,
            testNode.parentId,
            1,
            testNode.x,
            testNode.y,
            testNode.z,
            testNode.radius,
            testNode.confidence,
            EDITION_TIME,
          ]),
          [],
          getLabels(members),
        ]);
        return;
      }
      if (path === "node/list") {
        const searchParameters = url.searchParams;
        const members = [...nodes.values()].filter(
          (testNode) =>
            testNode.x >= Number(searchParameters.get("left")) &&
            testNode.x <= Number(searchParameters.get("right")) &&
            testNode.y >= Number(searchParameters.get("top")) &&
            testNode.y <= Number(searchParameters.get("bottom")) &&
            testNode.z >= Number(searchParameters.get("z1")) &&
            testNode.z <= Number(searchParameters.get("z2")),
        );
        send(response, 200, [
          members.map((testNode) => [
            testNode.id,
            testNode.parentId,
            testNode.x,
            testNode.y,
            testNode.z,
            testNode.confidence,
            testNode.radius,
            testNode.skeletonId,
            EDITION_TIME,
            1,
          ]),
          [],
          {},
          false,
          [],
          [],
        ]);
        return;
      }
    }
    const description = `${request.method} ${url.pathname}`;
    unknownRequests.push(description);
    send(response, 404, {
      error: `Unhandled test backend request: ${description}`,
    });
  }

  reset();
  const server = createServer((request, response) => {
    try {
      handle(request, response);
    } catch (error) {
      unknownRequests.push(`Handler error: ${String(error)}`);
      if (!response.headersSent) send(response, 500, { error: String(error) });
      else response.destroy();
    }
  });
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      server.removeListener("error", reject);
      resolve();
    });
  });
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  return {
    url,
    makeViewerState(layer: { segments: string[]; [key: string]: unknown }) {
      return {
        dimensions: { x: [1e-9, "m"], y: [1e-9, "m"], z: [1e-9, "m"] },
        position: [2000, 2000, 1000],
        crossSectionScale: 10,
        projectionScale: 10000,
        layout: "4panel",
        showSlices: false,
        layers: [
          {
            type: "segmentation",
            name: "skeletons",
            source: `catmaid://${url}/1`,
            ...layer,
          },
        ],
        selectedLayer: { layer: "skeletons", visible: true },
      };
    },
    reset,
    unknownRequests,
    async close() {
      await new Promise<void>((resolve, reject) => {
        server.close((error) => (error ? reject(error) : resolve()));
        server.closeAllConnections();
      });
    },
  };
}

export type CatmaidMockServer = Awaited<
  ReturnType<typeof startCatmaidMockServer>
>;
