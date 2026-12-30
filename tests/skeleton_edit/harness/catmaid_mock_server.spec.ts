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

// @vitest-environment node

import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { CredentialsProvider } from "#src/credentials_provider/index.js";
import {
  CatmaidClient,
  type CatmaidToken,
} from "#src/datasource/catmaid/api.js";
import { getSkeletonNodeConfidence } from "#src/skeleton/node_attributes.js";
import type { CatmaidMockServer } from "./catmaid_mock_server.js";
import {
  makeCatmaidTestNodes,
  startCatmaidMockServer,
} from "./catmaid_mock_server.js";

function makeClient(baseUrl: string) {
  const credentialsProvider =
    new (class extends CredentialsProvider<CatmaidToken> {
      get = async () => ({
        generation: 1,
        credentials: { token: "token", kind: "personal" as const },
      });
    })();
  return new CatmaidClient(baseUrl, 1, credentialsProvider);
}

describe("mock CATMAID server", () => {
  let server: CatmaidMockServer;
  let client: CatmaidClient;

  beforeEach(async () => {
    server = await startCatmaidMockServer();
    client = makeClient(server.url);
  });

  afterEach(async () => {
    await server.close();
    expect(server.unknownRequests).toEqual([]);
  });

  function topology() {
    return server
      .snapshot()
      .map(({ id, parentId, skeletonId }) => [id, parentId, skeletonId]);
  }

  it("serves a writable stack with one spatial chunk", async () => {
    expect(await client.getSpatialIndexMetadata()).toMatchObject({
      bounds: {
        lowerBounds: Float64Array.of(0, 0, 0),
        upperBounds: Float64Array.of(10000, 10000, 10000),
      },
      readOnly: false,
      spatial: [{ chunkSize: [10000, 10000, 10000], limit: 0 }],
    });
  });

  it("lists every node inside a spatial query", async () => {
    const listed = await client.fetchNodes({
      lowerBounds: Float64Array.of(0, 0, 0),
      upperBounds: Float64Array.of(10000, 10000, 10000),
    });
    expect(listed.map((n) => n.nodeId)).toEqual([
      101n,
      102n,
      103n,
      201n,
      202n,
      203n,
    ]);
  });

  it("serves a whole skeleton, and no nodes for an unknown skeleton", async () => {
    const complete = await client.getSkeleton(10n);
    expect(
      complete.map((n) => [
        n.nodeId,
        n.parentNodeId,
        getSkeletonNodeConfidence(n),
      ]),
    ).toEqual([
      [101n, undefined, 100],
      [102n, 101n, 100],
      [103n, 102n, 100],
    ]);
    expect(await client.getSkeleton(999n)).toEqual([]);
  });

  it("a move saves the node's new position", async () => {
    await client.moveNode(102n, 2100, 1200, 1000);
    expect(server.snapshot().find(({ id }) => id === 102)).toMatchObject({
      x: 2100,
      y: 1200,
      z: 1000,
    });
  });

  it("saves a node's radius", async () => {
    await client.updateRadius(102n, 80);
    expect(server.snapshot().find(({ id }) => id === 102)?.radius).toBe(80);
  });

  it("saves a node's confidence", async () => {
    await client.updateConfidence(102n, 75);
    expect(
      getSkeletonNodeConfidence(
        (await client.getSkeleton(10n)).find(({ nodeId }) => nodeId === 102n)!,
      ),
    ).toBe(75);
  });

  it("saves a node's description", async () => {
    await client.updateDescription(102n, "check synapse");
    expect(
      (await client.getSkeleton(10n)).find(({ nodeId }) => nodeId === 102n),
    ).toMatchObject({ description: "check synapse" });
  });

  it("adds and removes a true-end label", async () => {
    await client.toggleTrueEnd(103n, true);
    expect(server.snapshot().find(({ id }) => id === 103)?.labels).toEqual([
      "ends",
    ]);
    await client.toggleTrueEnd(103n, false);
    expect(server.snapshot().find(({ id }) => id === 103)?.labels).toEqual([]);
  });

  it("a created root starts a new skeleton, and a created child joins its parent's", async () => {
    const root = await client.addNode(5000, 5000, 1000);
    const child = await client.addNode(6000, 5000, 1000, root.nodeId);
    expect([root, child]).toEqual([
      { nodeId: 1001n, segmentId: 30n },
      { nodeId: 1002n, segmentId: 30n },
    ]);
  });

  it("a node or skeleton created after a delete never reuses an ID", async () => {
    const first = await client.addNode(5000, 5000, 1000);
    await client.deleteNode(first.nodeId);
    expect(await client.addNode(5000, 5000, 1000)).toEqual({
      nodeId: 1002n,
      segmentId: 31n,
    });
  });

  it("a delete moves the node's children to its parent", async () => {
    await client.deleteNode(102n);
    expect(topology().filter(([id]) => Number(id) < 200)).toEqual([
      [101, null, 10],
      [103, 101, 10],
    ]);
  });

  it("an insert puts the new node between a parent and every child it takes over", async () => {
    server.reset([
      ...makeCatmaidTestNodes()
        .filter(({ id }) => id !== 102)
        .map((node) => (node.id === 103 ? { ...node, parentId: 101 } : node)),
      {
        id: 104,
        parentId: 101,
        skeletonId: 10,
        x: 2000,
        y: 2000,
        z: 1000,
        radius: 40,
        confidence: 5,
        labels: [],
      },
    ]);
    const restored = await client.insertNode(2000, 1000, 1000, 101n, [
      103n,
      104n,
    ]);
    expect(restored.nodeId).toBe(1001n);
    expect(
      topology().filter(([id]) => Number(id) < 200 || Number(id) > 1000),
    ).toEqual([
      [101, null, 10],
      [103, 1001, 10],
      [104, 1001, 10],
      [1001, 101, 10],
    ]);
  });

  it("a reroot reverses the path from the new root to the old one", async () => {
    await client.rerootSkeleton(103n);
    expect(topology().filter(([id]) => Number(id) < 200)).toEqual([
      [101, 102, 10],
      [102, 103, 10],
      [103, null, 10],
    ]);
  });

  it("a split moves the node and its descendants to a new skeleton", async () => {
    expect(await client.splitSkeleton(102n)).toEqual({
      existingSegmentId: 10n,
      newSegmentId: 30n,
    });
    expect(topology().filter(([id]) => Number(id) < 200)).toEqual([
      [101, null, 10],
      [102, null, 30],
      [103, 102, 30],
    ]);
  });

  it("a join through a non-root node reroots the joined skeleton at that node and deletes it", async () => {
    expect(await client.mergeSkeletons(103n, 203n)).toEqual({
      resultSegmentId: 10n,
      deletedSegmentId: 20n,
      reversed: false,
    });
    expect(topology()).toEqual([
      [101, null, 10],
      [102, 101, 10],
      [103, 102, 10],
      [201, 202, 10],
      [202, 203, 10],
      [203, 103, 10],
    ]);
    expect(await client.getSkeleton(20n)).toEqual([]);
  });

  it("a join at a root keeps that node's confidence", async () => {
    const initial = makeCatmaidTestNodes();
    initial.find(({ id }) => id === 201)!.confidence = 2;
    server.reset(initial);
    await client.mergeSkeletons(103n, 201n);
    expect(server.snapshot().find(({ id }) => id === 201)).toMatchObject({
      parentId: 103,
      skeletonId: 10,
      confidence: 2,
    });
  });

  it("a held write is saved before its response arrives", async () => {
    const held = server.holdNextMutation("skeleton/split");
    let completed = false;
    const pending = client.splitSkeleton(102n).then(() => {
      completed = true;
    });
    expect(await held.received).toMatchObject({
      path: "skeleton/split",
      body: { treenode_id: "102" },
    });
    expect(completed).toBe(false);
    expect(server.snapshot().find(({ id }) => id === 102)).toMatchObject({
      parentId: null,
      skeletonId: 30,
    });
    held.release();
    await pending;
    expect(completed).toBe(true);
  });

  it("refuses to reset while a write is held", async () => {
    const held = server.holdNextMutation("skeleton/split");
    const pending = client.splitSkeleton(102n);
    await held.received;
    expect(() => server.reset()).toThrow("Drain held mutation responses");
    held.release();
    await pending;
  });

  it("records each write in the order it was sent", async () => {
    await client.splitSkeleton(102n);
    await client.mergeSkeletons(101n, 102n);
    expect(server.mutations.map(({ path }) => path)).toEqual([
      "skeleton/split",
      "skeleton/join",
    ]);
    expect(server.mutations[0].completedAt).toBeLessThanOrEqual(
      server.mutations[1].startedAt,
    );
  });

  it("a reset restores the fixture graph and forgets recorded writes", async () => {
    await client.deleteNode(103n);
    server.reset();
    expect(server.snapshot()).toEqual(makeCatmaidTestNodes());
    expect(server.mutations).toEqual([]);
  });
});
