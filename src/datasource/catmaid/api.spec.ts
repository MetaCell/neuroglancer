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

import { pack } from "msgpackr";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  CredentialsProvider,
  type CredentialsWithGeneration,
} from "#src/credentials_provider/index.js";
import {
  CatmaidClient,
  type CatmaidToken,
  getCatmaidSpatialSkeletonGridCellBounds,
} from "#src/datasource/catmaid/api.js";

interface CatmaidRequest {
  readonly url: URL;
  readonly init: RequestInit & { priority?: string };
}

type CatmaidRoute = (request: CatmaidRequest) => Response | Promise<Response>;

function makeCatmaidServer(routes: Record<string, CatmaidRoute>) {
  const requests: CatmaidRequest[] = [];
  vi.stubGlobal(
    "fetch",
    (input: string, init: RequestInit = {}): Promise<Response> => {
      const request = { url: new URL(input), init };
      requests.push(request);
      const path = request.url.pathname.replace(/^\/1\//, "");
      const route = routes[path];
      if (route === undefined) {
        return Promise.reject(new Error(`Unexpected request for ${input}`));
      }
      return new Promise((resolve, reject) => {
        const { signal } = init;
        signal?.addEventListener("abort", () => reject(signal.reason));
        Promise.resolve(route(request)).then((response) => {
          Object.defineProperty(response, "url", { value: input });
          resolve(response);
        }, reject);
      });
    },
  );
  return requests;
}

function makeJsonResponse(
  value: unknown,
  init: { status?: number; statusText?: string } = {},
) {
  return new Response(JSON.stringify(value), {
    ...init,
    headers: { "Content-Type": "application/json" },
  });
}

function makeMsgpackResponse(value: unknown) {
  return new Response(new Uint8Array(pack(value)), {
    headers: { "Content-Type": "application/x-msgpack" },
  });
}

function makeCredentialsProvider(...tokens: CatmaidToken[]) {
  const invalidCredentials: (CatmaidToken | undefined)[] = [];
  const provider = new (class extends CredentialsProvider<CatmaidToken> {
    get = async (
      invalid?: CredentialsWithGeneration<CatmaidToken>,
    ): Promise<CredentialsWithGeneration<CatmaidToken>> => {
      invalidCredentials.push(invalid?.credentials);
      const index = Math.min(invalidCredentials.length, tokens.length) - 1;
      return {
        generation: invalidCredentials.length,
        credentials: tokens[index],
      };
    };
  })();
  return { provider, invalidCredentials };
}

function makeClient(
  provider = makeCredentialsProvider({ token: "token", kind: "personal" })
    .provider,
) {
  return new CatmaidClient("https://catmaid.example", 1, provider);
}

function getForm(request: CatmaidRequest) {
  expect(request.init.body).toBeInstanceOf(URLSearchParams);
  return request.init.body as URLSearchParams;
}

function makeStackInfo(metadata: object | undefined) {
  return {
    dimension: { x: 10, y: 20, z: 30 },
    resolution: { x: 2, y: 3, z: 4 },
    translation: { x: 5, y: 6, z: 7 },
    metadata,
  };
}

const region = {
  lowerBounds: Float64Array.of(0, 0, 0),
  upperBounds: Float64Array.of(10, 10, 10),
};

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("CatmaidClient spatial index metadata", () => {
  it("reads the bounds, spatial index levels and cache provider of the project's stack", async () => {
    makeCatmaidServer({
      stacks: () => makeJsonResponse([{ id: 7 }]),
      "stack/7/info": () =>
        makeJsonResponse(
          makeStackInfo({
            cache_provider: "cached_msgpack_grid",
            spatial: [
              { chunk_size: [11168145, 11168145, 11168145], limit: 500 },
              { chunk_size: [1500000, 1500000, 1500000], limit: 0 },
            ],
          }),
        ),
    });

    await expect(makeClient().getSpatialIndexMetadata()).resolves.toEqual({
      bounds: {
        lowerBounds: Float64Array.of(5, 6, 7),
        upperBounds: Float64Array.of(25, 66, 127),
      },
      spatial: [
        { chunkSize: [11168145, 11168145, 11168145], limit: 500 },
        { chunkSize: [1500000, 1500000, 1500000], limit: 0 },
      ],
      cacheProvider: "cached_msgpack_grid",
    });
  });

  it.each([
    ["missing", {}],
    ["empty", { spatial: [] }],
  ])(
    "falls back to one default level when the stack lists no spatial levels (%s)",
    async (_case, metadata) => {
      makeCatmaidServer({
        stacks: () => makeJsonResponse([{ id: 7 }]),
        "stack/7/info": () => makeJsonResponse(makeStackInfo(metadata)),
      });

      await expect(
        makeClient().getSpatialIndexMetadata(),
      ).resolves.toMatchObject({
        spatial: [{ chunkSize: [15, 15, 15], limit: 0 }],
      });
    },
  );

  it("lists anisotropic levels from coarsest to finest whatever order the stack metadata gives", async () => {
    makeCatmaidServer({
      stacks: () => makeJsonResponse([{ id: 7 }]),
      "stack/7/info": () =>
        makeJsonResponse(
          makeStackInfo({
            spatial: [
              { chunk_size: [2000, 2000, 40], limit: 0 },
              { chunk_size: [4000, 4000, 40], limit: 500 },
            ],
          }),
        ),
    });

    const metadata = await makeClient().getSpatialIndexMetadata();

    expect(metadata.spatial).toEqual([
      { chunkSize: [4000, 4000, 40], limit: 500 },
      { chunkSize: [2000, 2000, 40], limit: 0 },
    ]);
  });

  it("takes the space from the first stack that lists spatial levels", async () => {
    makeCatmaidServer({
      stacks: () => makeJsonResponse([{ id: 3 }, { id: 7 }, { id: 9 }]),
      "stack/3/info": () => makeJsonResponse(makeStackInfo({})),
      "stack/7/info": () =>
        makeJsonResponse({
          ...makeStackInfo({
            spatial: [{ chunk_size: [100, 100, 100], limit: 10 }],
          }),
          translation: { x: 0, y: 0, z: 0 },
        }),
      "stack/9/info": () =>
        makeJsonResponse(
          makeStackInfo({
            spatial: [{ chunk_size: [50, 50, 50], limit: 10 }],
          }),
        ),
    });

    await expect(makeClient().getSpatialIndexMetadata()).resolves.toEqual({
      bounds: {
        lowerBounds: Float64Array.of(0, 0, 0),
        upperBounds: Float64Array.of(20, 60, 120),
      },
      spatial: [{ chunkSize: [100, 100, 100], limit: 10 }],
      cacheProvider: undefined,
    });
  });

  it("opens from the first stack when a later stack cannot be read", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    makeCatmaidServer({
      stacks: () => makeJsonResponse([{ id: 3 }, { id: 7 }]),
      "stack/3/info": () =>
        makeJsonResponse(makeStackInfo({ cache_provider: "grid" })),
      "stack/7/info": () => new Response("", { status: 403 }),
    });

    await expect(makeClient().getSpatialIndexMetadata()).resolves.toMatchObject(
      { cacheProvider: "grid" },
    );
  });

  it("explains that a project without stacks cannot be opened", async () => {
    makeCatmaidServer({ stacks: () => makeJsonResponse([]) });

    await expect(makeClient().getSpatialIndexMetadata()).rejects.toThrow(
      "CATMAID project 1 has no stacks.",
    );
  });

  it("rejects when the stack list cannot be fetched", async () => {
    makeCatmaidServer({
      stacks: () => new Response("", { status: 500 }),
    });

    await expect(makeClient().getSpatialIndexMetadata()).rejects.toMatchObject({
      name: "HttpError",
      status: 500,
    });
  });
});

describe("CatmaidClient skeletons", () => {
  it("loads a skeleton's nodes, descriptions and true ends in one request", async () => {
    const requests = makeCatmaidServer({
      "skeletons/2/compact-detail": () =>
        makeJsonResponse([
          [
            [
              22107946,
              null,
              2,
              23697030.0,
              15055839.0,
              16651262.0,
              2000.0,
              5,
              "2026-03-29T10:15:00Z",
            ],
            [
              22107955,
              22107954,
              2,
              23705874.0,
              15093672.0,
              16682375.0,
              2000.0,
              5,
              "2026-03-29T10:16:00Z",
            ],
            [
              22107959,
              22107958,
              2,
              23704520.0,
              15085237.0,
              16708998.0,
              2000.0,
              5,
              "2026-03-29T10:17:00Z",
            ],
          ],
          [],
          {
            "afonso reviewed it": [22107946],
            "test 123 4": [
              [22107955, "2026-03-29 10:16:00.000000+00:00"],
              [22107955, "2026-03-29 10:15:30.000000+00:00"],
            ],
            "stale description": [
              [22107955, "2026-03-29 10:15:45.000000+00:00"],
            ],
            ends: [[22107959, "2026-03-29 10:17:00.000000+00:00"]],
          },
          [],
          [],
        ]),
    });

    await expect(makeClient().getSkeleton(2n)).resolves.toEqual([
      {
        nodeId: 22107946n,
        parentNodeId: undefined,
        position: new Float32Array([23697030, 15055839, 16651262]),
        segmentId: 2n,
        description: "afonso reviewed it",
        attributes: { radius: [2000], confidence: [100] },
      },
      {
        nodeId: 22107955n,
        parentNodeId: 22107954n,
        position: new Float32Array([23705874, 15093672, 16682375]),
        segmentId: 2n,
        description: "test 123 4",
        attributes: { radius: [2000], confidence: [100] },
      },
      {
        nodeId: 22107959n,
        parentNodeId: 22107958n,
        position: new Float32Array([23704520, 15085237, 16708998]),
        segmentId: 2n,
        description: undefined,
        attributes: { radius: [2000], confidence: [100], true_end: [1] },
      },
    ]);
    expect(requests).toHaveLength(1);
    expect(requests[0].url.searchParams.get("with_tags")).toBe("true");
  });

  it.each([
    ["an empty body", ""],
    ["an error", JSON.stringify({ error: "Unknown skeleton" })],
    ["a detail", JSON.stringify({ detail: "Skeleton was removed" })],
  ])(
    "gives no nodes for a skeleton the server does not find, with %s in the 404",
    async (_bodyKind, body) => {
      makeCatmaidServer({
        "skeletons/17/compact-detail": () =>
          new Response(body, { status: 404, statusText: "Not Found" }),
      });

      await expect(makeClient().getSkeleton(17n)).resolves.toEqual([]);
    },
  );

  it("reads a plain tag with a comma as one description", async () => {
    makeCatmaidServer({
      "skeletons/2/compact-detail": () =>
        makeJsonResponse([
          [[22107946, null, 2, 1, 2, 3, 2000, 5, "2026-03-29T10:15:00Z"]],
          [],
          {
            "left, branch": [[22107946, "2026-03-29 10:15:00.000000+00:00"]],
          },
          [],
          [],
        ]),
    });

    await expect(makeClient().getSkeleton(2n)).resolves.toMatchObject([
      { nodeId: 22107946n, description: "left, branch" },
    ]);
  });

  it("loads a skeleton when one tag names an invalid node", async () => {
    makeCatmaidServer({
      "skeletons/2/compact-detail": () =>
        makeJsonResponse([
          [[22107946, null, 2, 1, 2, 3, 2000, 5, "2026-03-29T10:15:00Z"]],
          [],
          {
            reviewed: [
              [22107946, "2026-03-29 10:15:00.000000+00:00"],
              [2 ** 53 + 2, "2026-03-29 10:16:00.000000+00:00"],
            ],
          },
          [],
          [],
        ]),
    });
    vi.spyOn(console, "warn").mockImplementation(() => {});

    await expect(makeClient().getSkeleton(2n)).resolves.toMatchObject([
      { nodeId: 22107946n, description: "reviewed" },
    ]);
  });

  it("decodes an encoded description and prefers it over a plain tag of the same time", async () => {
    makeCatmaidServer({
      "skeletons/2/compact-detail": () =>
        makeJsonResponse([
          [
            [22107946, null, 2, 1, 2, 3, 2000, 5, "2026-03-29T10:15:00Z"],
            [22107955, 22107946, 2, 4, 5, 6, 2000, 5, "2026-03-29T10:16:00Z"],
          ],
          [],
          {
            "plain stale description": [
              [22107946, "2026-03-29 10:14:00.000000+00:00"],
            ],
            "plain duplicate": [[22107955, "2026-03-29 10:16:00.000000+00:00"]],
            "neuroglancer-description:v1:left%2C%20branch": [
              [22107946, "2026-03-29 10:15:00.000000+00:00"],
              [22107955, "2026-03-29 10:16:00.000000+00:00"],
            ],
            ends: [[22107955, "2026-03-29 10:16:00.000000+00:00"]],
          },
          [],
          [],
        ]),
    });

    await expect(makeClient().getSkeleton(2n)).resolves.toMatchObject([
      {
        nodeId: 22107946n,
        description: "left, branch",
        attributes: { radius: [2000], confidence: [100] },
      },
      {
        nodeId: 22107955n,
        description: "left, branch",
        attributes: { radius: [2000], confidence: [100], true_end: [1] },
      },
    ]);
  });

  it("loads skeleton rows that have no edition time column", async () => {
    makeCatmaidServer({
      "skeletons/2/compact-detail": () =>
        makeJsonResponse([
          [[22107946, null, 2, 23697030.0, 15055839.0, 16651262.0, 2000.0, 5]],
          [],
          {},
          [],
          [],
        ]),
    });

    await expect(makeClient().getSkeleton(2n)).resolves.toEqual([
      {
        nodeId: 22107946n,
        parentNodeId: undefined,
        position: new Float32Array([23697030, 15055839, 16651262]),
        segmentId: 2n,
        description: undefined,
        attributes: { radius: [2000], confidence: [100] },
      },
    ]);
  });

  it("stops loading a skeleton when the request is aborted", async () => {
    makeCatmaidServer({
      "skeletons/2/compact-detail": () => new Promise<Response>(() => {}),
    });
    const abortController = new AbortController();
    const reason = new Error("cancelled");

    const skeletonPromise = makeClient().getSkeleton(2n, {
      signal: abortController.signal,
    });
    abortController.abort(reason);

    await expect(skeletonPromise).rejects.toBe(reason);
  });
});

describe("CatmaidClient nodes in a region", () => {
  it("lists the nodes in a region at the requested level of detail and low fetch priority", async () => {
    const requests = makeCatmaidServer({
      "node/list": () =>
        makeMsgpackResponse([
          [
            [101, null, 1, 2, 3, 5, 2000, 11, "2026-03-29T11:50:00Z", 2],
            [102, 101, 4, 5, 6, 5, 2000, 17, "2026-03-29T11:51:00Z", 2],
          ],
          [],
          {},
          false,
          [],
          [],
        ]),
    });

    await expect(makeClient().fetchNodes(region, 0.5)).resolves.toEqual([
      {
        nodeId: 101n,
        parentNodeId: undefined,
        position: new Float32Array([1, 2, 3]),
        segmentId: 11n,
      },
      {
        nodeId: 102n,
        parentNodeId: 101n,
        position: new Float32Array([4, 5, 6]),
        segmentId: 17n,
      },
    ]);
    expect(requests[0].url.searchParams.get("lod")).toBe("0.5");
    // Node lists must not delay the requests for the selected skeleton.
    expect(requests[0].init.priority).toBe("low");
  });

  it("asks for exactly the region of one spatial index grid cell", async () => {
    const requests = makeCatmaidServer({
      "node/list": () => makeMsgpackResponse([[], [], {}, false, [], []]),
    });

    await makeClient().fetchNodes(
      getCatmaidSpatialSkeletonGridCellBounds([2, 3, 4], [10, 20, 30]),
    );

    expect(
      Object.fromEntries(
        ["left", "top", "z1", "right", "bottom", "z2"].map((name) => [
          name,
          requests[0].url.searchParams.get(name),
        ]),
      ),
    ).toEqual({
      left: "20",
      top: "60",
      z1: "120",
      right: "30",
      bottom: "80",
      z2: "150",
    });
  });

  it("asks for the nodes of the project's cache provider", async () => {
    const requests = makeCatmaidServer({
      "node/list": () => makeMsgpackResponse([[], [], {}, false, [], []]),
    });

    await makeClient().fetchNodes(region, 0, {
      cacheProvider: "cached_msgpack_grid",
    });

    expect(requests[0].url.searchParams.get("src")).toBe("cached_msgpack_grid");
  });

  it("includes the nodes of every extra level of detail", async () => {
    makeCatmaidServer({
      "node/list": () =>
        makeMsgpackResponse([
          [[101, null, 1, 2, 3, 5, 2000, 11]],
          [],
          {},
          false,
          [],
          [
            [[[102, 101, 4, 5, 6, 5, 2000, 11]], [], {}, false],
            [[[103, 102, 7, 8, 9, 5, 2000, 11]], [], {}, false],
          ],
        ]),
    });

    const nodes = await makeClient().fetchNodes(region);

    expect(nodes.map((node) => node.nodeId)).toEqual([101n, 102n, 103n]);
  });

  it.each([
    [
      "an HTTP error",
      () =>
        makeJsonResponse(
          { error: "Could not find matching node provider for request" },
          { status: 500 },
        ),
    ],
    [
      "a successful reply",
      () =>
        makeJsonResponse({
          error: "Could not find matching node provider for request",
        }),
    ],
  ])(
    "gives no nodes when the server has no node provider for the region (%s)",
    async (_case, route) => {
      makeCatmaidServer({ "node/list": route });

      await expect(makeClient().fetchNodes(region)).resolves.toEqual([]);
    },
  );

  it("reads a JSON reply to a msgpack request as JSON", async () => {
    makeCatmaidServer({
      "node/list": () =>
        new Response(
          JSON.stringify([[[101, null, 1, 2, 3, 5, 2000, 11]], [], {}, false]),
        ),
    });

    const nodes = await makeClient().fetchNodes(region);

    expect(nodes.map((node) => node.nodeId)).toEqual([101n]);
  });

  it("reads skeleton and node IDs above 2^53 exactly", async () => {
    makeCatmaidServer({
      "node/list": () =>
        makeMsgpackResponse([
          [
            [
              2n ** 53n + 1n,
              2n ** 53n + 3n,
              1.5,
              2.5,
              3.5,
              0,
              5,
              2n ** 63n + 5n,
            ],
          ],
          [],
          {},
          false,
        ]),
    });

    await expect(makeClient().fetchNodes(region)).resolves.toEqual([
      {
        nodeId: 2n ** 53n + 1n,
        parentNodeId: 2n ** 53n + 3n,
        position: new Float32Array([1.5, 2.5, 3.5]),
        segmentId: 2n ** 63n + 5n,
      },
    ]);
  });

  it("stops listing nodes when the request is aborted", async () => {
    makeCatmaidServer({ "node/list": () => new Promise<Response>(() => {}) });
    const abortController = new AbortController();
    const reason = new Error("cancelled");

    const nodesPromise = makeClient().fetchNodes(region, 0, {
      signal: abortController.signal,
    });
    abortController.abort(reason);

    await expect(nodesPromise).rejects.toBe(reason);
  });
});

describe("CatmaidClient edits", () => {
  const editRows: readonly {
    name: string;
    call: (client: CatmaidClient) => Promise<unknown>;
    response: object;
    result?: object;
    path: string;
    fields: Record<string, string | null>;
  }[] = [
    {
      name: "merge",
      call: (client) => client.mergeSkeletons(101n, 202n),
      response: {
        result_skeleton_id: 17,
        deleted_skeleton_id: 21,
        stable_annotation_swap: true,
      },
      result: {
        resultSegmentId: 17n,
        deletedSegmentId: 21n,
        directionAdjusted: true,
      },
      path: "skeleton/join",
      fields: { from_id: "101", to_id: "202" },
    },
    {
      name: "add node",
      call: (client) => client.addNode(1, 2, 3, 7n),
      response: { treenode_id: 88, skeleton_id: 13 },
      result: { nodeId: 88n, segmentId: 13n },
      path: "treenode/create",
      fields: { x: "1", y: "2", z: "3", parent_id: "7", skeleton_id: null },
    },
    {
      name: "insert node",
      call: (client) => client.insertNode(1, 2, 3, 7n, [12n, 11n]),
      response: { treenode_id: 89, skeleton_id: 13 },
      result: { nodeId: 89n, segmentId: 13n },
      path: "treenode/insert",
      fields: {
        parent_id: "7",
        child_id: "11",
        "takeover_child_ids[0]": "12",
        skeleton_id: null,
      },
    },
    {
      name: "reroot",
      call: (client) => client.rerootSkeleton(202n),
      response: { newroot: 202, skeleton_id: 17 },
      path: "skeleton/reroot",
      fields: { treenode_id: "202" },
    },
    {
      name: "split",
      call: (client) => client.splitSkeleton(202n),
      response: { existing_skeleton_id: 17, new_skeleton_id: 21 },
      result: { existingSegmentId: 17n, newSegmentId: 21n },
      path: "skeleton/split",
      fields: { treenode_id: "202", downstream_annotation_map: "{}" },
    },
    {
      name: "move",
      call: (client) => client.moveNode(42n, 10, 11, 12),
      response: { updated: 1 },
      path: "node/update",
      fields: {
        "t[0][0]": "42",
        "t[0][1]": "10",
        "t[0][2]": "11",
        "t[0][3]": "12",
      },
    },
    {
      name: "delete",
      call: (client) => client.deleteNode(11n),
      response: { success: "Removed treenode successfully." },
      path: "treenode/delete",
      fields: { treenode_id: "11" },
    },
    {
      name: "radius",
      call: (client) => client.updateRadius(11n, 25),
      response: {},
      path: "treenode/11/radius",
      fields: { radius: "25" },
    },
    {
      name: "confidence",
      call: (client) => client.updateConfidence(11n, 75),
      response: {},
      path: "treenodes/11/confidence",
      fields: {},
    },
  ];

  it.each(editRows.map((row) => [row.name, row] as const))(
    "sends the %s request with CATMAID's edition check turned off",
    async (_name, { call, response, path, fields }) => {
      const requests = makeCatmaidServer({
        [path]: () => makeJsonResponse(response),
      });

      await call(makeClient());

      expect(requests).toHaveLength(1);
      expect(requests[0].init.method).toBe("POST");
      const form = getForm(requests[0]);
      for (const [field, value] of Object.entries(fields)) {
        expect(form.get(field)).toBe(value);
      }
      expect(form.get("nocheck")).toBeNull();
      expect(form.get("state")).toBe(JSON.stringify({ nocheck: true }));
    },
  );

  it.each(
    editRows
      .filter((row) => row.result !== undefined)
      .map((row) => [row.name, row] as const),
  )(
    "reads CATMAID's reply to the %s request",
    async (_name, { call, response, result, path }) => {
      makeCatmaidServer({ [path]: () => makeJsonResponse(response) });

      await expect(call(makeClient())).resolves.toEqual(result);
    },
  );

  it.each([
    [
      "move",
      "node/update",
      (client: CatmaidClient) => client.moveNode(11n, 1, 2, 3),
    ],
    [
      "delete",
      "treenode/delete",
      (client: CatmaidClient) => client.deleteNode(11n),
    ],
    [
      "reroot",
      "skeleton/reroot",
      (client: CatmaidClient) => client.rerootSkeleton(11n),
    ],
    [
      "true-end",
      "label/treenode/11/update",
      (client: CatmaidClient) => client.toggleTrueEnd(11n, true),
    ],
    [
      "radius",
      "treenode/11/radius",
      (client: CatmaidClient) => client.updateRadius(11n, 25),
    ],
    [
      "confidence",
      "treenodes/11/confidence",
      (client: CatmaidClient) => client.updateConfidence(11n, 75),
    ],
  ] as const)(
    "accepts a %s acknowledgement without edition metadata",
    async (_operation, path, call) => {
      const requests = makeCatmaidServer({
        [path]: () => makeJsonResponse({ success: true, newroot: 11 }),
      });

      await expect(call(makeClient())).resolves.toBeUndefined();
      expect(requests).toHaveLength(1);
    },
  );

  it("rejects reroot when CATMAID reports a different new root", async () => {
    const requests = makeCatmaidServer({
      "skeleton/reroot": () =>
        makeJsonResponse({
          newroot: 203,
          skeleton_id: 17,
          edition_time: "2026-03-29T12:08:00Z",
        }),
    });

    await expect(makeClient().rerootSkeleton(202n)).rejects.toThrow(
      "CATMAID skeleton/reroot did not return the requested new root.",
    );
    expect(requests).toHaveLength(1);
  });

  it("rejects a created node ID above 2^53 instead of rounding it", async () => {
    makeCatmaidServer({
      "treenode/create": () =>
        makeJsonResponse({ treenode_id: 2 ** 53 + 2, skeleton_id: 13 }),
    });

    await expect(makeClient().addNode(1, 2, 3)).rejects.toThrow(
      /too large to read exactly/,
    );
  });

  it("updates a description without CATMAID's edition check state", async () => {
    const requests = makeCatmaidServer({
      "label/treenode/11/update": () =>
        makeJsonResponse({ edition_time: "2026-03-29T13:00:00Z" }),
    });

    await expect(
      makeClient().updateDescription(11n, "updated description"),
    ).resolves.toEqual({ description: "updated description" });

    const form = getForm(requests[0]);
    expect(form.get("state")).toBeNull();
    expect(form.get("tags")).toBe("updated description");
    expect(form.get("delete_existing")).toBe("true");
  });

  it("encodes comma descriptions as one comma-free CATMAID label", async () => {
    const requests = makeCatmaidServer({
      "label/treenode/11/update": () =>
        makeJsonResponse({ edition_time: "2026-03-29T13:01:00Z" }),
    });

    await expect(
      makeClient().updateDescription(
        11n,
        " left, branch \n LEFT, BRANCH \n ends ",
      ),
    ).resolves.toEqual({ description: "left, branch" });

    const form = getForm(requests[0]);
    expect(form.get("tags")).toBe(
      "neuroglancer-description:v1:left%2C%20branch",
    );
    expect(form.get("delete_existing")).toBe("true");
  });

  it("encodes sentinel-prefixed descriptions even without commas", async () => {
    const requests = makeCatmaidServer({
      "label/treenode/11/update": () =>
        makeJsonResponse({ edition_time: "2026-03-29T13:02:00Z" }),
    });

    await expect(
      makeClient().updateDescription(11n, "neuroglancer-description:v1:left"),
    ).resolves.toEqual({ description: "neuroglancer-description:v1:left" });

    expect(getForm(requests[0]).get("tags")).toBe(
      "neuroglancer-description:v1:neuroglancer-description%3Av1%3Aleft",
    );
  });

  it.each([
    ["description labels", "updated description", "updated description,ends"],
    [
      "comma descriptions",
      "left, branch",
      "neuroglancer-description:v1:left%2C%20branch,ends",
    ],
  ])(
    "preserves true-end labels while replacing %s",
    async (_case, description, tags) => {
      const requests = makeCatmaidServer({
        "label/treenode/11/update": () =>
          makeJsonResponse({ edition_time: "2026-03-29T13:05:00Z" }),
      });

      await expect(
        makeClient().updateDescription(11n, `${description}\nends`, {
          isTrueEnd: true,
        }),
      ).resolves.toEqual({ description });

      const form = getForm(requests[0]);
      expect(form.get("tags")).toBe(tags);
      expect(form.get("delete_existing")).toBe("true");
    },
  );

  it("maps generic confidence percentages to CATMAID confidence levels", async () => {
    const requests = makeCatmaidServer({
      "treenodes/11/confidence": () =>
        makeJsonResponse({
          updated_partners: { "11": { edition_time: "2026-03-29T13:20:00Z" } },
        }),
    });

    await expect(
      makeClient().updateConfidence(11n, 75),
    ).resolves.toBeUndefined();

    expect(getForm(requests[0]).get("new_confidence")).toBe("4");
  });

  it("toggles a true end without CATMAID's edition check state", async () => {
    const requests = makeCatmaidServer({
      "label/treenode/11/update": () =>
        makeJsonResponse({ edition_time: "2026-03-29T13:10:00Z" }),
      "label/treenode/11/remove": () =>
        makeJsonResponse({ edition_time: "2026-03-29T13:11:00Z" }),
    });
    const client = makeClient();

    await expect(client.toggleTrueEnd(11n, true)).resolves.toBeUndefined();
    await expect(client.toggleTrueEnd(11n, false)).resolves.toBeUndefined();

    const addTagForm = getForm(requests[0]);
    const removeTagForm = getForm(requests[1]);
    expect(requests[0].url.pathname).toBe("/1/label/treenode/11/update");
    expect(addTagForm.get("state")).toBeNull();
    expect(addTagForm.get("tags")).toBe("ends");
    expect(addTagForm.get("delete_existing")).toBe("false");
    expect(requests[1].url.pathname).toBe("/1/label/treenode/11/remove");
    expect(removeTagForm.get("state")).toBeNull();
    expect(removeTagForm.get("tag")).toBe("ends");
  });
});

describe("CatmaidClient error messages", () => {
  it("adds the detail of a refusal that has no error field", async () => {
    makeCatmaidServer({
      stacks: () =>
        makeJsonResponse(
          { detail: "  This project is private.  " },
          { status: 403 },
        ),
    });

    await expect(makeClient().getSpatialIndexMetadata()).rejects.toMatchObject({
      name: "HttpError",
      status: 403,
      message:
        'Fetching "https://catmaid.example/1/stacks" resulted in HTTP error 403. This project is private.',
    });
  });

  it.each([
    ["malformed JSON", "{"],
    [
      "blank error with traceback",
      JSON.stringify({
        error: " ",
        detail: "Traceback (most recent call last): private server paths",
      }),
    ],
    [
      "null error with traceback",
      JSON.stringify({
        error: null,
        detail: "Traceback (most recent call last): private server paths",
      }),
    ],
  ])("shows only the HTTP status for %s", async (_case, body) => {
    makeCatmaidServer({
      stacks: () =>
        new Response(body, {
          status: 409,
          headers: { "Content-Type": "application/json" },
        }),
    });

    await expect(makeClient().getSpatialIndexMetadata()).rejects.toMatchObject({
      name: "HttpError",
      status: 409,
      message:
        'Fetching "https://catmaid.example/1/stacks" resulted in HTTP error 409.',
    });
  });

  it.each([
    ["readable error", "Treenode 7 doesn't exist", "Treenode 7 doesn't exist"],
    ["blank error", "  ", "CATMAID resource not found."],
    ["null error", null, "CATMAID resource not found."],
  ])(
    "shows the error of a 404 but never its traceback (%s)",
    async (_case, error, message) => {
      makeCatmaidServer({
        stacks: () =>
          makeJsonResponse(
            {
              error,
              detail:
                "Traceback (most recent call last): private server paths; Treenode 7 doesn't exist",
              type: "Http404",
            },
            { status: 404 },
          ),
      });

      await expect(
        makeClient().getSpatialIndexMetadata(),
      ).rejects.toMatchObject({ name: "CatmaidNotFoundError", message });
    },
  );

  it("shows the detail of a detail-only 404", async () => {
    makeCatmaidServer({
      stacks: () =>
        makeJsonResponse(
          { detail: "Stack 456 doesn't exist" },
          { status: 404 },
        ),
    });

    await expect(makeClient().getSpatialIndexMetadata()).rejects.toMatchObject({
      name: "CatmaidNotFoundError",
      message: "Stack 456 doesn't exist",
    });
  });

  it("does not show the HTML page of a proxy that rejects a read", async () => {
    makeCatmaidServer({
      "skeletons/456/compact-detail": () =>
        new Response("<html><body>502 Bad Gateway</body></html>", {
          status: 502,
          statusText: "Bad Gateway",
          headers: { "Content-Type": "text/html" },
        }),
    });

    await expect(makeClient().getSkeleton(456n)).rejects.toMatchObject({
      name: "HttpError",
      status: 502,
      message:
        'Fetching "https://catmaid.example/1/skeletons/456/compact-detail?with_tags=true" resulted in HTTP error 502: Bad Gateway.',
    });
  });

  it("keeps the URL and status when it adds the error of a refused read", async () => {
    makeCatmaidServer({
      "skeletons/456/compact-detail": () =>
        makeJsonResponse({ error: "Read denied" }, { status: 403 }),
    });

    await expect(makeClient().getSkeleton(456n)).rejects.toMatchObject({
      name: "HttpError",
      status: 403,
      message:
        'Fetching "https://catmaid.example/1/skeletons/456/compact-detail?with_tags=true" resulted in HTTP error 403. Read denied',
    });
  });

  it("asks the user to refresh when CATMAID says the skeleton is out of date", async () => {
    makeCatmaidServer({
      "node/update": () =>
        makeJsonResponse(
          {
            type: "StateMatchingError",
            error:
              "The provided state differs from the database state: {'edition_time': '2026-03-29T13:12:00Z'}",
          },
          { status: 400 },
        ),
    });

    await expect(makeClient().moveNode(11n, 1, 2, 3)).rejects.toThrow(
      "CATMAID rejected the edit because the inspected skeleton is out of date. Refresh the skeleton and try again.",
    );
  });

  it("does not append a traceback to a state-validation error when error is blank", async () => {
    makeCatmaidServer({
      "treenode/delete": () =>
        new Response(
          JSON.stringify({
            type: "StateMatchingError",
            error: "",
            detail: "Traceback (most recent call last): private server paths",
          }),
          { status: 400 },
        ),
    });

    await expect(makeClient().deleteNode(7n)).rejects.toMatchObject({
      name: "CatmaidStateValidationError",
      message:
        "CATMAID rejected the edit because the inspected skeleton is out of date. Refresh the skeleton and try again.",
    });
  });

  it("keeps a CATMAID 400 that is not a stale-skeleton error as an HTTP error", async () => {
    makeCatmaidServer({
      "node/update": () =>
        makeJsonResponse(
          {
            type: "ValueError",
            error: "No valid state provided, missing edition time",
          },
          { status: 400 },
        ),
    });

    await expect(makeClient().moveNode(11n, 1, 2, 3)).rejects.toMatchObject({
      name: "HttpError",
      status: 400,
    });
  });

  it("surfaces deletion rejection instructions while preserving HTTP metadata", async () => {
    const message =
      "This skeleton is associated with a task and cannot be deleted. Link the task to a different skeleton first.";
    const payload = {
      error: message,
      meta: { code: "task_skeleton_final_node" },
    };
    const response = makeJsonResponse(payload, {
      status: 409,
      statusText: "Conflict",
    });
    makeCatmaidServer({ "treenode/delete": () => response });

    await expect(makeClient().deleteNode(7n)).rejects.toMatchObject({
      name: "HttpError",
      status: 409,
      response,
      message: `Fetching "https://catmaid.example/1/treenode/delete" resulted in HTTP error 409: Conflict. ${message}`,
    });
    await expect(response.json()).resolves.toEqual(payload);
  });
});

describe("CatmaidClient authenticated requests", () => {
  const skeletonReply = () =>
    makeJsonResponse([[[17, null, 2, 1, 2, 3, 2000, 5]], [], {}, [], []]);

  it("retries a request refused to the anonymous token with a personal token", async () => {
    const { provider, invalidCredentials } = makeCredentialsProvider(
      { token: "anonymous-token", kind: "anonymous" },
      { token: "personal-token", kind: "personal" },
    );
    const requests = makeCatmaidServer({
      "skeletons/2/compact-detail": ({ init }) =>
        new Headers(init.headers).get("Authorization") ===
        "Token personal-token"
          ? skeletonReply()
          : makeJsonResponse({ detail: "forbidden" }, { status: 403 }),
    });

    await expect(makeClient(provider).getSkeleton(2n)).resolves.toHaveLength(1);
    expect(invalidCredentials).toEqual([
      undefined,
      { token: "anonymous-token", kind: "anonymous" },
    ]);
    expect(requests).toHaveLength(2);
  });

  it("does not retry a request refused to a personal token", async () => {
    const { provider, invalidCredentials } = makeCredentialsProvider({
      token: "personal-token",
      kind: "personal",
    });
    const requests = makeCatmaidServer({
      "skeletons/2/compact-detail": () =>
        makeJsonResponse({ detail: "forbidden" }, { status: 403 }),
    });

    await expect(makeClient(provider).getSkeleton(2n)).rejects.toThrow(
      "HTTP error 403",
    );
    expect(invalidCredentials).toEqual([undefined]);
    expect(requests).toHaveLength(1);
  });

  it("replaces a personal token that the server no longer accepts", async () => {
    const { provider, invalidCredentials } = makeCredentialsProvider(
      { token: "expired-token", kind: "personal" },
      { token: "replacement-token", kind: "personal" },
    );
    makeCatmaidServer({
      "skeletons/2/compact-detail": ({ init }) =>
        new Headers(init.headers).get("Authorization") ===
        "Token replacement-token"
          ? skeletonReply()
          : makeJsonResponse({ detail: "invalid" }, { status: 401 }),
    });

    await expect(makeClient(provider).getSkeleton(2n)).resolves.toHaveLength(1);
    expect(invalidCredentials).toEqual([
      undefined,
      { token: "expired-token", kind: "personal" },
    ]);
  });

  it("sends an edit only once when the gateway times out, because CATMAID may have saved it", async () => {
    const { provider, invalidCredentials } = makeCredentialsProvider({
      token: "personal-token",
      kind: "personal",
    });
    const requests = makeCatmaidServer({
      "node/update": () => makeJsonResponse({}, { status: 504 }),
    });

    await expect(makeClient(provider).moveNode(11n, 1, 2, 3)).rejects.toThrow(
      "HTTP error 504",
    );
    expect(invalidCredentials).toEqual([undefined]);
    expect(requests).toHaveLength(1);
  });

  it("sends an edit again with a new token after CATMAID rejects the old one", async () => {
    const { provider, invalidCredentials } = makeCredentialsProvider(
      { token: "expired-token", kind: "personal" },
      { token: "new-token", kind: "personal" },
    );
    const requests = makeCatmaidServer({
      "node/update": ({ init }) =>
        new Headers(init.headers).get("Authorization") === "Token new-token"
          ? makeJsonResponse({})
          : makeJsonResponse({ detail: "expired" }, { status: 401 }),
    });

    await makeClient(provider).moveNode(11n, 1, 2, 3);

    expect(invalidCredentials).toEqual([
      undefined,
      { token: "expired-token", kind: "personal" },
    ]);
    expect(requests).toHaveLength(2);
    expect(getForm(requests[1]).get("t[0][0]")).toBe("11");
  });

  it("sends an edit as a form with the user's token", async () => {
    const requests = makeCatmaidServer({
      "node/update": () => makeJsonResponse({}),
    });

    await makeClient().moveNode(11n, 1, 2, 3);

    const headers = new Headers(requests[0].init.headers);
    expect(headers.get("Authorization")).toBe("Token token");
    expect(headers.get("Content-Type")).toBe(
      "application/x-www-form-urlencoded",
    );
  });
});
