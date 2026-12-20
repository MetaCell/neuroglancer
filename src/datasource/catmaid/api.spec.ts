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
});
