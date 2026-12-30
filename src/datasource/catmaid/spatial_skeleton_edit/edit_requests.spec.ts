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

import { afterEach, describe, expect, it, vi } from "vitest";

import {
  CredentialsProvider,
  type CredentialsWithGeneration,
} from "#src/credentials_provider/index.js";
import {
  CatmaidClient,
  type CatmaidToken,
} from "#src/datasource/catmaid/api.js";
import {
  CatmaidEditRequests,
  type CatmaidEditRequest,
} from "#src/datasource/catmaid/spatial_skeleton_edit/edit_requests.js";

function makeCredentialsProvider(
  get: () => Promise<CredentialsWithGeneration<CatmaidToken>>,
) {
  return new (class extends CredentialsProvider<CatmaidToken> {
    get = get;
  })();
}

function makeRequests(
  credentialsProvider = makeCredentialsProvider(async () => ({
    generation: 1,
    credentials: { token: "token", kind: "personal" },
  })),
) {
  const client = new CatmaidClient(
    "https://catmaid.example",
    1,
    credentialsProvider,
  );
  return new CatmaidEditRequests(() => client, {});
}

function makeFetch(respond: () => Promise<Response>) {
  const fetch = vi.fn((_input: string, _init: RequestInit): Promise<Response> =>
    respond(),
  );
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

async function getFailure(
  requests: CatmaidEditRequests,
  editRequest: CatmaidEditRequest,
) {
  const error = await requests.commit(editRequest).then(
    () => undefined,
    (error: unknown) => error,
  );
  return requests.classifyFailure(error);
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("CatmaidEditRequests", () => {
  it("sends a move to CATMAID with the node and position the edit asked for", async () => {
    const fetch = makeFetch(async () => Response.json({}));

    await makeRequests().commit({
      kind: "move-node",
      request: { nodeId: 4n, position: new Float32Array([8, 9, 10]) },
    });

    const form = fetch.mock.calls[0][1].body as URLSearchParams;
    expect([0, 1, 2, 3].map((column) => form.get(`t[0][${column}]`))).toEqual([
      "4",
      "8",
      "9",
      "10",
    ]);
  });

  it("reports CATMAID's refusal of an edit as rejected", async () => {
    makeFetch(async () =>
      Response.json({ error: "Node is locked" }, { status: 403 }),
    );

    expect(
      await getFailure(makeRequests(), {
        kind: "move-node",
        request: { nodeId: 4n, position: new Float32Array([8, 9, 10]) },
      }),
    ).toBe("rejected");
  });

  it.each([
    ["a gateway timeout", async () => new Response("", { status: 504 })],
    [
      "a lost connection",
      async (): Promise<Response> => {
        throw new TypeError("Failed to fetch");
      },
    ],
  ])("reports %s as possibly saved", async (_case, respond) => {
    makeFetch(respond);

    expect(
      await getFailure(makeRequests(), {
        kind: "move-node",
        request: { nodeId: 4n, position: new Float32Array([8, 9, 10]) },
      }),
    ).toBe("indeterminate");
  });

  it("reports a radius CATMAID cannot store as not started, without sending it", async () => {
    const fetch = makeFetch(async () => Response.json({}));

    expect(
      await getFailure(makeRequests(), {
        kind: "radius",
        request: { nodeId: 4n, radius: NaN },
      }),
    ).toBe("not-started");
    expect(fetch).not.toHaveBeenCalled();
  });

  it("reports an edit whose login was cancelled as not started, without sending it", async () => {
    const fetch = makeFetch(async () => Response.json({}));
    const cancelledLogin = makeRequests(
      makeCredentialsProvider(async () => {
        throw new Error("Login cancelled");
      }),
    );

    expect(
      await getFailure(cancelledLogin, {
        kind: "move-node",
        request: { nodeId: 4n, position: new Float32Array([8, 9, 10]) },
      }),
    ).toBe("not-started");
    expect(fetch).not.toHaveBeenCalled();
  });
});
