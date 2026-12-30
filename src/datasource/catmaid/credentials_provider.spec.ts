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
  CatmaidCredentialsProvider,
  getCatmaidTokenStorageKey,
} from "#src/datasource/catmaid/credentials_provider.js";
import { statusMessages } from "#src/status.js";

function makeAnonymousTokenServer(token = "anonymous-token") {
  const fetchMock = vi.fn().mockResolvedValue(
    new Response(JSON.stringify({ token }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

async function submitPersonalToken(token: string) {
  await vi.waitFor(() => {
    expect(
      document.querySelector('input[aria-label="CATMAID API token"]'),
    ).not.toBeNull();
  });
  const input = document.querySelector<HTMLInputElement>(
    'input[aria-label="CATMAID API token"]',
  )!;
  input.value = token;
  input.form!.dispatchEvent(
    new Event("submit", { bubbles: true, cancelable: true }),
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  sessionStorage.clear();
  for (const status of statusMessages) {
    status.dispose();
  }
});

describe("CatmaidCredentialsProvider", () => {
  it("uses anonymous credentials first when no personal token is stored", async () => {
    const fetchMock = makeAnonymousTokenServer();
    const provider = new CatmaidCredentialsProvider("https://catmaid.example");

    await expect(provider.get()).resolves.toMatchObject({
      credentials: { token: "anonymous-token", kind: "anonymous" },
    });
    expect(fetchMock).toHaveBeenCalledWith(
      "https://catmaid.example/accounts/anonymous-api-token",
      expect.objectContaining({ method: "GET" }),
    );
  });

  it("asks for a personal token when the server gives no anonymous token, and keeps it for the next visit", async () => {
    const serverUrl = "https://private-catmaid.example/catmaid";
    const fetchMock = vi
      .fn()
      .mockResolvedValue(new Response(null, { status: 404 }));
    vi.stubGlobal("fetch", fetchMock);

    const [personal] = await Promise.all([
      new CatmaidCredentialsProvider(serverUrl).get(),
      submitPersonalToken(" private-project-token "),
    ]);

    expect(personal.credentials).toEqual({
      token: "private-project-token",
      kind: "personal",
    });
    await expect(
      new CatmaidCredentialsProvider(serverUrl).get(),
    ).resolves.toMatchObject({ credentials: personal.credentials });
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it("reports any other anonymous token failure without asking for a personal token", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(null, { status: 403 })),
    );
    const provider = new CatmaidCredentialsProvider("https://catmaid.example");

    await expect(provider.get()).rejects.toMatchObject({ status: 403 });
    expect(
      document.querySelector('input[aria-label="CATMAID API token"]'),
    ).toBeNull();
  });

  it("asks for a personal token after the server refuses the anonymous token", async () => {
    makeAnonymousTokenServer();
    const provider = new CatmaidCredentialsProvider("https://catmaid.example");
    const anonymous = await provider.get();

    const personalPromise = provider.get(anonymous);
    await submitPersonalToken(" personal-token ");

    await expect(personalPromise).resolves.toMatchObject({
      credentials: { token: "personal-token", kind: "personal" },
    });
  });

  it("replaces a rejected personal token and keeps the replacement", async () => {
    sessionStorage.setItem(
      getCatmaidTokenStorageKey("https://catmaid.example"),
      "rejected-token",
    );
    const provider = new CatmaidCredentialsProvider("https://catmaid.example");
    const rejected = await provider.get();

    const replacementPromise = provider.get(rejected);
    await submitPersonalToken("replacement-token");

    await expect(replacementPromise).resolves.toMatchObject({
      credentials: { token: "replacement-token", kind: "personal" },
    });
    expect(
      sessionStorage.getItem(
        getCatmaidTokenStorageKey("https://catmaid.example"),
      ),
    ).toBe("replacement-token");
  });

  it("refuses a blank personal token and keeps asking", async () => {
    makeAnonymousTokenServer();
    const provider = new CatmaidCredentialsProvider("https://catmaid.example");
    const anonymous = await provider.get();

    const personalPromise = provider.get(anonymous);
    await submitPersonalToken("   ");
    expect(document.querySelector('[role="alert"]')?.textContent).toContain(
      "non-empty",
    );
    await submitPersonalToken("personal-token");

    await expect(personalPromise).resolves.toMatchObject({
      credentials: { token: "personal-token", kind: "personal" },
    });
  });

  it("removes the token prompt when the request is aborted", async () => {
    makeAnonymousTokenServer();
    const provider = new CatmaidCredentialsProvider("https://catmaid.example");
    const anonymous = await provider.get();
    const abortController = new AbortController();
    const reason = new Error("cancelled");

    const personalPromise = provider.get(anonymous, {
      signal: abortController.signal,
    });
    await vi.waitFor(() => {
      expect(
        document.querySelector('input[aria-label="CATMAID API token"]'),
      ).not.toBeNull();
    });
    abortController.abort(reason);

    await expect(personalPromise).rejects.toBe(reason);
    expect(
      document.querySelector('input[aria-label="CATMAID API token"]'),
    ).toBeNull();
  });
});
