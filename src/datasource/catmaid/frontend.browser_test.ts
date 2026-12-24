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

import { CredentialsProvider } from "#src/credentials_provider/index.js";
import type { CatmaidToken } from "#src/datasource/catmaid/api.js";
import { CatmaidDataSourceProvider } from "#src/datasource/catmaid/frontend.js";
import type { GetDataSourceOptions } from "#src/datasource/index.js";
import type { MultiscaleSpatiallyIndexedSkeletonSource } from "#src/skeleton/spatial/frontend.js";

function makeCatmaidServer(stackMetadata: object) {
  vi.stubGlobal("fetch", async (input: string) => {
    const path = new URL(input).pathname;
    if (path === "/1/stacks") return Response.json([{ id: 7 }]);
    if (path === "/1/stack/7/info") {
      return Response.json({
        dimension: { x: 10, y: 20, z: 30 },
        resolution: { x: 2, y: 3, z: 4 },
        translation: { x: 5, y: 6, z: 7 },
        metadata: {
          spatial: [{ chunk_size: [100, 100, 100], limit: 10 }],
          ...stackMetadata,
        },
      });
    }
    throw new Error(`Unexpected request for ${input}`);
  });
}

function makeGetOptions() {
  const credentialsProvider =
    new (class extends CredentialsProvider<CatmaidToken> {
      get = async () => ({
        generation: 1,
        credentials: { token: "token", kind: "personal" as const },
      });
    })();
  return {
    providerUrl: "https://catmaid.example/1",
    registry: {
      credentialsManager: { getCredentialsProvider: () => credentialsProvider },
      chunkManager: {
        memoize: {
          getAsync: (
            _key: unknown,
            options: object,
            getter: (options: object) => Promise<unknown>,
          ) => getter(options),
        },
      },
    },
  } as unknown as GetDataSourceOptions;
}

async function getSkeletonSource() {
  const dataSource = await new CatmaidDataSourceProvider().get(
    makeGetOptions(),
  );
  return dataSource.subsources[0].subsource
    .spatialSkeleton as MultiscaleSpatiallyIndexedSkeletonSource;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("CATMAID data source", () => {
  it("a read-only CATMAID stack offers no edits", async () => {
    makeCatmaidServer({ read_only: true });

    expect((await getSkeletonSource()).editableSource).toBeUndefined();
  });

  it("a stack with read_only false is editable", async () => {
    makeCatmaidServer({ read_only: false });

    expect((await getSkeletonSource()).editableSource).toBeDefined();
  });
});
