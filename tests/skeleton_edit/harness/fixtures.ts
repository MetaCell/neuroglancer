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
 * @file Extends the Playwright test with a worker fixture that serves the
 * viewer, a fixture that starts a fresh mock CATMAID server for each test, and
 * a worker fixture that starts a disposable CATMAID server in Docker.
 */

import { spawn } from "node:child_process";
import path from "node:path";
import readline from "node:readline";
import { stripVTControlCharacters } from "node:util";
import { expect, test as base } from "@playwright/test";
import type { CatmaidDocker } from "./catmaid_docker.js";
import { isDockerAvailable, startCatmaidDocker } from "./catmaid_docker.js";
import type { CatmaidMockServer } from "./catmaid_mock_server.js";
import { startCatmaidMockServer } from "./catmaid_mock_server.js";

export const test = base.extend<
  { catmaidServer: CatmaidMockServer },
  { appServer: string; catmaidDocker: CatmaidDocker | undefined }
>({
  appServer: [
    // Playwright requires destructured fixture arguments even without dependencies.
    // eslint-disable-next-line no-empty-pattern
    async ({}, use) => {
      if (process.env.SKELETON_APP_URL) {
        await use(process.env.SKELETON_APP_URL);
        return;
      }
      const root = path.join(import.meta.dirname, "..", "..", "..");
      const viewerProcess = spawn(
        process.execPath,
        [
          path.join(root, "build_tools/cli.ts"),
          "serve",
          "--host",
          "127.0.0.1",
          "--port",
          "0",
        ],
        {
          cwd: root,
          stdio: ["ignore", "pipe", "pipe"],
          detached: true,
          windowsHide: true,
        },
      );
      const { promise, resolve, reject } = Promise.withResolvers<string>();
      let output = "";
      const timeout = setTimeout(
        () => reject(new Error(`Viewer startup timed out:\n${output}`)),
        150_000,
      );
      viewerProcess.on("error", reject);
      viewerProcess.on("exit", (code) =>
        reject(new Error(`Viewer exited (${code}):\n${output}`)),
      );
      const readers = [viewerProcess.stdout, viewerProcess.stderr].map(
        (input) => {
          const lines = readline.createInterface({ input });
          lines.on("line", (line) => {
            output = (output + line + "\n").slice(-8000);
            const match = stripVTControlCharacters(line).match(
              /http:\/\/127\.0\.0\.1:\d+/,
            );
            if (match !== null) resolve(match[0]);
          });
          return lines;
        },
      );
      try {
        const url = await promise;
        await expect
          .poll(
            async () => {
              try {
                return (await fetch(url)).status;
              } catch {
                return 0;
              }
            },
            { timeout: 30_000, message: "Waiting for the Neuroglancer viewer" },
          )
          .toBe(200);
        await use(url);
      } finally {
        clearTimeout(timeout);
        for (const reader of readers) reader.close();
        if (
          viewerProcess.pid !== undefined &&
          viewerProcess.exitCode === null
        ) {
          process.kill(-viewerProcess.pid, "SIGTERM");
        }
      }
    },
    { scope: "worker", timeout: 180_000 },
  ],
  baseURL: async ({ appServer }, use) => {
    await use(appServer);
  },
  catmaidServer: async (
    // eslint-disable-next-line no-empty-pattern
    {},
    use,
    testInfo,
  ) => {
    const server = await startCatmaidMockServer();
    try {
      await use(server);
      expect(server.unknownRequests).toEqual([]);
      expect(server.mutations.every(({ status }) => status === 200)).toBe(true);
      expect(server.maxInFlightMutations).toBeLessThanOrEqual(1);
    } finally {
      try {
        await testInfo.attach("catmaid-state-and-mutations", {
          body: JSON.stringify(
            {
              nodes: server.snapshot(),
              mutations: server.mutations,
              unknownRequests: server.unknownRequests,
            },
            null,
            2,
          ),
          contentType: "application/json",
        });
      } finally {
        await server.close();
      }
    }
  },
  // Listing the suites never starts Docker.
  catmaidDocker: [
    // eslint-disable-next-line no-empty-pattern
    async ({}, use) => {
      if (!(await isDockerAvailable())) {
        await use(undefined);
        return;
      }
      const server = await startCatmaidDocker();
      try {
        await use(server);
      } finally {
        try {
          expect(
            await server.remainingProjects(),
            "Every test project must be removed",
          ).toEqual([]);
        } finally {
          await server.close();
        }
      }
    },
    { scope: "worker", timeout: 660_000 },
  ],
});
