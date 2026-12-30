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
import { startCatmaidDocker } from "./catmaid_docker.js";

const { execFileAsync } = vi.hoisted(() => ({ execFileAsync: vi.fn() }));
vi.mock("node:child_process", async () => {
  const { promisify } = await import("node:util");
  const mock = {
    execFile: Object.assign(vi.fn(), {
      [promisify.custom]: execFileAsync,
    }),
  };
  return { ...mock, default: mock };
});

afterEach(() => {
  execFileAsync.mockReset();
  vi.restoreAllMocks();
});

describe("CATMAID Docker startup failure", () => {
  it("a failed start removes its containers and keeps the startup error", async () => {
    const startupError = new Error("Docker startup failed");
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.spyOn(console, "log").mockImplementation(() => {});
    execFileAsync.mockImplementation(async (_file: string, args: string[]) => {
      if (args.includes("up")) throw startupError;
      return { stdout: "", stderr: "" };
    });
    await expect(startCatmaidDocker()).rejects.toBe(startupError);
    expect(execFileAsync.mock.calls.at(-1)![1].slice(-3)).toEqual([
      "down",
      "--volumes",
      "--remove-orphans",
    ]);
  });

  it("a bad bootstrap file fails without revealing the API token", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.spyOn(console, "log").mockImplementation(() => {});
    execFileAsync.mockImplementation(async (_file: string, args: string[]) => {
      if (args.includes("port"))
        return { stdout: "127.0.0.1:8123\n", stderr: "" };
      if (args.includes("exec"))
        return { stdout: '{"apiToken": "secret-token"', stderr: "" };
      return { stdout: "", stderr: "" };
    });
    const failure = await startCatmaidDocker().catch((error: Error) => error);
    expect(failure).toBeInstanceOf(Error);
    expect((failure as Error).message).not.toContain("secret-token");
  });
});
