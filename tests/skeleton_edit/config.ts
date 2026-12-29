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
 * @file Defines the Playwright projects that run the skeleton edit suites
 * against the mock CATMAID server and against a real CATMAID in Docker.
 */

import { defineConfig, type Project } from "@playwright/test";

const shared: Project = {
  testDir: "tests/skeleton_edit",
  fullyParallel: false,
  retries: 0,
  timeout: 45_000,
  expect: { timeout: 10_000 },
};

const use: Project["use"] = {
  browserName: "chromium",
  viewport: { width: 1280, height: 1000 },
  headless: true,
  screenshot: "only-on-failure",
  serviceWorkers: "block",
  launchOptions: {
    args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
  },
};

export default defineConfig({
  projects: [
    {
      ...shared,
      name: "skeleton-browser-integration",
      testMatch: "*.browser_integration.ts",
      outputDir: "test-results/skeleton-browser-integration",
      use: { ...use, trace: "retain-on-failure" },
    },
    {
      ...shared,
      name: "catmaid-docker",
      testMatch: "*.e2e.ts",
      outputDir: "test-results/catmaid-docker",
      // Traces of requests to a real CATMAID would hold its API token.
      use: { ...use, trace: "off" },
    },
  ],
});
