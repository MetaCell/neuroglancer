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

import { describe, expect, it } from "vitest";

import { CredentialsProvider } from "#src/credentials_provider/index.js";
import {
  CatmaidClient,
  type CatmaidToken,
} from "#src/datasource/catmaid/api.js";
import { CatmaidSpatialSkeletonEditCommands } from "#src/datasource/catmaid/spatial_skeleton_edit/command_factories.js";
import type {
  SpatialSkeletonCommandContext,
  SpatialSkeletonEditPlannerSetupContext,
} from "#src/skeleton/edit_queue/api.js";

function makeCommands() {
  return new CatmaidSpatialSkeletonEditCommands({
    getClient: () => ({}) as CatmaidClient,
  });
}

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

function makeCommandContext() {
  return {
    identities: {
      getOrCreateNodeHandle: () => ({}),
      getOrCreateSegmentHandle: () => ({}),
      resolveNode: () => undefined,
      resolveSegment: () => undefined,
    },
  } as unknown as SpatialSkeletonCommandContext;
}

describe("CATMAID edit commands", () => {
  it("rejects an insert with no children, a repeated child, or a child that is not an ID", () => {
    const commands = makeCommands();
    for (const children of [[], [2n, 2n], [NaN]]) {
      expect(() =>
        commands.insertNodesCommand.createCommand({
          skeletonId: 23n,
          parentNodeId: 1n,
          childNodeIds: children,
          positionInModelSpace: [1, 2, 3],
        }),
      ).toThrow(/invalid payload/);
    }
  });

  it("refuses a move whose node is malformed, naming the command", () => {
    expect(() =>
      makeCommands().moveNodesCommand.createCommand({
        node: {},
        nextPositionInModelSpace: new Float32Array([7, 8, 9]),
      }),
    ).toThrow("CATMAID move-node command received an invalid payload.");
  });
});

describe("CATMAID queue input requirements", () => {
  it("a merge needs the first skeleton loaded and loads the second on demand", () => {
    const source = { segmentId: 7n, nodeId: 11n };
    const target = { segmentId: 8n, nodeId: 12n };
    const command = makeCommands().mergeSkeletonsCommand.createCommand({
      firstNode: source,
      secondNode: target,
    });
    expect(command.getQueueInputRequirements(makeCommandContext())).toEqual({
      required: [source],
      loadable: [target],
    });
  });
});

describe("CATMAID edit request lanes", () => {
  it("two layers on the same CATMAID project share one request lane", () => {
    const getEditRequestScope = (baseUrl: string) =>
      new CatmaidSpatialSkeletonEditCommands({
        getClient: () => makeClient(baseUrl),
      }).editPlannerProvider.createPlanner(
        {} as SpatialSkeletonEditPlannerSetupContext,
      ).editRequestAdapter.editRequestScope;

    expect(getEditRequestScope("https://catmaid.example/tracing/")).toBe(
      getEditRequestScope("https://catmaid.example/tracing?pid=1#view"),
    );
  });
});
