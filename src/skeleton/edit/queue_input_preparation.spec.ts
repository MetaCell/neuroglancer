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
import {
  CatmaidClient,
  type CatmaidToken,
} from "#src/datasource/catmaid/api.js";
import { CatmaidSpatialSkeletonEditCommands } from "#src/datasource/catmaid/spatial_skeleton_edit/command_factories.js";
import type { SkeletonNode } from "#src/skeleton/api.js";
import { SkeletonEdgeDirection } from "#src/skeleton/api.js";
import type { SpatialSkeletonQueueInputContext } from "#src/skeleton/edit/queue_input_preparation.js";
import { createSpatialSkeletonQueueInputPreparation } from "#src/skeleton/edit/queue_input_preparation.js";
import {
  ensureSpatialSkeletonEditQueue,
  SpatialSkeletonEditSession,
} from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type { EditableSkeletonSource } from "#src/skeleton/edit_queue/api.js";
import type { SpatialSkeletonEditCommand } from "#src/skeleton/edit_queue/edit_commands.js";
import { SpatialSkeletonActions } from "#src/skeleton/edit_queue/edit_commands.js";
import type { SpatialSkeletonQueueInputRequirement } from "#src/skeleton/edit_queue/queue_input.js";
import { SpatialSkeletonReloadRequiredError } from "#src/skeleton/edit_queue/types.js";
import { CompleteSkeletonStore } from "#src/skeleton/spatial/complete_skeleton_store.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";

let lastProjectId = 0;

function makeClient() {
  const credentialsProvider =
    new (class extends CredentialsProvider<CatmaidToken> {
      get = async () => ({
        generation: 1,
        credentials: { token: "token", kind: "personal" as const },
      });
    })();
  return new CatmaidClient(
    "https://catmaid.example",
    ++lastProjectId,
    credentialsProvider,
  );
}

function makeWholeSkeletonReads(
  getSkeleton: (
    skeletonId: bigint,
    options: { signal: AbortSignal },
  ) => Promise<SkeletonNode[]>,
) {
  return {
    edgeDirection: SkeletonEdgeDirection.CHILD_TO_PARENT,
    getSkeletonManifest: async () => ({ fragmentKeys: ["skeleton"] }),
    getSkeletonFragment: async (
      skeletonId: bigint,
      _fragmentKey: string,
      signal: AbortSignal,
    ) => ({ nodes: await getSkeleton(skeletonId, { signal }), edges: [] }),
  };
}

function makeOneNodeSkeleton(segmentId: bigint): SkeletonNode[] {
  return [{ nodeId: segmentId * 10n, segmentId, position: [0, 0, 0] }];
}

function makeQueueInputLayer(
  loadedSegmentIds: readonly bigint[] = [],
  options: { downloadLimit?: number } = {},
) {
  const getSkeleton = vi.fn(
    async (segmentId: bigint, _options: { signal: AbortSignal }) =>
      makeOneNodeSkeleton(segmentId),
  );
  const store = new CompleteSkeletonStore();
  const session = new SpatialSkeletonEditSession(store);
  store.replaceSegmentNodes(
    loadedSegmentIds.map((segmentId) => [
      segmentId,
      makeOneNodeSkeleton(segmentId),
    ]),
  );
  const client = makeClient();
  const commands = new CatmaidSpatialSkeletonEditCommands({
    getClient: () => client,
  });
  const skeletonSource = {
    ...makeWholeSkeletonReads(getSkeleton),
    editPlannerProvider: commands.editPlannerProvider,
  };
  const skeletonLayer = {
    fragmentSource: skeletonSource,
    ...(options.downloadLimit === undefined
      ? {}
      : {
          chunkManager: {
            chunkQueueManager: {
              capacities: {
                download: { itemLimit: { value: options.downloadLimit } },
              },
            },
          },
        }),
  } as unknown as SpatiallyIndexedSkeletonLayer;
  const layer: SpatialSkeletonQueueInputContext = {
    spatialSkeletonEditSession: session,
    getSpatiallyIndexedSkeletonLayer: () => skeletonLayer,
  };
  ensureSpatialSkeletonEditQueue(
    layer,
    skeletonSource as unknown as EditableSkeletonSource,
  );
  return { layer, session, store, commands, skeletonLayer, getSkeleton };
}

function makeQueueInputCommand(
  required: readonly SpatialSkeletonQueueInputRequirement[],
  loadable: readonly SpatialSkeletonQueueInputRequirement[] = [],
): SpatialSkeletonEditCommand {
  return {
    action: SpatialSkeletonActions.moveNodes,
    label: "Test edit",
    payload: Object.freeze({}),
    getQueueInputRequirements: () => ({ required, loadable }),
  };
}

async function flushMicrotasks() {
  for (let index = 0; index < 10; ++index) await Promise.resolve();
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("skeletons an edit reads", () => {
  it("queues an edit before downloading the skeleton it merges with", async () => {
    vi.stubGlobal("fetch", () => new Promise(() => {}));
    const { layer, session, commands, getSkeleton } = makeQueueInputLayer([
      11n,
    ]);
    const command = commands.mergeSkeletonsCommand.createCommand({
      firstNode: { nodeId: 110n, segmentId: 11n },
      secondNode: { nodeId: 210n, segmentId: 21n },
    });

    const execution = session.executeEdit(
      command,
      createSpatialSkeletonQueueInputPreparation(layer, command),
    );
    void execution.catch(() => undefined);

    expect(session.getEditQueueRows()).toHaveLength(1);
    expect(getSkeleton).not.toHaveBeenCalled();
    await flushMicrotasks();
    expect(getSkeleton.mock.calls.map((call) => call[0])).toEqual([21n]);
    session.dispose();
  });

  it("gives an edit each skeleton once when it names one twice", async () => {
    const { layer, store } = makeQueueInputLayer();
    store.replaceSegmentNodes([
      [11n, [{ nodeId: 12n, segmentId: 11n, position: [0, 0, 0] }]],
      [21n, [{ nodeId: 22n, segmentId: 21n, position: [0, 0, 0] }]],
    ]);
    const preparation = createSpatialSkeletonQueueInputPreparation(
      layer,
      makeQueueInputCommand(
        [{ segmentId: 11n }, { segmentId: 11n, nodeId: 12n }],
        [{ segmentId: 21n }],
      ),
    );

    const releaseValidation = preparation.validate("execute");
    const prepared = await preparation.acquire(
      new AbortController().signal,
      "execute",
    );

    expect(prepared.input.segments.map(({ segmentId }) => segmentId)).toEqual([
      11n,
      21n,
    ]);
    prepared.release();
    releaseValidation();
  });

  it("an edit that needs no existing skeleton, such as a new skeleton's first node, starts without a download", async () => {
    const { layer, getSkeleton } = makeQueueInputLayer();
    const preparation = createSpatialSkeletonQueueInputPreparation(
      layer,
      makeQueueInputCommand([]),
    );

    const prepared = await preparation.acquire(
      new AbortController().signal,
      "execute",
    );

    expect(prepared.input).toEqual({ segments: [] });
    expect(getSkeleton).not.toHaveBeenCalled();
    prepared.release();
  });

  it("an edit uses the skeleton as it is when its turn comes, not as it was when the edit was queued", async () => {
    const { layer, store } = makeQueueInputLayer([11n]);
    const preparation = createSpatialSkeletonQueueInputPreparation(
      layer,
      makeQueueInputCommand([{ segmentId: 11n }]),
    );
    const releaseValidation = preparation.validate("execute");

    store.replaceSegmentNodes([[11n, makeOneNodeSkeleton(11n)]]);
    const prepared = await preparation.acquire(
      new AbortController().signal,
      "execute",
    );

    expect(prepared.input.segments[0].generation).toBe(
      store.getSegmentGeneration(11n),
    );
    prepared.assertCurrent();
    prepared.release();
    releaseValidation();
  });

  it("an edit follows its node into the skeleton that an earlier queued merge moved it to", async () => {
    const { layer, store } = makeQueueInputLayer();
    store.replaceSegmentNodes([
      [11n, [{ nodeId: 12n, segmentId: 11n, position: [0, 0, 0] }]],
      [21n, [{ nodeId: 22n, segmentId: 21n, position: [0, 0, 0] }]],
    ]);
    const preparation = createSpatialSkeletonQueueInputPreparation(
      layer,
      makeQueueInputCommand([{ segmentId: 11n, nodeId: 12n }]),
    );
    const releaseValidation = preparation.validate("execute");
    expect(preparation.getProtectedSegmentIds()).toEqual([11n]);

    store.replaceSegmentNodes([
      [11n, []],
      [
        21n,
        [
          { nodeId: 12n, segmentId: 21n, position: [0, 0, 0] },
          { nodeId: 22n, segmentId: 21n, position: [0, 0, 0] },
        ],
      ],
    ]);

    expect(preparation.getProtectedSegmentIds()).toEqual([21n]);
    const prepared = await preparation.acquire(
      new AbortController().signal,
      "execute",
    );
    expect(prepared.input.segments[0].segmentId).toBe(21n);
    prepared.release();
    releaseValidation();
  });

  it("a skeleton a queued edit needs stays loaded after the edit's node moves into it", async () => {
    vi.stubGlobal("fetch", () => new Promise(() => {}));
    const { layer, session, store, commands, getSkeleton } =
      makeQueueInputLayer();
    getSkeleton.mockImplementationOnce(() => new Promise(() => {}));
    store.replaceSegmentNodes([
      [11n, [{ nodeId: 12n, segmentId: 11n, position: [0, 0, 0] }]],
      [21n, [{ nodeId: 22n, segmentId: 21n, position: [0, 0, 0] }]],
    ]);
    const command = commands.mergeSkeletonsCommand.createCommand({
      firstNode: { nodeId: 12n, segmentId: 11n },
      secondNode: { nodeId: 310n, segmentId: 31n },
    });
    const execution = session.executeEdit(
      command,
      createSpatialSkeletonQueueInputPreparation(layer, command),
    );
    void execution.catch(() => undefined);
    await flushMicrotasks();
    store.evictInactive([]);

    store.replaceSegmentNodes([
      [11n, []],
      [
        21n,
        [
          { nodeId: 12n, segmentId: 21n, position: [0, 0, 0] },
          { nodeId: 22n, segmentId: 21n, position: [0, 0, 0] },
        ],
      ],
    ]);
    store.evictInactive([]);

    expect(store.getNode(12n)?.segmentId).toBe(21n);
    session.dispose();
  });

  it("abandons an edit whose skeleton changes during a download", async () => {
    const { layer, store, getSkeleton } = makeQueueInputLayer([11n]);
    const download = Promise.withResolvers<void>();
    getSkeleton.mockImplementationOnce(async () => {
      await download.promise;
      return [];
    });

    const acquiring = createSpatialSkeletonQueueInputPreparation(
      layer,
      makeQueueInputCommand([{ segmentId: 11n }], [{ segmentId: 21n }]),
    ).acquire(new AbortController().signal, "execute");
    store.replaceSegmentNodes([[11n, []]]);
    download.resolve();

    await expect(acquiring).rejects.toMatchObject({
      reason: "skeleton-changed",
    });
  });

  it("abandons an edit whose target changes during a download", async () => {
    const { layer, getSkeleton } = makeQueueInputLayer([11n]);
    const download = Promise.withResolvers<void>();
    getSkeleton.mockImplementationOnce(async () => {
      await download.promise;
      return [];
    });
    let target = 21n;
    const command = {
      ...makeQueueInputCommand([]),
      getQueueInputRequirements: () => ({
        required: [{ segmentId: 11n }],
        loadable: [{ segmentId: target }],
      }),
    };

    const acquiring = createSpatialSkeletonQueueInputPreparation(
      layer,
      command,
    ).acquire(new AbortController().signal, "execute");
    target = 31n;
    download.resolve();

    await expect(acquiring).rejects.toMatchObject({
      reason: "requirements-changed",
    });
  });

  it("canceling an edit during a download frees its skeletons at once and ignores the late download", async () => {
    const { layer, store, getSkeleton } = makeQueueInputLayer([11n]);
    const download = Promise.withResolvers<void>();
    let downloadSignal: AbortSignal | undefined;
    getSkeleton.mockImplementationOnce(async (_segmentId, { signal }) => {
      downloadSignal = signal;
      await download.promise;
      return [];
    });
    const controller = new AbortController();
    const acquiring = createSpatialSkeletonQueueInputPreparation(
      layer,
      makeQueueInputCommand([{ segmentId: 11n }], [{ segmentId: 21n }]),
    ).acquire(controller.signal, "execute");
    await flushMicrotasks();
    expect(downloadSignal?.aborted).toBe(false);

    const reason = new DOMException("Canceled", "AbortError");
    controller.abort(reason);

    await expect(acquiring).rejects.toBe(reason);
    expect(downloadSignal?.aborted).toBe(true);
    store.evictInactive([]);
    expect(store.getSegmentNodes(11n)).toBeUndefined();
    download.resolve();
    await flushMicrotasks();
    expect(store.getSegmentNodes(21n)).toBeUndefined();
  });

  it("downloads an edit's other skeletons in the order the edit lists them", async () => {
    const { layer, getSkeleton } = makeQueueInputLayer([11n]);

    const prepared = await createSpatialSkeletonQueueInputPreparation(
      layer,
      makeQueueInputCommand(
        [{ segmentId: 11n }],
        [{ segmentId: 31n }, { segmentId: 21n }],
      ),
    ).acquire(new AbortController().signal, "execute");

    expect(getSkeleton.mock.calls.map((call) => call[0])).toEqual([31n, 21n]);
    expect(prepared.input.segments.map(({ segmentId }) => segmentId)).toEqual([
      11n,
      31n,
      21n,
    ]);
    prepared.release();
  });

  it("an edit's download goes ahead of display downloads", async () => {
    const { layer, store, skeletonLayer, getSkeleton } = makeQueueInputLayer(
      [11n],
      { downloadLimit: 1 },
    );
    const firstDisplayDownload = Promise.withResolvers<SkeletonNode[]>();
    getSkeleton.mockImplementationOnce(() => firstDisplayDownload.promise);
    void store.fetchSegmentNodes(skeletonLayer, 31n);
    void store.fetchSegmentNodes(skeletonLayer, 41n).catch(() => undefined);
    const acquiring = createSpatialSkeletonQueueInputPreparation(
      layer,
      makeQueueInputCommand([{ segmentId: 11n }], [{ segmentId: 21n }]),
    ).acquire(new AbortController().signal, "execute");
    await flushMicrotasks();

    firstDisplayDownload.resolve([]);
    (await acquiring).release();

    expect(getSkeleton.mock.calls[1][0]).toBe(21n);
  });

  it("frees an edit's skeletons when a download fails", async () => {
    const { layer, store, getSkeleton } = makeQueueInputLayer([11n]);
    const error = new Error("Unavailable");
    getSkeleton.mockRejectedValueOnce(error);

    await expect(
      createSpatialSkeletonQueueInputPreparation(
        layer,
        makeQueueInputCommand([{ segmentId: 11n }], [{ segmentId: 21n }]),
      ).acquire(new AbortController().signal, "execute"),
    ).rejects.toBe(error);

    store.evictInactive([]);
    expect(store.getSegmentNodes(11n)).toBeUndefined();
  });

  it("refuses an edit once a page reload is required", () => {
    const { layer, session } = makeQueueInputLayer([11n]);
    session.markReloadRequired(
      { reason: "authority-indeterminate", intentId: 1 },
      { origin: undefined },
    );

    expect(() =>
      createSpatialSkeletonQueueInputPreparation(
        layer,
        makeQueueInputCommand([{ segmentId: 11n }]),
      ).validate("execute"),
    ).toThrow(SpatialSkeletonReloadRequiredError);
  });

  it("abandons an edit when a page reload becomes required during its download", async () => {
    const { layer, session, getSkeleton } = makeQueueInputLayer([11n]);
    const download = Promise.withResolvers<void>();
    getSkeleton.mockImplementationOnce(async () => {
      await download.promise;
      return [];
    });
    const acquiring = createSpatialSkeletonQueueInputPreparation(
      layer,
      makeQueueInputCommand([{ segmentId: 11n }], [{ segmentId: 21n }]),
    ).acquire(new AbortController().signal, "execute");

    session.markReloadRequired(
      { reason: "authority-indeterminate", intentId: 1 },
      { origin: undefined },
    );
    download.resolve();

    await expect(acquiring).rejects.toBeInstanceOf(
      SpatialSkeletonReloadRequiredError,
    );
  });

  it("Redo downloads again a skeleton that left the cache before the edit first ran", async () => {
    const { layer, store, getSkeleton } = makeQueueInputLayer([11n]);
    const preparation = createSpatialSkeletonQueueInputPreparation(
      layer,
      makeQueueInputCommand([{ segmentId: 11n }], [{ segmentId: 21n }]),
    );
    preparation.validate("execute")();
    store.evictInactive([]);

    const releaseValidation = preparation.validate("redo");
    const prepared = await preparation.acquire(
      new AbortController().signal,
      "redo",
    );

    expect(getSkeleton.mock.calls.map((call) => call[0])).toEqual([11n, 21n]);
    expect(prepared.input.segments.map(({ segmentId }) => segmentId)).toEqual([
      11n,
      21n,
    ]);
    prepared.release();
    releaseValidation();
  });
});
