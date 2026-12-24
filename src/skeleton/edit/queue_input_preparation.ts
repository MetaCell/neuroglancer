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
 * @file Prepares the complete skeletons that an edit command needs as its queue
 * input.
 */

import type { SpatialSkeletonEditSession } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import type {
  SpatialSkeletonCommandContext,
  SpatialSkeletonEditCommand,
} from "#src/skeleton/edit_queue/edit_commands.js";
import { SPATIAL_SKELETON_ACTION_DESCRIPTIONS } from "#src/skeleton/edit_queue/edit_commands.js";
import { SpatialSkeletonInspectionRequiredError } from "#src/skeleton/edit_queue/edit_errors.js";
import type {
  SpatialSkeletonPreparedQueueInput,
  SpatialSkeletonQueueInput,
  SpatialSkeletonQueueInputPreparation,
  SpatialSkeletonQueueInputRequirement,
  SpatialSkeletonQueueInputRequirements,
} from "#src/skeleton/edit_queue/queue_input.js";
import type { SpatialSkeletonIntentKind } from "#src/skeleton/edit_queue/types.js";
import type { SpatialSkeletonInputReference } from "#src/skeleton/spatial/complete_skeleton_store.js";
import type { SpatiallyIndexedSkeletonLayer } from "#src/skeleton/spatial/skeleton_render_layer.js";

/** The skeleton layer downloads the skeletons an edit needs into the session's store. */
export interface SpatialSkeletonQueueInputContext {
  readonly spatialSkeletonEditSession: SpatialSkeletonEditSession;
  getSpatiallyIndexedSkeletonLayer(): SpatiallyIndexedSkeletonLayer | undefined;
}

type QueueInputKind = Exclude<SpatialSkeletonIntentKind, "undo">;

interface QueueInputBinding {
  readonly requirement: SpatialSkeletonQueueInputRequirement;
  readonly reference: SpatialSkeletonInputReference;
}

function releaseInputReferences(bindings: readonly QueueInputBinding[]) {
  for (const { reference } of bindings) reference.release();
}

function getActionDescription(command: SpatialSkeletonEditCommand) {
  return SPATIAL_SKELETON_ACTION_DESCRIPTIONS[command.action].supportLabel;
}

// An earlier queued merge may have moved a node into another skeleton.
function captureQueueInputRequirements(
  command: SpatialSkeletonEditCommand,
  context: SpatialSkeletonCommandContext,
  inputContext: SpatialSkeletonQueueInputContext,
) {
  const { required, loadable = [] } =
    command.getQueueInputRequirements(context);
  const { store } = inputContext.spatialSkeletonEditSession;
  const resolveSegment = (
    requirement: SpatialSkeletonQueueInputRequirement,
  ) => {
    const node =
      requirement.nodeId === undefined
        ? undefined
        : store.getNode(requirement.nodeId);
    return Object.freeze({
      ...requirement,
      segmentId: node?.segmentId ?? requirement.segmentId,
    });
  };
  return Object.freeze({
    required: Object.freeze(required.map(resolveSegment)),
    loadable: Object.freeze(loadable.map(resolveSegment)),
  });
}

function acquireInputReference(
  inputContext: SpatialSkeletonQueueInputContext,
  requirement: SpatialSkeletonQueueInputRequirement,
  command: SpatialSkeletonEditCommand,
): SpatialSkeletonInputReference {
  const { store } = inputContext.spatialSkeletonEditSession;
  const reference = store.tryAcquireInputReference(requirement);
  if (reference !== undefined) return reference;
  throw new SpatialSkeletonInspectionRequiredError(
    requirement,
    store.getSnapshot(requirement.segmentId) === undefined
      ? "skeleton-not-loaded"
      : "node-not-found",
    getActionDescription(command),
  );
}

function prepareRequiredInputBindings(
  inputContext: SpatialSkeletonQueueInputContext,
  requirements: readonly SpatialSkeletonQueueInputRequirement[],
  command: SpatialSkeletonEditCommand,
): QueueInputBinding[] {
  const bindings: QueueInputBinding[] = [];
  try {
    for (const requirement of requirements) {
      bindings.push({
        requirement,
        reference: acquireInputReference(inputContext, requirement, command),
      });
    }
    return bindings;
  } catch (error) {
    releaseInputReferences(bindings);
    throw error;
  }
}

async function loadQueueInputRequirement(
  inputContext: SpatialSkeletonQueueInputContext,
  requirement: SpatialSkeletonQueueInputRequirement,
  signal: AbortSignal,
) {
  const skeletonLayer = inputContext.getSpatiallyIndexedSkeletonLayer();
  if (skeletonLayer === undefined) {
    throw new Error(
      "No active spatial skeleton layer is available to load queue inputs.",
    );
  }
  signal.throwIfAborted();
  const { store } = inputContext.spatialSkeletonEditSession;
  const downloadOwner = {};
  let rejectAbort!: (reason: unknown) => void;
  const aborted = new Promise<never>((_resolve, reject) => {
    rejectAbort = reject;
  });
  const onAbort = () => {
    store.releaseDownloadOwner(downloadOwner);
    rejectAbort(signal.reason);
  };
  signal.addEventListener("abort", onAbort, { once: true });
  try {
    await Promise.race([
      // The edit still needs this download if the pointer leaves the skeleton.
      store.fetchSegmentNodes(skeletonLayer, requirement.segmentId, {
        owner: downloadOwner,
      }),
      aborted,
    ]);
  } finally {
    signal.removeEventListener("abort", onAbort);
    store.releaseDownloadOwner(downloadOwner);
  }
}

function assertInputReferencesCurrent(
  bindings: readonly QueueInputBinding[],
  command: SpatialSkeletonEditCommand,
) {
  for (const { reference, requirement } of bindings) {
    if (reference.isCurrent()) continue;
    throw new SpatialSkeletonInspectionRequiredError(
      requirement,
      "skeleton-changed",
      getActionDescription(command),
    );
  }
}

/** The order within each group may differ. */
function assertQueueInputRequirementsUnchanged(
  original: SpatialSkeletonQueueInputRequirements,
  current: SpatialSkeletonQueueInputRequirements,
  command: SpatialSkeletonEditCommand,
): void {
  for (const group of ["required", "loadable"] as const) {
    const unmatched = [...(current[group] ?? [])];
    for (const requirement of original[group] ?? []) {
      const index = unmatched.findIndex(
        (candidate) =>
          candidate.segmentId === requirement.segmentId &&
          candidate.nodeId === requirement.nodeId,
      );
      if (index === -1) {
        throw new SpatialSkeletonInspectionRequiredError(
          requirement,
          "requirements-changed",
          getActionDescription(command),
        );
      }
      unmatched.splice(index, 1);
    }
    if (unmatched.length !== 0) {
      throw new SpatialSkeletonInspectionRequiredError(
        unmatched[0],
        "requirements-changed",
        getActionDescription(command),
      );
    }
  }
}

/** Binds each requirement to a reference, downloading missing skeletons in order. */
function prepareQueueInputBindings(
  inputContext: SpatialSkeletonQueueInputContext,
  command: SpatialSkeletonEditCommand,
  context: SpatialSkeletonCommandContext,
  signal: AbortSignal,
  kind: QueueInputKind,
): readonly QueueInputBinding[] | Promise<readonly QueueInputBinding[]> {
  const declared = captureQueueInputRequirements(
    command,
    context,
    inputContext,
  );
  // A Redo may download again a skeleton that eviction removed since its Execute.
  const requirements =
    kind === "execute"
      ? declared
      : {
          required: [],
          loadable: [...declared.required, ...declared.loadable],
        };
  const requiredBindings = prepareRequiredInputBindings(
    inputContext,
    requirements.required,
    command,
  );
  const session = inputContext.spatialSkeletonEditSession;
  const { store } = session;
  const loadableBindings: (QueueInputBinding | undefined)[] = [];
  const getBindings = () => [
    ...requiredBindings,
    ...loadableBindings.filter((binding) => binding !== undefined),
  ];
  try {
    // Pin every loaded input before any download can yield.
    for (const requirement of requirements.loadable) {
      const reference = store.tryAcquireInputReference(requirement);
      loadableBindings.push(
        reference === undefined ? undefined : { requirement, reference },
      );
    }
    assertInputReferencesCurrent(getBindings(), command);
    if (loadableBindings.every((binding) => binding !== undefined))
      return getBindings();
  } catch (error) {
    releaseInputReferences(getBindings());
    throw error;
  }

  return (async () => {
    try {
      for (const [index, requirement] of requirements.loadable.entries()) {
        if (loadableBindings[index] !== undefined) continue;
        session.assertEditingAllowed();
        assertInputReferencesCurrent(getBindings(), command);
        // An earlier endpoint may have downloaded the same skeleton.
        let reference = store.tryAcquireInputReference(requirement);
        if (reference === undefined) {
          await loadQueueInputRequirement(inputContext, requirement, signal);
          signal.throwIfAborted();
          session.assertEditingAllowed();
          assertInputReferencesCurrent(getBindings(), command);
          assertQueueInputRequirementsUnchanged(
            declared,
            captureQueueInputRequirements(command, context, inputContext),
            command,
          );
          reference = acquireInputReference(inputContext, requirement, command);
        }
        loadableBindings[index] = { requirement, reference };
      }
      const bindings = getBindings();
      assertInputReferencesCurrent(bindings, command);
      return bindings;
    } catch (error) {
      releaseInputReferences(getBindings());
      throw error;
    }
  })();
}

function createQueueInput(
  bindings: readonly QueueInputBinding[],
): SpatialSkeletonQueueInput {
  const segments = new Map<
    bigint,
    SpatialSkeletonQueueInput["segments"][number]
  >();
  for (const { reference } of bindings) {
    const { segmentId, skeleton, generation } = reference;
    const existing = segments.get(segmentId);
    if (existing === undefined) {
      segments.set(
        segmentId,
        Object.freeze({ segmentId, skeleton, generation }),
      );
      continue;
    }
    if (existing.skeleton !== skeleton || existing.generation !== generation) {
      throw new Error(
        `Queue input requirements for segment ${segmentId} resolved to different complete skeletons.`,
      );
    }
  }
  return Object.freeze({ segments: Object.freeze([...segments.values()]) });
}

/** `validate` never downloads. `acquire` downloads the missing skeletons. */
export function createSpatialSkeletonQueueInputPreparation(
  inputContext: SpatialSkeletonQueueInputContext,
  command: SpatialSkeletonEditCommand,
): SpatialSkeletonQueueInputPreparation {
  const session = inputContext.spatialSkeletonEditSession;
  const { store } = session;
  const identities = session.getEditingIdentityService();
  const context = { identities };
  let protectedSegmentIds:
    | {
        readonly storeGenerationClock: number;
        readonly previewGeneration: number;
        readonly mappingGeneration: number;
        readonly segmentIds: readonly bigint[];
      }
    | undefined;
  return Object.freeze({
    getProtectedSegmentIds() {
      if (
        protectedSegmentIds !== undefined &&
        protectedSegmentIds.storeGenerationClock === store.generationClock &&
        protectedSegmentIds.previewGeneration === identities.generation &&
        protectedSegmentIds.mappingGeneration === identities.mappingGeneration
      ) {
        return protectedSegmentIds.segmentIds;
      }
      const requirements = captureQueueInputRequirements(
        command,
        context,
        inputContext,
      );
      const segmentIds = Object.freeze([
        ...new Set(
          [...requirements.required, ...requirements.loadable].map(
            ({ segmentId }) => segmentId,
          ),
        ),
      ]);
      // Read after the capture, which may bind new logical ids.
      protectedSegmentIds = {
        storeGenerationClock: store.generationClock,
        previewGeneration: identities.generation,
        mappingGeneration: identities.mappingGeneration,
        segmentIds,
      };
      return segmentIds;
    },
    validate(kind: QueueInputKind) {
      session.assertEditingAllowed();
      const requirements = captureQueueInputRequirements(
        command,
        context,
        inputContext,
      );
      const bindings =
        kind === "execute"
          ? prepareRequiredInputBindings(
              inputContext,
              requirements.required,
              command,
            )
          : requirements.required.flatMap((requirement) => {
              const reference = store.tryAcquireInputReference(requirement);
              return reference === undefined
                ? []
                : [{ requirement, reference }];
            });
      return () => releaseInputReferences(bindings);
    },
    async acquire(
      signal: AbortSignal,
      kind: QueueInputKind,
    ): Promise<SpatialSkeletonPreparedQueueInput> {
      signal.throwIfAborted();
      session.assertEditingAllowed();
      const bindings = await prepareQueueInputBindings(
        inputContext,
        command,
        context,
        signal,
        kind,
      );
      const release = () => releaseInputReferences(bindings);
      try {
        signal.throwIfAborted();
        session.assertEditingAllowed();
        assertInputReferencesCurrent(bindings, command);
        return Object.freeze({
          input: createQueueInput(bindings),
          assertCurrent: () => {
            signal.throwIfAborted();
            session.assertEditingAllowed();
            assertInputReferencesCurrent(bindings, command);
          },
          release,
        });
      } catch (error) {
        release();
        throw error;
      }
    },
  });
}
