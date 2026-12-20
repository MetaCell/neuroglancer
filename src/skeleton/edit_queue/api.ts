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
 * @file Defines the planner, edit request adapter and identity contracts that
 * connect the generic edit queue to a datasource.
 */

import type {
  SkeletonFragmentSource,
  SkeletonVector,
} from "#src/skeleton/api.js";
import type {
  SpatialSkeletonEditDelta,
  CompleteSkeletonSetEntry,
} from "#src/skeleton/edit_queue/complete_skeleton_edits.js";
import type {
  SpatialSkeletonAddNodesCommandFactory,
  SpatialSkeletonDeleteNodesCommandFactory,
  SpatialSkeletonEditCommand,
  SpatialSkeletonEditNodeConfidenceCommandFactory,
  SpatialSkeletonEditNodeDescriptionCommandFactory,
  SpatialSkeletonEditNodeRadiusCommandFactory,
  SpatialSkeletonEditNodeTrueEndCommandFactory,
  SpatialSkeletonInsertNodesCommandFactory,
  SpatialSkeletonMergeSkeletonsCommandFactory,
  SpatialSkeletonMoveNodesCommandFactory,
  SpatialSkeletonRerootCommandFactory,
  SpatialSkeletonSplitSkeletonsCommandFactory,
} from "#src/skeleton/edit_queue/edit_commands.js";
import type {
  SpatialSkeletonIdentityService,
  SpatialSkeletonLogicalIdMapUpdate,
  SpatialSkeletonLogicalNodeHandle,
  SpatialSkeletonLogicalResourceHandle,
  SpatialSkeletonLogicalSegmentHandle,
} from "#src/skeleton/edit_queue/logical_id_map.js";
import type { SpatialSkeletonQueueInput } from "#src/skeleton/edit_queue/queue_input.js";
import type { SpatialSkeletonIntentKind } from "#src/skeleton/edit_queue/types.js";

export type { CompleteSkeleton } from "#src/skeleton/edit_queue/complete_skeleton.js";
export { createCompleteSkeleton } from "#src/skeleton/edit_queue/complete_skeleton.js";
export type {
  SpatialSkeletonEditDelta,
  SpatialSkeletonEditNodeAttributes,
} from "#src/skeleton/edit_queue/complete_skeleton_edits.js";
export { getSkeletonNodeChanges } from "#src/skeleton/edit_queue/complete_skeleton_edits.js";
export type {
  SpatialSkeletonAction,
  SpatialSkeletonCommandContext,
  SpatialSkeletonEditCommand,
  SpatialSkeletonEditCommandFactory,
} from "#src/skeleton/edit_queue/edit_commands.js";
export { SpatialSkeletonActions } from "#src/skeleton/edit_queue/edit_commands.js";
export { SpatialSkeletonEditConflictError } from "#src/skeleton/edit_queue/edit_errors.js";
export type {
  SpatialSkeletonQueueInput,
  SpatialSkeletonQueueInputRequirement,
  SpatialSkeletonQueueInputRequirements,
} from "#src/skeleton/edit_queue/queue_input.js";
export type {
  SpatialSkeletonIdentityService,
  SpatialSkeletonLogicalNodeHandle,
  SpatialSkeletonLogicalResourceHandle,
  SpatialSkeletonLogicalSegmentHandle,
} from "#src/skeleton/edit_queue/logical_id_map.js";
export {
  getSpatialSkeletonLogicalResourceKey,
  spatialSkeletonLogicalNode,
  spatialSkeletonLogicalSegment,
} from "#src/skeleton/edit_queue/logical_id_map.js";

/** Datasource-defined types that the queue passes between planner and adapter. */
export interface SpatialSkeletonEditTypes {
  readonly input: { readonly label: string };
  readonly plan: unknown;
  readonly preview: unknown;
  readonly inversePreview: unknown;
  readonly editRequest: unknown;
  readonly result: unknown;
  readonly reconciliation: unknown;
}

export type SpatialSkeletonIntentResourceAccess = "read" | "write";

export interface SpatialSkeletonIntentResource {
  readonly handle: SpatialSkeletonLogicalResourceHandle;
  readonly access: SpatialSkeletonIntentResourceAccess;
}

export interface SpatialSkeletonCommittedEditRequestAttempt<
  TEditRequest = unknown,
  TResult = unknown,
> {
  readonly editRequest: TEditRequest;
  readonly result: TResult;
}

export type SpatialSkeletonPreviewSelectionPin = "preserve" | "pin" | "unpin";

/** Display changes for an intent preview, keyed by logical handle so they survive id remaps. */
export interface SpatialSkeletonPreviewUiHints {
  readonly segmentVisibilityStateRemaps?: readonly {
    readonly from: SpatialSkeletonLogicalSegmentHandle;
    readonly to: SpatialSkeletonLogicalSegmentHandle;
  }[];
  readonly segmentVisibility?: readonly ((
    | { readonly segment: SpatialSkeletonLogicalSegmentHandle }
    | {
        /** The provisional id that rollback removes. */
        readonly provisionalSegmentId: bigint;
      }
  ) & {
    readonly visible: boolean;
    /** Restore this segment's visibility and star state from before the preview. */
    readonly restoreVisibilityState?: true;
    readonly unlessHiddenSegmentsDrawn?: true;
    readonly temporaryVisible?: boolean;
    readonly starred?: boolean;
    readonly deselect?: boolean;
    readonly select?: SpatialSkeletonPreviewSelectionPin;
  })[];
  readonly selectedNode?:
    | {
        readonly kind: "select";
        readonly node: SpatialSkeletonLogicalNodeHandle;
        readonly segment?: SpatialSkeletonLogicalSegmentHandle;
        readonly position?: SkeletonVector;
        readonly pin?: SpatialSkeletonPreviewSelectionPin;
        readonly moveView?: boolean;
      }
    | {
        readonly kind: "refresh-if-selected";
        readonly node: SpatialSkeletonLogicalNodeHandle;
        readonly segment?: SpatialSkeletonLogicalSegmentHandle;
        readonly position?: SkeletonVector;
      }
    | { readonly kind: "clear" };
  /** Keeps these complete skeletons loaded even while hidden. */
  readonly retainSegments?: readonly SpatialSkeletonLogicalSegmentHandle[];
}

/** Complete skeletons from inspection that seed a preview with no baseline yet. */
export interface SpatialSkeletonPreviewInspectionSeed {
  readonly segments: readonly CompleteSkeletonSetEntry[];
  readonly authoritativeBindings: SpatialSkeletonLogicalIdMapUpdate<
    bigint,
    bigint
  >;
  readonly expectedCacheGenerations: ReadonlyMap<bigint, number>;
}

export interface SpatialSkeletonPreviewIntentDelta {
  readonly delta: SpatialSkeletonEditDelta;
  /** Fills only segments missing from the baseline and never replaces a confirmed one. */
  readonly inspectionSeed?: SpatialSkeletonPreviewInspectionSeed;
  /** Physical ids that exist only until the authority returns its bindings. */
  readonly provisionalBindings?: SpatialSkeletonLogicalIdMapUpdate<
    bigint,
    bigint
  >;
  /** Applied once, after the intent preview is shown. */
  readonly uiHints?: SpatialSkeletonPreviewUiHints;
  /** Applied after the preview is rejected or canceled and later intents are replayed. */
  readonly rollbackUiHints?: SpatialSkeletonPreviewUiHints;
  /** Defaults to the engine intent id. */
  readonly pendingEditIntentId?: number;
}

export interface SpatialSkeletonAuthoritativeReconciliation {
  readonly bindings?: SpatialSkeletonLogicalIdMapUpdate<bigint, bigint>;
  readonly retiredResources?: readonly SpatialSkeletonLogicalResourceHandle[];
  /** Deleted physical IDs; their logical handles may remain bound for Undo. */
  readonly retiredSegmentIds?: readonly bigint[];
  /** Replaces the preview delta so the forward and inverse recipes stay a matching undo and redo pair. */
  readonly finalizedPreviewDelta?: SpatialSkeletonEditDelta;
  /** Display corrections from the authority. Id remaps need none. */
  readonly uiHints?: SpatialSkeletonPreviewUiHints;
}

interface SpatialSkeletonPendingEditNodePosition {
  readonly nodeId: bigint;
  readonly position: ArrayLike<number>;
}

export type SpatialSkeletonPendingEditDescriptor =
  | {
      readonly operation: "merge";
      readonly segmentIds: readonly bigint[];
      readonly endpointNodeIds: readonly bigint[];
      readonly logicalNodeHandles?: readonly SpatialSkeletonLogicalNodeHandle[];
      readonly logicalSegmentHandles?: readonly SpatialSkeletonLogicalSegmentHandle[];
      readonly lastKnownPositions?: readonly SpatialSkeletonPendingEditNodePosition[];
    }
  | {
      readonly operation: "split";
      readonly segmentIds: readonly bigint[];
      readonly logicalNodeHandles: readonly SpatialSkeletonLogicalNodeHandle[];
      readonly logicalSegmentHandles: readonly SpatialSkeletonLogicalSegmentHandle[];
      readonly cutNodeId: bigint;
      readonly cutParentNodeId: bigint;
    }
  | {
      readonly operation: "delete";
      readonly segmentIds: readonly bigint[];
      readonly logicalNodeHandles: readonly SpatialSkeletonLogicalNodeHandle[];
      readonly logicalSegmentHandles: readonly SpatialSkeletonLogicalSegmentHandle[];
      readonly nodeId: bigint;
      readonly lastKnownPositions: readonly SpatialSkeletonPendingEditNodePosition[];
    }
  | {
      readonly operation: "reroot";
      readonly segmentIds: readonly bigint[];
      readonly logicalNodeHandles: readonly SpatialSkeletonLogicalNodeHandle[];
      readonly logicalSegmentHandles: readonly SpatialSkeletonLogicalSegmentHandle[];
      readonly nodeId: bigint;
      readonly rootNodeId: bigint;
    };

/** Wording a datasource supplies for authority feedback. The queue decides when to show it. */
export interface SpatialSkeletonAuthorityLabels {
  /** User-facing authority name, for example `CATMAID`. */
  readonly authorityLabel: string;
  /** User-facing operation noun, for example `node creation`. */
  readonly operationNoun: string;
  /** Shown when the authority has not answered after `delayMs`. */
  readonly stalledWarning?: {
    readonly delayMs: number;
    readonly message: string;
  };
}

/** Known before complete inputs are loaded. */
export interface SpatialSkeletonIntentDescription {
  readonly operation: string;
  readonly authorityLabels?: SpatialSkeletonAuthorityLabels;
  readonly pendingEdit?: SpatialSkeletonPendingEditDescriptor;
}

export interface SpatialSkeletonIntentPlan<
  TPlan,
  TPreview,
> extends SpatialSkeletonIntentDescription {
  readonly logicalResources: readonly SpatialSkeletonIntentResource[];
  /** Recipe for the intent preview, built only from complete inputs. */
  readonly preview: TPreview;
  readonly plan: TPlan;
}

export interface SpatialSkeletonEditPlannerContext {
  readonly intentId: number;
  readonly kind: SpatialSkeletonIntentKind;
}

/** Kept as long as its history step, so undo and redo need no datasource copy of history. */
export interface SpatialSkeletonPreviewHistoryRecipe<
  T extends SpatialSkeletonEditTypes,
> {
  readonly plan: T["plan"];
  readonly preview: T["preview"];
  /** Absent only for a coalesced execute and undo before the preview is reduced. */
  readonly inversePreview?: T["inversePreview"];
}

export interface SpatialSkeletonExecuteIntentCreationContext {
  readonly intentId: number;
  readonly kind: "execute";
  /** Snapshots held until the intent preview is prepared. */
  readonly queueInput: SpatialSkeletonQueueInput;
}

export interface SpatialSkeletonHistoryIntentCreationContext<
  T extends SpatialSkeletonEditTypes,
> {
  readonly intentId: number;
  readonly kind: Exclude<SpatialSkeletonIntentKind, "execute">;
  readonly recipe: SpatialSkeletonPreviewHistoryRecipe<T>;
}

export type SpatialSkeletonIntentCreationContext<
  T extends SpatialSkeletonEditTypes,
> =
  | SpatialSkeletonExecuteIntentCreationContext
  | SpatialSkeletonHistoryIntentCreationContext<T>;

export interface SpatialSkeletonEditPlanContext<
  TEditRequest = unknown,
  TResult = unknown,
> extends SpatialSkeletonEditPlannerContext {
  readonly committedAttempts: readonly Readonly<
    SpatialSkeletonCommittedEditRequestAttempt<TEditRequest, TResult>
  >[];
}

export interface SpatialSkeletonEditRequestAttempt<TEditRequest> {
  /** Resolves physical ids while the request holds its lock, just before it is sent. */
  readonly materializeEditRequest: (
    context: SpatialSkeletonEditRequestContext,
  ) => TEditRequest | Promise<TEditRequest>;
}

export interface SpatialSkeletonEditPlanner<
  T extends SpatialSkeletonEditTypes,
> {
  /** Must not fetch or read topology. */
  describeIntent(input: T["input"]): SpatialSkeletonIntentDescription;

  /** Plans from complete inputs that the queue has loaded. */
  planIntent(
    input: T["input"],
    context: SpatialSkeletonIntentCreationContext<T>,
  ): SpatialSkeletonIntentPlan<T["plan"], T["preview"]>;

  /** Every returned attempt must commit before the preview is confirmed. */
  nextAttempt(
    plan: T["plan"],
    context: SpatialSkeletonEditPlanContext<T["editRequest"], T["result"]>,
  ):
    | SpatialSkeletonEditRequestAttempt<T["editRequest"]>
    | undefined
    | Promise<SpatialSkeletonEditRequestAttempt<T["editRequest"]> | undefined>;

  createReconciliation(
    plan: T["plan"],
    context: SpatialSkeletonEditPlanContext<T["editRequest"], T["result"]>,
  ): T["reconciliation"] | Promise<T["reconciliation"]>;
}

export interface SpatialSkeletonEditRequestContext {
  readonly kind: SpatialSkeletonIntentKind;
}

/** When unsure, classify a failure as `indeterminate`. */
export type SpatialSkeletonEditRequestFailureDisposition =
  | "not-started"
  | "rejected"
  | "indeterminate";

export interface SpatialSkeletonEditRequestAdapter<TEditRequest, TResult> {
  /** Must stay the same object when the queue is recreated. */
  readonly editRequestScope: object;

  commit(
    editRequest: TEditRequest,
    context: SpatialSkeletonEditRequestContext,
  ): Promise<TResult>;

  classifyFailure(
    error: unknown,
    editRequest: TEditRequest,
    context: SpatialSkeletonEditRequestContext,
  ): SpatialSkeletonEditRequestFailureDisposition;
}

export interface SpatialSkeletonEditPlannerSetupContext {
  readonly source: EditableSkeletonSource;
  readonly identities: SpatialSkeletonIdentityService;
  /** Allocates with the registration's `provisionalPhysicalIdPolicy`. */
  readonly provisionalIds: SpatialSkeletonProvisionalPhysicalIdPolicy;
}

/** Provisional ids must be nonzero. */
export interface SpatialSkeletonProvisionalPhysicalIdPolicy {
  allocateNodeId(intentId: number): bigint;
  allocateSegmentId(intentId: number): bigint;
}

export interface SpatialSkeletonEditPlannerRegistration {
  readonly planner: SpatialSkeletonEditPlanner<{
    readonly input: SpatialSkeletonEditCommand;
    readonly plan: any;
    readonly preview: SpatialSkeletonPreviewIntentDelta;
    readonly inversePreview: SpatialSkeletonEditDelta;
    readonly editRequest: any;
    readonly result: any;
    readonly reconciliation: SpatialSkeletonAuthoritativeReconciliation;
  }>;
  readonly editRequestAdapter: SpatialSkeletonEditRequestAdapter<any, any>;
  readonly provisionalPhysicalIdPolicy?: SpatialSkeletonProvisionalPhysicalIdPolicy;
  readonly cleanup?: () => void;
}

export interface SpatialSkeletonEditPlannerProvider {
  createPlanner(
    context: SpatialSkeletonEditPlannerSetupContext,
  ): SpatialSkeletonEditPlannerRegistration;
}

export interface EditableSkeletonSource extends SkeletonFragmentSource {
  readonly editPlannerProvider: SpatialSkeletonEditPlannerProvider;
  readonly addNodesCommand: SpatialSkeletonAddNodesCommandFactory;
  readonly moveNodesCommand: SpatialSkeletonMoveNodesCommandFactory;
  readonly deleteNodesCommand: SpatialSkeletonDeleteNodesCommandFactory;
  readonly splitSkeletonsCommand: SpatialSkeletonSplitSkeletonsCommandFactory;
  readonly mergeSkeletonsCommand: SpatialSkeletonMergeSkeletonsCommandFactory;
  readonly insertNodesCommand?: SpatialSkeletonInsertNodesCommandFactory;
  readonly rerootCommand?: SpatialSkeletonRerootCommandFactory;
  readonly editNodeDescriptionCommand?: SpatialSkeletonEditNodeDescriptionCommandFactory;
  readonly editNodeTrueEndCommand?: SpatialSkeletonEditNodeTrueEndCommandFactory;
  readonly editNodeRadiusCommand?: SpatialSkeletonEditNodeRadiusCommandFactory;
  readonly editNodeConfidenceCommand?: SpatialSkeletonEditNodeConfidenceCommandFactory;
  // The only confidence values the source can store. Without it, any value from 0 to 100.
  readonly confidenceValues?: readonly number[];
}

export class SpatialSkeletonDatasourceContractError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SpatialSkeletonDatasourceContractError";
  }
}

export function isSpatialSkeletonEditPlannerProvider(
  value: unknown,
): value is SpatialSkeletonEditPlannerProvider {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as { createPlanner?: unknown }).createPlanner === "function"
  );
}

export function assertSpatialSkeletonEditPlannerRegistration(
  value: unknown,
): asserts value is SpatialSkeletonEditPlannerRegistration {
  if (
    typeof value !== "object" ||
    value === null ||
    typeof (value as { planner?: unknown }).planner !== "object" ||
    (value as { planner?: unknown }).planner === null ||
    typeof (value as { editRequestAdapter?: unknown }).editRequestAdapter !==
      "object" ||
    (value as { editRequestAdapter?: unknown }).editRequestAdapter === null
  ) {
    throw new SpatialSkeletonDatasourceContractError(
      "Editable spatial skeleton datasource createPlanner() must return an edit planner and edit request adapter.",
    );
  }
  const allowedRegistrationKeys = new Set([
    "planner",
    "editRequestAdapter",
    "provisionalPhysicalIdPolicy",
    "cleanup",
  ]);
  for (const key of Object.keys(value)) {
    if (allowedRegistrationKeys.has(key)) continue;
    throw new SpatialSkeletonDatasourceContractError(
      `Editable spatial skeleton datasource planner registration contains unknown field "${key}".`,
    );
  }
  const planner = (value as { planner: Record<string, unknown> }).planner;
  for (const method of [
    "describeIntent",
    "planIntent",
    "nextAttempt",
    "createReconciliation",
  ]) {
    if (typeof planner[method] !== "function") {
      throw new SpatialSkeletonDatasourceContractError(
        `Editable spatial skeleton datasource planner is missing ${method}().`,
      );
    }
  }
  const adapter = (value as { editRequestAdapter: Record<string, unknown> })
    .editRequestAdapter;
  for (const method of ["commit", "classifyFailure"]) {
    if (typeof adapter[method] !== "function") {
      throw new SpatialSkeletonDatasourceContractError(
        `Editable spatial skeleton datasource edit request adapter is missing ${method}().`,
      );
    }
  }
  let editRequestScope: unknown;
  try {
    editRequestScope = adapter.editRequestScope;
  } catch {
    throw new SpatialSkeletonDatasourceContractError(
      "Editable spatial skeleton datasource edit request adapter editRequestScope could not be resolved.",
    );
  }
  if (
    editRequestScope === null ||
    (typeof editRequestScope !== "object" &&
      typeof editRequestScope !== "function")
  ) {
    throw new SpatialSkeletonDatasourceContractError(
      "Editable spatial skeleton datasource edit request adapter must expose a stable object editRequestScope.",
    );
  }
  const policy = (
    value as { provisionalPhysicalIdPolicy?: Record<string, unknown> }
  ).provisionalPhysicalIdPolicy;
  if (
    policy !== undefined &&
    (typeof policy !== "object" ||
      policy === null ||
      typeof policy.allocateNodeId !== "function" ||
      typeof policy.allocateSegmentId !== "function")
  ) {
    throw new SpatialSkeletonDatasourceContractError(
      "A provisional physical id policy must implement allocateNodeId() and allocateSegmentId().",
    );
  }
  const cleanup = (value as { cleanup?: unknown }).cleanup;
  if (cleanup !== undefined && typeof cleanup !== "function") {
    throw new SpatialSkeletonDatasourceContractError(
      "Editable spatial skeleton datasource cleanup must be a function.",
    );
  }
}
