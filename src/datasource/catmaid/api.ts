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
 * @file Reads skeletons and spatial index metadata from a CATMAID project
 * through its HTTP API. Sends skeleton edits to it.
 */

import { Unpackr } from "msgpackr";
import type { BoundingBox } from "#src/coordinate_transform.js";
import { fetchOkWithCredentials } from "#src/credentials_provider/http_request.js";
import type {
  CredentialsProvider,
  CredentialsWithGeneration,
} from "#src/credentials_provider/index.js";
import type {
  SkeletonSpatialIndexLevel,
  SkeletonVector,
  SkeletonNode,
} from "#src/skeleton/api.js";
import { setSkeletonNodeAttributes } from "#src/skeleton/node_attributes.js";
import { bigintCompare } from "#src/util/bigint.js";
import { HttpError } from "#src/util/http_request.js";
import { parseUint64 } from "#src/util/json.js";

const MAX_DEFAULT_CHUNK_COUNT = 64;
const MIN_DEFAULT_CHUNK_SIZE = 1;

function getChunkCoverageForChunkSize(
  extents: readonly number[],
  chunkSize: number,
) {
  return extents.reduce((product, extent) => {
    const axisChunks = extent <= 0 ? 1 : Math.ceil(extent / chunkSize);
    return product * axisChunks;
  }, 1);
}

// The smallest isotropic chunk size that covers the bounds in at most MAX_DEFAULT_CHUNK_COUNT chunks.
function getDefaultCatmaidChunkSize(bounds: BoundingBox): number[] {
  const extents = Array.from(bounds.lowerBounds, (lowerBound, index) =>
    Math.max(0, bounds.upperBounds[index] - lowerBound),
  );
  const maxExtent = Math.max(...extents);
  if (!(maxExtent > 0)) {
    return extents.map(() => MIN_DEFAULT_CHUNK_SIZE);
  }
  let low = MIN_DEFAULT_CHUNK_SIZE;
  let high = Math.max(MIN_DEFAULT_CHUNK_SIZE, Math.ceil(maxExtent));
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (
      getChunkCoverageForChunkSize(extents, middle) <= MAX_DEFAULT_CHUNK_COUNT
    ) {
      high = middle;
    } else {
      low = middle + 1;
    }
  }
  return extents.map(() => low);
}

export interface CatmaidSpatialIndexInfo {
  readonly bounds: BoundingBox;
  readonly spatial: readonly SkeletonSpatialIndexLevel[];
  readonly cacheProvider: string | undefined;
  readonly readOnly: boolean;
}

interface CatmaidStackInfo {
  readonly dimension: { x: number; y: number; z: number };
  readonly resolution: { x: number; y: number; z: number };
  readonly translation: { x: number; y: number; z: number };
  readonly metadata?: {
    readonly cache_provider?: string;
    readonly read_only?: unknown;
    readonly spatial?: Array<{
      readonly chunk_size: SkeletonVector;
      readonly limit: number;
    }>;
  };
}

interface CatmaidSpatialStackInfo {
  readonly stackId: number;
  readonly info: CatmaidStackInfo;
}

export interface CatmaidToken {
  readonly token: string;
  readonly kind: "anonymous" | "personal";
}

export const credentialsKey = "CATMAID";
const CATMAID_NO_MATCHING_NODE_PROVIDER_ERROR =
  "Could not find matching node provider for request";

type CatmaidFetchPriority = "high" | "low" | "auto";
type CatmaidRequestInit = RequestInit & { priority?: CatmaidFetchPriority };
type CatmaidResponseFormat = "json" | "msgpack";
type CatmaidRank3Vector = readonly [number, number, number];

export interface CatmaidAddNodeResult {
  readonly nodeId: bigint;
  readonly segmentId: bigint;
}

export type CatmaidInsertNodeResult = CatmaidAddNodeResult;

export interface CatmaidDescriptionUpdateResult {
  readonly description?: string;
}

export interface CatmaidDescriptionUpdateOptions {
  /** Its labels are removed. Every other label of the node stays. */
  readonly previousDescription?: string;
  readonly isTrueEnd?: boolean;
}

export interface CatmaidMergeResult {
  readonly resultSegmentId: bigint | undefined;
  readonly deletedSegmentId: bigint | undefined;
  readonly reversed: boolean;
}

export interface CatmaidSplitResult {
  readonly existingSegmentId: bigint | undefined;
  readonly newSegmentId: bigint | undefined;
}

export class CatmaidNotFoundError extends Error {
  constructor(detail?: string) {
    super(detail ?? "CATMAID resource not found.");
    this.name = "CatmaidNotFoundError";
  }
}

export class CatmaidEditNotSentError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = "CatmaidEditNotSentError";
  }
}

export const CATMAID_SPATIAL_SKELETON_CONFIDENCE_VALUES = [
  0, 25, 50, 75, 100,
] as const;

const CATMAID_TRUE_END_LABEL = "ends";
const CATMAID_ENCODED_DESCRIPTION_LABEL_PREFIX = "neuroglancer-description:v1:";
const CATMAID_CLOSED_END_LABEL_PATTERNS = [
  /^uncertain continuation$/i,
  /^not a branch$/i,
  /^soma$/i,
  /^(really|uncertain|anterior|posterior)?\s?ends?$/i,
];

function isCatmaidClosedEndLabel(label: string) {
  const normalized = label.trim();
  return (
    normalized.length > 0 &&
    CATMAID_CLOSED_END_LABEL_PATTERNS.some((pattern) =>
      pattern.test(normalized),
    )
  );
}

function includesNoMatchingNodeProviderError(value: unknown): boolean {
  return (
    typeof value === "string" &&
    value.includes(CATMAID_NO_MATCHING_NODE_PROVIDER_ERROR)
  );
}

function isNoMatchingNodeProviderErrorPayload(payload: unknown): boolean {
  if (payload === null || typeof payload !== "object") return false;
  const value = payload as { error?: unknown; detail?: unknown };
  return (
    includesNoMatchingNodeProviderError(value.error) ||
    includesNoMatchingNodeProviderError(value.detail)
  );
}

function getCatmaidErrorMessage(payload: unknown): string | undefined {
  if (
    payload === null ||
    typeof payload !== "object" ||
    Array.isArray(payload)
  ) {
    return undefined;
  }
  const value = payload as { error?: unknown; detail?: unknown };
  // CATMAID's exception middleware uses detail for a traceback, even when error is blank.
  const message = Object.hasOwn(value, "error") ? value.error : value.detail;
  return typeof message === "string" && message.trim().length > 0
    ? message.trim()
    : undefined;
}

function isCatmaidNotFoundPayload(payload: unknown): boolean {
  if (payload === null || typeof payload !== "object" || Array.isArray(payload))
    return false;
  const value = payload as { detail?: unknown };
  return (
    typeof value.detail === "string" && value.detail.includes("doesn't exist")
  );
}

interface ParsedCatmaidNodeLabel {
  label: string;
  time?: number;
}

function decodeCatmaidDescriptionLabel(label: string): string | undefined {
  const trimmed = label.trim();
  if (!trimmed.startsWith(CATMAID_ENCODED_DESCRIPTION_LABEL_PREFIX)) {
    return undefined;
  }
  try {
    const decoded = decodeURIComponent(
      trimmed.substring(CATMAID_ENCODED_DESCRIPTION_LABEL_PREFIX.length),
    ).trim();
    return decoded.length === 0 ? undefined : decoded;
  } catch {
    return undefined;
  }
}

function makeCatmaidEncodedDescriptionLabel(description: string) {
  return `${CATMAID_ENCODED_DESCRIPTION_LABEL_PREFIX}${encodeURIComponent(
    description,
  )}`;
}

function normalizeCatmaidDescription(
  labels: readonly ParsedCatmaidNodeLabel[] | undefined,
): string | undefined {
  if (labels === undefined || labels.length === 0) {
    return undefined;
  }
  const descriptionLabels = labels.filter(
    ({ label }) =>
      label.trim().length > 0 &&
      label.trim().toLowerCase() !== CATMAID_TRUE_END_LABEL &&
      !isCatmaidClosedEndLabel(label),
  );
  const timedDescriptionLabels = descriptionLabels.filter(
    ({ time }) => time !== undefined,
  );
  const currentDescriptionLabels =
    timedDescriptionLabels.length === 0
      ? descriptionLabels
      : (() => {
          const latestTime = Math.max(
            ...timedDescriptionLabels.map(({ time }) => time!),
          );
          return timedDescriptionLabels.filter(
            ({ time }) => time === latestTime,
          );
        })();
  if (currentDescriptionLabels.length === 0) {
    return undefined;
  }
  const decodedDescriptionLabels = currentDescriptionLabels
    .map(({ label }) => decodeCatmaidDescriptionLabel(label))
    .filter((label): label is string => label !== undefined);
  const visibleDescriptionLabels =
    decodedDescriptionLabels.length === 0
      ? currentDescriptionLabels.map(({ label }) => label)
      : decodedDescriptionLabels;
  return visibleDescriptionLabels.length === 0
    ? undefined
    : visibleDescriptionLabels.join("\n");
}

function parseCatmaidLabelNodeId(value: unknown, label: string) {
  try {
    return parseCatmaidId(value);
  } catch (error) {
    console.warn(`Ignoring CATMAID tag "${label}" on an invalid node:`, error);
    return undefined;
  }
}

function parseCatmaidLabelNodeReference(entry: unknown, label: string) {
  const nodeId = parseCatmaidLabelNodeId(
    Array.isArray(entry) ? entry[0] : entry,
    label,
  );
  if (nodeId === undefined) return undefined;
  const time = Array.isArray(entry)
    ? getCatmaidLabelTimestamp(entry[1])
    : undefined;
  return { nodeId, time };
}

function addParsedCatmaidNodeLabel(
  labelsByNodeId: Map<bigint, ParsedCatmaidNodeLabel[]>,
  nodeId: bigint,
  label: ParsedCatmaidNodeLabel,
) {
  const existingLabels = labelsByNodeId.get(nodeId);
  if (existingLabels === undefined) {
    labelsByNodeId.set(nodeId, [label]);
    return;
  }
  if (
    !existingLabels.some(
      (existingLabel) =>
        existingLabel.label === label.label &&
        existingLabel.time === label.time,
    )
  ) {
    existingLabels.push(label);
  }
}

function parseCatmaidNodeLabels(
  rawLabels: unknown,
): Map<bigint, ParsedCatmaidNodeLabel[]> {
  const labelsByNodeId = new Map<bigint, ParsedCatmaidNodeLabel[]>();
  if (rawLabels === null || typeof rawLabels !== "object") {
    return labelsByNodeId;
  }
  for (const [key, value] of Object.entries(
    rawLabels as Record<string, unknown>,
  )) {
    if (!Array.isArray(value)) continue;
    const label = key.trim();
    if (label.length === 0) continue;
    for (const entry of value) {
      const nodeReference = parseCatmaidLabelNodeReference(entry, label);
      if (nodeReference === undefined) continue;
      addParsedCatmaidNodeLabel(labelsByNodeId, nodeReference.nodeId, {
        label,
        time: nodeReference.time,
      });
    }
  }
  return labelsByNodeId;
}

function getCatmaidNodeDescriptions(
  labelsByNodeId: ReadonlyMap<bigint, readonly ParsedCatmaidNodeLabel[]>,
) {
  const descriptionsByNodeId = new Map<bigint, string>();
  for (const [nodeId, labels] of labelsByNodeId) {
    const description = normalizeCatmaidDescription(labels);
    if (description !== undefined) {
      descriptionsByNodeId.set(nodeId, description);
    }
  }
  return descriptionsByNodeId;
}

function getCatmaidTrueEndNodes(
  labelsByNodeId: ReadonlyMap<bigint, readonly ParsedCatmaidNodeLabel[]>,
) {
  const trueEndByNodeId = new Map<bigint, true>();
  for (const [nodeId, labels] of labelsByNodeId) {
    const isTrueEnd = labels.some(
      ({ label }) => label.trim().toLowerCase() === CATMAID_TRUE_END_LABEL,
    );
    if (isTrueEnd) {
      trueEndByNodeId.set(nodeId, true);
    }
  }
  return trueEndByNodeId;
}

async function tryReadJsonPayload(
  response: Response,
): Promise<unknown | undefined> {
  try {
    return await response.json();
  } catch {
    return undefined;
  }
}

async function tryReadErrorPayload(
  response: Response,
): Promise<unknown | undefined> {
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    return tryReadJsonPayload(response);
  }
  try {
    const text = await response.text();
    if (!text) return undefined;
    try {
      return JSON.parse(text);
    } catch {
      return { error: text };
    }
  } catch {
    return undefined;
  }
}

function mapCatmaidConfidenceToPercent(confidence: number | undefined) {
  if (confidence === undefined) return undefined;
  const normalized = Math.max(
    1,
    Math.min(
      CATMAID_SPATIAL_SKELETON_CONFIDENCE_VALUES.length,
      Math.round(confidence),
    ),
  );
  return CATMAID_SPATIAL_SKELETON_CONFIDENCE_VALUES[normalized - 1];
}

function mapPercentConfidenceToCatmaid(confidence: number) {
  return Math.round(confidence / 25) + 1;
}

function getCatmaidProjectSpaceBounds(info: CatmaidStackInfo): BoundingBox {
  const { dimension, resolution, translation } = info;
  const offsetX = translation?.x ?? 0;
  const offsetY = translation?.y ?? 0;
  const offsetZ = translation?.z ?? 0;

  // CATMAID treenode coordinates and grid cache cell sizes are in project-space nanometers.
  return {
    lowerBounds: Float64Array.of(offsetX, offsetY, offsetZ),
    upperBounds: Float64Array.of(
      offsetX + dimension.x * resolution.x,
      offsetY + dimension.y * resolution.y,
      offsetZ + dimension.z * resolution.z,
    ),
  };
}

function hasSpatialLevels({ metadata }: CatmaidStackInfo) {
  const spatial = metadata?.spatial;
  if (spatial != null && !Array.isArray(spatial)) {
    throw new Error(
      "CATMAID stack metadata.spatial must be a spatial skeleton metadata array.",
    );
  }
  return spatial !== undefined && spatial !== null && spatial.length > 0;
}

function getDefaultCatmaidSpatialIndexLevel(
  bounds: BoundingBox,
): SkeletonSpatialIndexLevel {
  const chunkSize = requireCatmaidPositiveRank3Vector(
    getDefaultCatmaidChunkSize(bounds),
    "default spatial skeleton chunk_size",
  );
  return { chunkSize, limit: 0 };
}

export function requireCatmaidRank3Vector(
  vector: SkeletonVector,
  label: string,
): CatmaidRank3Vector {
  if (vector.length < 3) {
    throw new Error(`CATMAID ${label} requires at least 3 coordinates.`);
  }
  const values = [
    Number(vector[0]),
    Number(vector[1]),
    Number(vector[2]),
  ] as const;
  if (values.some((value) => !Number.isFinite(value))) {
    throw new Error(`CATMAID ${label} coordinates must be finite.`);
  }
  return values;
}

export function requireCatmaidPositiveRank3Vector(
  value: unknown,
  label: string,
): CatmaidRank3Vector {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new Error(`CATMAID ${label} must be a rank-3 array.`);
  }
  const values = [
    Number(value[0]),
    Number(value[1]),
    Number(value[2]),
  ] as const;
  if (values.some((value) => !Number.isFinite(value) || value <= 0)) {
    throw new Error(
      `CATMAID ${label} coordinates must be finite and positive.`,
    );
  }
  return values;
}

// A stack that does not say it is writable is read-only.
function isCatmaidStackReadOnly({ stackId, info }: CatmaidSpatialStackInfo) {
  const readOnly = info.metadata?.read_only;
  if (readOnly === undefined || typeof readOnly === "boolean") {
    return readOnly ?? true;
  }
  console.warn(
    `CATMAID stack ${stackId} metadata read_only is not a boolean, so the stack is read-only.`,
  );
  return true;
}

function requireCatmaidNonNegativeInt(value: unknown, label: string): number {
  const numberValue = Number(value);
  if (!Number.isInteger(numberValue) || numberValue < 0) {
    throw new Error(`CATMAID ${label} must be a non-negative integer.`);
  }
  return numberValue;
}

function normalizeBoundingBoxForNodeList(bounds: BoundingBox) {
  const [minX, minY, minZ] = requireCatmaidRank3Vector(
    bounds.lowerBounds,
    "node-list lower bound",
  );
  const [maxX, maxY, maxZ] = requireCatmaidRank3Vector(
    bounds.upperBounds,
    "node-list upper bound",
  );
  const left = Math.floor(minX);
  const top = Math.floor(minY);
  const z1 = Math.floor(minZ);

  // CATMAID node-list bounds are half-open: [left,right) x [top,bottom) x [z1,z2).
  const right = Math.max(left + 1, Math.ceil(maxX));
  const bottom = Math.max(top + 1, Math.ceil(maxY));
  const z2 = Math.max(z1 + 1, Math.ceil(maxZ));

  return { left, top, z1, right, bottom, z2 };
}

export function getCatmaidSpatialSkeletonGridCellBounds(
  cellIndex: SkeletonVector,
  chunkSize: SkeletonVector,
): BoundingBox {
  const [cellX, cellY, cellZ] = requireCatmaidRank3Vector(
    cellIndex,
    "spatial skeleton grid cell index",
  );
  const [sizeX, sizeY, sizeZ] = requireCatmaidRank3Vector(
    chunkSize,
    "spatial skeleton grid cell size",
  );
  return {
    lowerBounds: Float64Array.of(cellX * sizeX, cellY * sizeY, cellZ * sizeZ),
    upperBounds: Float64Array.of(
      (cellX + 1) * sizeX,
      (cellY + 1) * sizeY,
      (cellZ + 1) * sizeZ,
    ),
  };
}

function appendNodeUpdateRows(
  body: URLSearchParams,
  key: string,
  rows: Array<[bigint, number, number, number]>,
) {
  // CATMAID reads nested lists from bracketed keys, not from a JSON string.
  for (let rowIndex = 0; rowIndex < rows.length; ++rowIndex) {
    const row = rows[rowIndex];
    for (let columnIndex = 0; columnIndex < row.length; ++columnIndex) {
      body.append(
        `${key}[${rowIndex}][${columnIndex}]`,
        row[columnIndex].toString(),
      );
    }
  }
}

function appendScalarList(
  body: URLSearchParams,
  key: string,
  values: readonly bigint[],
) {
  for (let index = 0; index < values.length; ++index) {
    body.append(`${key}[${index}]`, values[index].toString());
  }
}

function appendUncheckedCatmaidState(body: URLSearchParams) {
  // The queue orders edits, so CATMAID's edition-time check is skipped.
  body.append("state", JSON.stringify({ nocheck: true }));
}

const CATMAID_LABEL_TIMESTAMP_WITH_SPACE_PATTERN =
  /^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}(?:\.\d+)?)(Z|[+-]\d{2}:\d{2})$/;

function getCatmaidLabelTimestamp(value: unknown) {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  if (typeof value !== "string") {
    return undefined;
  }
  const normalizedValue = value.trim();
  if (normalizedValue.length === 0) {
    return undefined;
  }
  const parsedValue = Date.parse(
    normalizedValue.replace(
      CATMAID_LABEL_TIMESTAMP_WITH_SPACE_PATTERN,
      "$1T$2$3",
    ),
  );
  return Number.isFinite(parsedValue) ? parsedValue : undefined;
}

function applyCatmaidToken(credentials: CatmaidToken, init: RequestInit) {
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Token ${credentials.token}`);
  return { ...init, headers };
}

function requiresNewCatmaidCredentials(
  error: HttpError,
  credentials: CatmaidToken,
) {
  // A private project may refuse the anonymous token with a 403.
  return (
    error.status === 401 ||
    (error.status === 403 && credentials.kind === "anonymous")
  );
}

function fetchWithCatmaidCredentials(
  credentialsProvider: CredentialsProvider<CatmaidToken>,
  input: string,
  init: CatmaidRequestInit,
): Promise<Response> {
  return fetchOkWithCredentials(
    credentialsProvider,
    input,
    init,
    applyCatmaidToken,
    (error, credentials) => {
      if (requiresNewCatmaidCredentials(error, credentials)) return "refresh";
      throw error;
    },
  );
}

const CATMAID_MAX_CREDENTIALS_ATTEMPTS = 3;

// Not fetchOk, which retries a 504 that may follow an applied write.
async function sendOnceWithCatmaidCredentials(
  credentialsProvider: CredentialsProvider<CatmaidToken>,
  input: string,
  init: CatmaidRequestInit,
): Promise<Response> {
  let credentials: CredentialsWithGeneration<CatmaidToken> | undefined;
  for (let credentialsAttempt = 1; ; ++credentialsAttempt) {
    try {
      credentials = await credentialsProvider.get(credentials, {
        signal: init.signal ?? undefined,
      });
    } catch (error) {
      throw new CatmaidEditNotSentError(
        error instanceof Error ? error.message : String(error),
        { cause: error },
      );
    }
    let response: Response;
    try {
      response = await fetch(
        input,
        applyCatmaidToken(credentials.credentials, init),
      );
    } catch (error) {
      throw HttpError.fromRequestError(input, error);
    }
    if (response.ok) return response;
    const error = HttpError.fromResponse(response);
    // A refused token saved nothing, so the write is safe to send again.
    if (
      credentialsAttempt === CATMAID_MAX_CREDENTIALS_ATTEMPTS ||
      !requiresNewCatmaidCredentials(error, credentials.credentials)
    ) {
      throw error;
    }
  }
}

function parseCatmaidId(value: unknown): bigint {
  // JSON.parse has already rounded a number above 2^53.
  if (typeof value === "number" && !Number.isSafeInteger(value)) {
    throw new Error(`CATMAID ID ${value} is too large to read exactly.`);
  }
  const id = parseUint64(value);
  if (id === 0n) {
    throw new Error("CATMAID returned an ID of 0.");
  }
  return id;
}

function parseCatmaidNodeListRow(row: readonly any[]): SkeletonNode {
  return {
    nodeId: parseCatmaidId(row[0]),
    parentNodeId: parseOptionalCatmaidId(row[1]),
    position: new Float32Array([row[2], row[3], row[4]]),
    segmentId: parseCatmaidId(row[7]),
  };
}

function parseOptionalCatmaidId(value: unknown): bigint | undefined {
  return value === null || value === undefined
    ? undefined
    : parseCatmaidId(value);
}

export class CatmaidClient {
  private readonly msgpackUnpackr = new Unpackr({
    mapsAsObjects: false,
    int64AsType: "bigint",
  });

  constructor(
    readonly baseUrl: string,
    readonly projectId: number,
    private readonly credentialsProvider: CredentialsProvider<CatmaidToken>,
  ) {}

  private async normalizeFetchError(error: unknown): Promise<unknown> {
    if (!(error instanceof HttpError) || error.response === undefined) {
      return error;
    }
    let payload: unknown;
    try {
      payload = await tryReadJsonPayload(error.response.clone());
    } catch {
      // An unreadable body keeps the original HTTP error.
      return error;
    }
    if (error.status === 404 && isCatmaidNotFoundPayload(payload)) {
      return new CatmaidNotFoundError(getCatmaidErrorMessage(payload));
    }
    const message = getCatmaidErrorMessage(payload);
    if (message !== undefined) {
      error.message = `${error.message} ${message}`;
    }
    return error;
  }

  private async fetchProjectEndpoint(
    endpoint: string,
    init: CatmaidRequestInit = {},
    format: CatmaidResponseFormat = "json",
  ): Promise<any> {
    const send =
      init.method === "POST"
        ? sendOnceWithCatmaidCredentials
        : fetchWithCatmaidCredentials;
    let response: Response;
    try {
      response = await send(
        this.credentialsProvider,
        `${this.baseUrl}/${this.projectId}/${endpoint}`,
        init,
      );
    } catch (error) {
      throw await this.normalizeFetchError(error);
    }

    if (format === "msgpack") {
      const contentType = response.headers.get("content-type") ?? "";
      if (contentType.includes("application/json")) {
        return response.json();
      }
      const buffer = await response.arrayBuffer();
      try {
        return this.msgpackUnpackr.unpack(new Uint8Array(buffer));
      } catch (error) {
        // Some CATMAID deployments return a JSON error body with a msgpack request.
        try {
          return JSON.parse(new TextDecoder().decode(buffer));
        } catch {
          throw error;
        }
      }
    }

    return response.json();
  }

  private async isNoMatchingNodeProviderHttpError(
    error: unknown,
  ): Promise<boolean> {
    if (!(error instanceof HttpError) || error.response === undefined) {
      return false;
    }
    const payload = await tryReadErrorPayload(error.response.clone());
    return isNoMatchingNodeProviderErrorPayload(payload);
  }

  // The first stack with spatial levels defines the space, or else the first stack.
  private async getSpatialStackInfo(
    init: CatmaidRequestInit,
  ): Promise<CatmaidSpatialStackInfo> {
    const stacks: unknown = await this.fetchProjectEndpoint("stacks", init);
    if (!Array.isArray(stacks)) {
      throw new Error(
        `CATMAID returned an unexpected stack list for project ${this.projectId}.`,
      );
    }
    if (stacks.length === 0) {
      throw new Error(`CATMAID project ${this.projectId} has no stacks.`);
    }
    const getStackInfo = async (stack: {
      id: number;
    }): Promise<CatmaidSpatialStackInfo> => ({
      stackId: stack.id,
      info: await this.fetchProjectEndpoint(`stack/${stack.id}/info`, init),
    });
    const firstStackInfo = await getStackInfo(stacks[0]);
    if (hasSpatialLevels(firstStackInfo.info)) return firstStackInfo;
    for (const stack of stacks.slice(1)) {
      try {
        const stackInfo = await getStackInfo(stack);
        if (hasSpatialLevels(stackInfo.info)) return stackInfo;
      } catch (error) {
        init.signal?.throwIfAborted();
        // A project that opened from its first stack keeps opening when another stack is unreadable.
        console.warn(`Ignoring CATMAID stack ${stack.id}:`, error);
      }
    }
    return firstStackInfo;
  }

  private getSpatialIndexLevelsFromSpatialMetadata(
    metadata: CatmaidStackInfo["metadata"],
    bounds: BoundingBox,
  ): SkeletonSpatialIndexLevel[] {
    const spatial = metadata?.spatial;
    if (spatial == null) {
      return [getDefaultCatmaidSpatialIndexLevel(bounds)];
    }
    if (!Array.isArray(spatial)) {
      throw new Error(
        "CATMAID stack metadata.spatial must be a spatial skeleton metadata array.",
      );
    }
    if (spatial.length === 0) {
      return [getDefaultCatmaidSpatialIndexLevel(bounds)];
    }
    const levels = spatial.map((level, index) => ({
      chunkSize: requireCatmaidPositiveRank3Vector(
        level?.chunk_size,
        `spatial skeleton metadata spatial[${index}].chunk_size`,
      ),
      limit: requireCatmaidNonNegativeInt(
        level?.limit,
        `spatial skeleton metadata spatial[${index}].limit`,
      ),
    }));
    // CATMAID lists levels in any order.
    const cellVolume = ({ chunkSize }: SkeletonSpatialIndexLevel) =>
      chunkSize[0] * chunkSize[1] * chunkSize[2];
    return levels.sort(
      (firstLevel, secondLevel) =>
        cellVolume(secondLevel) - cellVolume(firstLevel),
    );
  }

  async getSpatialIndexMetadata(
    options: { signal?: AbortSignal } = {},
  ): Promise<CatmaidSpatialIndexInfo> {
    const spatialStackInfo = await this.getSpatialStackInfo({
      signal: options.signal,
    });
    const stackInfo = spatialStackInfo.info;
    const bounds = getCatmaidProjectSpaceBounds(stackInfo);
    return {
      bounds,
      spatial: this.getSpatialIndexLevelsFromSpatialMetadata(
        stackInfo.metadata,
        bounds,
      ),
      cacheProvider: stackInfo.metadata?.cache_provider,
      readOnly: isCatmaidStackReadOnly(spatialStackInfo),
    };
  }

  async getSkeleton(
    skeletonId: bigint,
    options: { signal?: AbortSignal } = {},
  ): Promise<SkeletonNode[]> {
    const { signal } = options;
    let data: any;
    try {
      data = await this.fetchProjectEndpoint(
        `skeletons/${skeletonId}/compact-detail?with_tags=true`,
        {
          signal,
        },
      );
    } catch (error) {
      if (
        error instanceof CatmaidNotFoundError ||
        (error instanceof HttpError && error.status === 404)
      ) {
        // Here a 404 means the skeleton does not exist, whatever the body says.
        return [];
      } else {
        throw error;
      }
    }
    const rawNodes = Array.isArray(data?.[0]) ? data[0] : [];
    const labelsByNodeId = parseCatmaidNodeLabels(data?.[2]);
    const descriptionByNodeId = getCatmaidNodeDescriptions(labelsByNodeId);
    const trueEndByNodeId = getCatmaidTrueEndNodes(labelsByNodeId);
    const currentNodes = rawNodes.filter(
      (node): node is any[] => Array.isArray(node) && node.length >= 8,
    );
    return currentNodes.map((row) => {
      const nodeId = parseCatmaidId(row[0]);
      return {
        nodeId,
        parentNodeId: parseOptionalCatmaidId(row[1]),
        position: new Float32Array([row[3], row[4], row[5]]),
        segmentId: skeletonId,
        attributes: setSkeletonNodeAttributes(undefined, {
          radius: Number.isFinite(row[6]) ? row[6] : undefined,
          confidence: Number.isFinite(row[7])
            ? mapCatmaidConfidenceToPercent(row[7])
            : undefined,
          isTrueEnd: trueEndByNodeId.has(nodeId),
        }),
        description: descriptionByNodeId.get(nodeId),
      };
    });
  }

  async fetchNodes(
    bounds: BoundingBox,
    lod: number = 0,
    options: {
      cacheProvider?: string;
      signal?: AbortSignal;
    } = {},
  ): Promise<SkeletonNode[]> {
    const { cacheProvider, signal } = options;
    const normalizedBoundingBox = normalizeBoundingBoxForNodeList(bounds);
    const searchParameters = new URLSearchParams({
      left: normalizedBoundingBox.left.toString(),
      top: normalizedBoundingBox.top.toString(),
      z1: normalizedBoundingBox.z1.toString(),
      right: normalizedBoundingBox.right.toString(),
      bottom: normalizedBoundingBox.bottom.toString(),
      z2: normalizedBoundingBox.z2.toString(),
      lod_type: "percent",
      lod: lod.toString(),
      format: "msgpack",
    });

    if (cacheProvider) {
      searchParameters.append("src", cacheProvider);
    }

    let data: any;
    try {
      data = await this.fetchProjectEndpoint(
        `node/list?${searchParameters.toString()}`,
        { signal, priority: "low" },
        "msgpack",
      );
    } catch (error) {
      if (await this.isNoMatchingNodeProviderHttpError(error)) {
        return [];
      }
      throw error;
    }

    if (isNoMatchingNodeProviderErrorPayload(data)) {
      return [];
    }

    if (!Array.isArray(data) || !Array.isArray(data[0])) {
      throw new Error(
        "CATMAID node/list endpoint returned an unexpected response format.",
      );
    }

    if (data[3]) {
      console.warn(
        "CATMAID node/list endpoint returned limit_reached=true. Some nodes may be missing.",
      );
    }

    const nodes: SkeletonNode[] = data[0].map(parseCatmaidNodeListRow);
    const extraNodes = data[5];
    if (Array.isArray(extraNodes)) {
      for (const lodLevel of extraNodes) {
        if (lodLevel[3]) {
          console.warn(
            "CATMAID node/list endpoint returned limit_reached=true for an extra LOD level. Some nodes may be missing.",
          );
        }
        const treenodes = lodLevel[0];
        if (Array.isArray(treenodes)) {
          for (const row of treenodes) {
            nodes.push(parseCatmaidNodeListRow(row));
          }
        }
      }
    }

    return nodes;
  }

  async moveNode(
    nodeId: bigint,
    x: number,
    y: number,
    z: number,
  ): Promise<void> {
    const body = new URLSearchParams();
    appendNodeUpdateRows(body, "t", [[nodeId, x, y, z]]);
    appendUncheckedCatmaidState(body);

    await this.fetchProjectEndpoint(`node/update`, {
      method: "POST",
      body: body,
    });
  }

  async rerootSkeleton(nodeId: bigint): Promise<void> {
    const body = new URLSearchParams({
      treenode_id: nodeId.toString(),
    });
    appendUncheckedCatmaidState(body);
    const response = await this.fetchProjectEndpoint(`skeleton/reroot`, {
      method: "POST",
      body,
    });
    if (parseOptionalCatmaidId(response?.newroot) !== nodeId) {
      throw new Error(
        "CATMAID skeleton/reroot did not return the requested new root.",
      );
    }
  }

  async deleteNode(nodeId: bigint): Promise<void> {
    const body = new URLSearchParams({
      treenode_id: nodeId.toString(),
    });
    appendUncheckedCatmaidState(body);
    const response = await this.fetchProjectEndpoint(`treenode/delete`, {
      method: "POST",
      body: body,
    });
    if (response?.success === undefined) {
      throw new Error("Delete endpoint returned an unexpected response.");
    }
  }

  async addNode(
    x: number,
    y: number,
    z: number,
    parentId?: bigint,
  ): Promise<CatmaidAddNodeResult> {
    const body = new URLSearchParams({
      x: x.toString(),
      y: y.toString(),
      z: z.toString(),
      parent_id: (parentId ?? -1).toString(),
    });
    appendUncheckedCatmaidState(body);

    const response = await this.fetchProjectEndpoint(`treenode/create`, {
      method: "POST",
      body: body,
    });
    return {
      nodeId: parseCatmaidId(response?.treenode_id),
      segmentId: parseCatmaidId(response?.skeleton_id),
    };
  }

  async insertNode(
    x: number,
    y: number,
    z: number,
    parentId: bigint,
    childNodeIds: readonly bigint[],
  ): Promise<CatmaidInsertNodeResult> {
    const normalizedChildIds = [...new Set(childNodeIds)].sort(bigintCompare);
    if (normalizedChildIds.length === 0) {
      throw new CatmaidEditNotSentError(
        "CATMAID insert-node requires at least one child node to reattach.",
      );
    }
    const body = new URLSearchParams({
      x: x.toString(),
      y: y.toString(),
      z: z.toString(),
      parent_id: parentId.toString(),
      child_id: normalizedChildIds[0].toString(),
    });
    appendScalarList(body, "takeover_child_ids", normalizedChildIds.slice(1));
    appendUncheckedCatmaidState(body);

    const response = await this.fetchProjectEndpoint(`treenode/insert`, {
      method: "POST",
      body,
    });
    return {
      nodeId: parseCatmaidId(response?.treenode_id),
      segmentId: parseCatmaidId(response?.skeleton_id),
    };
  }

  private async updateNodeLabel(
    nodeId: bigint,
    endpoint: "update" | "remove",
    body: URLSearchParams,
  ) {
    return this.fetchProjectEndpoint(`label/treenode/${nodeId}/${endpoint}`, {
      method: "POST",
      body,
    });
  }

  private normalizeNodeLabels(labels: readonly string[]) {
    const normalizedLabels: string[] = [];
    const seen = new Set<string>();
    for (const label of labels) {
      const trimmed = label.trim();
      if (trimmed.length === 0) continue;
      if (trimmed.includes(",")) {
        throw new CatmaidEditNotSentError(
          "Node labels containing commas are not supported by the CATMAID label update endpoint.",
        );
      }
      const key = trimmed.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      normalizedLabels.push(trimmed);
    }
    return normalizedLabels;
  }

  private normalizeDescriptionLabels(description: string) {
    const normalizedLabels: string[] = [];
    const seen = new Set<string>();
    for (const label of description.split(/\r?\n/)) {
      const trimmed = label.trim();
      if (trimmed.length === 0 || isCatmaidClosedEndLabel(trimmed)) continue;
      const key = trimmed.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      normalizedLabels.push(trimmed);
    }
    return normalizedLabels;
  }

  private buildDescriptionUpdate(description: string) {
    const normalizedDescriptionLabels =
      this.normalizeDescriptionLabels(description);
    if (normalizedDescriptionLabels.length === 0) {
      return { labels: [], description: undefined };
    }
    const normalizedDescription = normalizedDescriptionLabels.join("\n");
    const requiresEncodedDescription =
      normalizedDescription.includes(",") ||
      normalizedDescriptionLabels.some((label) =>
        label.startsWith(CATMAID_ENCODED_DESCRIPTION_LABEL_PREFIX),
      );
    return {
      labels: requiresEncodedDescription
        ? [makeCatmaidEncodedDescriptionLabel(normalizedDescription)]
        : normalizedDescriptionLabels,
      description: normalizedDescription,
    };
  }

  private async addNodeLabel(nodeId: bigint, label: string) {
    const normalizedLabel = label.trim();
    if (normalizedLabel.length === 0) {
      throw new Error("Node label must not be empty.");
    }
    return this.updateNodeLabel(
      nodeId,
      "update",
      new URLSearchParams({
        tags: normalizedLabel,
        delete_existing: "false",
      }),
    );
  }

  private async removeNodeLabel(nodeId: bigint, label: string) {
    const normalizedLabel = label.trim();
    if (normalizedLabel.length === 0) {
      throw new Error("Node label must not be empty.");
    }
    return this.updateNodeLabel(
      nodeId,
      "remove",
      new URLSearchParams({ tag: normalizedLabel }),
    );
  }

  async updateDescription(
    nodeId: bigint,
    description: string,
    options: CatmaidDescriptionUpdateOptions = {},
  ): Promise<CatmaidDescriptionUpdateResult> {
    const descriptionUpdate = this.buildDescriptionUpdate(description);
    const addedLabels = this.normalizeNodeLabels(
      options.isTrueEnd === true
        ? [...descriptionUpdate.labels, CATMAID_TRUE_END_LABEL]
        : descriptionUpdate.labels,
    );
    const keptLabels = new Set(addedLabels);
    const removedLabels =
      options.previousDescription === undefined
        ? []
        : this.buildDescriptionUpdate(
            options.previousDescription,
          ).labels.filter((label) => !keptLabels.has(label));
    // Added first, so that a failed removal leaves the new description shown.
    if (addedLabels.length !== 0) {
      await this.updateNodeLabel(
        nodeId,
        "update",
        new URLSearchParams({
          tags: addedLabels.join(","),
          delete_existing: "false",
        }),
      );
    }
    for (const label of removedLabels) {
      await this.removeNodeLabel(nodeId, label);
    }
    return {
      description: descriptionUpdate.description,
    };
  }

  async toggleTrueEnd(nodeId: bigint, nextIsTrueEnd: boolean): Promise<void> {
    if (nextIsTrueEnd) {
      await this.addNodeLabel(nodeId, CATMAID_TRUE_END_LABEL);
    } else {
      await this.removeNodeLabel(nodeId, CATMAID_TRUE_END_LABEL);
    }
  }

  async updateRadius(nodeId: bigint, radius: number): Promise<void> {
    if (!Number.isFinite(radius)) {
      throw new CatmaidEditNotSentError("Radius must be a finite number.");
    }
    const body = new URLSearchParams({
      radius: radius.toString(),
    });
    appendUncheckedCatmaidState(body);
    await this.fetchProjectEndpoint(`treenode/${nodeId}/radius`, {
      method: "POST",
      body,
    });
  }

  async updateConfidence(nodeId: bigint, confidence: number): Promise<void> {
    if (!Number.isFinite(confidence) || confidence < 0 || confidence > 100) {
      throw new CatmaidEditNotSentError(
        "Confidence must be between 0 and 100.",
      );
    }
    const body = new URLSearchParams({
      new_confidence: mapPercentConfidenceToCatmaid(confidence).toString(),
    });
    appendUncheckedCatmaidState(body);
    await this.fetchProjectEndpoint(`treenodes/${nodeId}/confidence`, {
      method: "POST",
      body,
    });
  }

  async mergeSkeletons(
    fromNodeId: bigint,
    toNodeId: bigint,
  ): Promise<CatmaidMergeResult> {
    const body = new URLSearchParams({
      from_id: fromNodeId.toString(),
      to_id: toNodeId.toString(),
    });
    appendUncheckedCatmaidState(body);
    const response = await this.fetchProjectEndpoint(`skeleton/join`, {
      method: "POST",
      body,
    });
    return {
      resultSegmentId: parseOptionalCatmaidId(response?.result_skeleton_id),
      deletedSegmentId: parseOptionalCatmaidId(response?.deleted_skeleton_id),
      reversed: Boolean(response?.stable_annotation_swap),
    };
  }

  async splitSkeleton(nodeId: bigint): Promise<CatmaidSplitResult> {
    const body = new URLSearchParams({
      treenode_id: nodeId.toString(),
      downstream_annotation_map: JSON.stringify({}),
    });
    appendUncheckedCatmaidState(body);
    const response = await this.fetchProjectEndpoint(`skeleton/split`, {
      method: "POST",
      body,
    });
    return {
      existingSegmentId: parseOptionalCatmaidId(response?.existing_skeleton_id),
      newSegmentId: parseOptionalCatmaidId(response?.new_skeleton_id),
    };
  }
}
