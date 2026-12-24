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
 * @file Lists the pending skeleton edits and Recent activity of a layer in its
 * Queue tab. Shows a status message when an edit stalls, is rejected, or leaves
 * the layer needing a reload.
 */

import "#src/ui/skeleton_edit_queue_tab.css";

import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import type { SpatialSkeletonEditSession } from "#src/skeleton/edit/spatial_skeleton_edit_session.js";
import { formatSpatialSkeletonEditFailureReason } from "#src/skeleton/edit_queue/edit_queue_rows.js";
import type {
  SpatialSkeletonEditActivityEntry,
  SpatialSkeletonEditActivityStatus,
  SpatialSkeletonEditQueueEntry,
  SpatialSkeletonEditQueueStatus,
} from "#src/skeleton/edit_queue/types.js";
import { SPATIAL_SKELETON_RELOAD_REQUIRED_EDIT_REASON } from "#src/skeleton/edit_queue/types.js";
import { StatusMessage } from "#src/status.js";
import type { WatchableValueInterface } from "#src/trackable_value.js";
import { RefCounted } from "#src/util/disposable.js";
import { HttpError } from "#src/util/http_request.js";
import { Tab } from "#src/widget/tab_view.js";

const NOT_SUBMITTED_ACTIVITY_PREFIX = "The edit could not be submitted: ";

function getAuthorityFailureCause(
  entry: Extract<SpatialSkeletonEditQueueEntry, { status: "not-saved" }>,
) {
  const reason =
    entry.error instanceof HttpError
      ? formatSpatialSkeletonEditFailureReason(entry.error)
      : entry.reason?.trim();
  if (reason === undefined || reason.length === 0) {
    return "The edit was not saved.";
  }
  return entry.unchangedReason === "not-started" &&
    reason.startsWith(NOT_SUBMITTED_ACTIVITY_PREFIX)
    ? reason.slice(NOT_SUBMITTED_ACTIVITY_PREFIX.length)
    : reason;
}

function describeCanceledLaterIntents(count: number | undefined) {
  if (count === undefined || count === 0) return undefined;
  return `${count} later queued ${count === 1 ? "edit was" : "edits were"} also canceled.`;
}

function getAuthorityFailureMessage(entry: SpatialSkeletonEditQueueEntry) {
  const labels = entry.authorityLabels;
  if (labels === undefined || entry.status !== "not-saved") return undefined;
  const cause = getAuthorityFailureCause(entry);
  const failure =
    entry.unchangedReason === "not-started"
      ? `Unable to submit ${labels.operationNoun}; no ${labels.authorityLabel} edit request was started. The invalid preview was removed. ${cause}`
      : `${labels.authorityLabel} rejected ${labels.operationNoun}. The optimistic preview was removed. ${cause}`;
  const canceled = describeCanceledLaterIntents(entry.canceledLaterIntentCount);
  return canceled === undefined ? failure : `${failure} ${canceled}`;
}

function getEntryKey(entry: SpatialSkeletonEditQueueEntry) {
  return `${entry.queueInstanceId ?? 0}:${entry.operationId}`;
}

/** Warns about stalled saves and reports each rejected edit once. */
export class SpatialSkeletonAuthorityNotificationController extends RefCounted {
  private readonly stalledTimers = new Map<
    string,
    ReturnType<typeof setTimeout>
  >();
  private readonly stalledNotifications = new Map<string, StatusMessage>();
  private readonly reportedFailures = new Set<string>();

  constructor(private readonly session: SpatialSkeletonEditSession) {
    super();
    this.registerDisposer(
      session.editQueueVersion.changed.add(() => this.update()),
    );
    this.update();
  }

  private update() {
    const entries = this.session.getEditQueueRows();
    const savingKeys = new Set<string>();
    for (const entry of entries) {
      const warning = entry.authorityLabels?.stalledWarning;
      if (
        entry.operationId === undefined ||
        entry.status !== "saving" ||
        warning === undefined ||
        !Number.isFinite(warning.delayMs) ||
        warning.delayMs < 0
      ) {
        continue;
      }
      const key = getEntryKey(entry);
      savingKeys.add(key);
      if (this.stalledTimers.has(key) || this.stalledNotifications.has(key)) {
        continue;
      }
      const timeout = setTimeout(() => {
        this.stalledTimers.delete(key);
        this.stalledNotifications.set(
          key,
          StatusMessage.showErrorMessage(warning.message),
        );
      }, warning.delayMs);
      this.stalledTimers.set(key, timeout);
    }
    for (const [key, timeout] of this.stalledTimers) {
      if (savingKeys.has(key)) continue;
      clearTimeout(timeout);
      this.stalledTimers.delete(key);
    }
    for (const [key, notification] of this.stalledNotifications) {
      if (savingKeys.has(key)) continue;
      notification.dispose();
      this.stalledNotifications.delete(key);
    }

    // The queue rows, unlike the bounded Recent activity, keep every rejected root.
    for (const entry of entries) {
      if (
        entry.operationId === undefined ||
        entry.status !== "not-saved" ||
        entry.canceledLaterIntentCount === undefined
      ) {
        continue;
      }
      const key = getEntryKey(entry);
      if (this.reportedFailures.has(key)) continue;
      const message = getAuthorityFailureMessage(entry);
      if (message === undefined) continue;
      this.reportedFailures.add(key);
      StatusMessage.showErrorMessage(message);
    }
  }

  disposed() {
    for (const timeout of this.stalledTimers.values()) clearTimeout(timeout);
    this.stalledTimers.clear();
    for (const notification of this.stalledNotifications.values()) {
      notification.dispose();
    }
    this.stalledNotifications.clear();
    super.disposed();
  }
}

const STATUS_PRESENTATIONS: Readonly<
  Record<
    SpatialSkeletonEditQueueStatus,
    { readonly label: string; readonly description: string }
  >
> = {
  "reload-required": {
    label: "Reload required",
    description: SPATIAL_SKELETON_RELOAD_REQUIRED_EDIT_REASON,
  },
  preparing: {
    label: "Preparing",
    description: "Preparing the local preview",
  },
  saving: {
    label: "Saving",
    description: "Being saved to the skeleton source",
  },
  reconciling: {
    label: "Reconciling",
    description: "Applying the authoritative result locally",
  },
  queued: {
    label: "Queued",
    description: "Waiting to be saved",
  },
  saved: {
    label: "Saved",
    description: "Saved to the skeleton source",
  },
  "not-saved": {
    label: "Not saved",
    description: "This edit was not saved",
  },
  reverted: {
    label: "Reverted",
    description: "The local preview was reverted",
  },
};

const PENDING_STATUSES: ReadonlySet<SpatialSkeletonEditQueueStatus> = new Set([
  "reload-required",
  "preparing",
  "saving",
  "reconciling",
  "queued",
]);

function lowercaseFirst(value: string) {
  return value.length === 0 ? value : value[0]!.toLowerCase() + value.slice(1);
}

function getEntryLabel(
  entry: Pick<SpatialSkeletonEditQueueEntry, "kind" | "commandLabel">,
) {
  const commandLabel = entry.commandLabel?.trim() || "Update skeleton";
  switch (entry.kind) {
    case "undo":
      return `Undo ${lowercaseFirst(commandLabel)}`;
    case "redo":
      return `Redo ${lowercaseFirst(commandLabel)}`;
    case "execute":
      return commandLabel;
  }
}

function makeEmptyState(text: string) {
  const empty = document.createElement("div");
  empty.className = "neuroglancer-skeleton-queue-empty-state";
  empty.textContent = text;
  return empty;
}

function makeStatusElement(
  status: SpatialSkeletonEditQueueStatus | SpatialSkeletonEditActivityStatus,
) {
  const element = document.createElement("span");
  element.className = "neuroglancer-skeleton-queue-status";
  const presentation = STATUS_PRESENTATIONS[status];
  element.textContent = presentation.label;
  element.title = presentation.description;
  return element;
}

function makeQueueRow(entry: SpatialSkeletonEditQueueEntry) {
  const row = document.createElement("div");
  row.className = "neuroglancer-skeleton-queue-row";
  row.dataset.status = entry.status;
  const action = document.createElement("span");
  action.className = "neuroglancer-skeleton-queue-action";
  action.textContent = getEntryLabel(entry);
  row.append(action, makeStatusElement(entry.status));
  return row;
}

function makeActivityRow(entry: SpatialSkeletonEditActivityEntry) {
  const row = document.createElement("div");
  row.className =
    "neuroglancer-skeleton-queue-row neuroglancer-skeleton-queue-activity-row";
  row.dataset.status = entry.status;
  const actionContainer = document.createElement("div");
  actionContainer.className =
    "neuroglancer-skeleton-queue-activity-action-container";
  const action = document.createElement("span");
  action.className = "neuroglancer-skeleton-queue-action";
  action.textContent = getEntryLabel(entry);
  actionContainer.appendChild(action);
  const details = [
    entry.reason,
    describeCanceledLaterIntents(entry.canceledLaterIntentCount),
  ].filter((value): value is string => value !== undefined && value !== "");
  if (details.length !== 0) {
    const reason = document.createElement("div");
    reason.className = "neuroglancer-skeleton-queue-activity-reason";
    reason.textContent = details.join(" ");
    reason.title = reason.textContent;
    actionContainer.appendChild(reason);
  }
  row.append(actionContainer, makeStatusElement(entry.status));
  return row;
}

export class SpatialSkeletonEditQueueTab extends Tab {
  private readonly queueSummary = document.createElement("div");
  private readonly reloadRequiredBanner = document.createElement("div");
  private readonly queueList = document.createElement("div");
  private readonly activityList = document.createElement("div");

  constructor(private readonly session: SpatialSkeletonEditSession) {
    super();
    const { element } = this;
    element.classList.add("neuroglancer-skeleton-queue-tab");

    const queuePanel = document.createElement("section");
    queuePanel.className = "neuroglancer-skeleton-queue";
    const queueHeader = document.createElement("div");
    queueHeader.className = "neuroglancer-skeleton-queue-header";
    const queueTitle = document.createElement("div");
    queueTitle.className = "neuroglancer-skeleton-queue-title";
    queueTitle.textContent = "Skeleton edit queue";
    this.queueSummary.className = "neuroglancer-skeleton-queue-summary";
    queueHeader.append(queueTitle, this.queueSummary);

    const banner = this.reloadRequiredBanner;
    banner.className = "neuroglancer-skeleton-queue-reload-required";
    banner.setAttribute("role", "alert");
    const bannerTitle = document.createElement("div");
    bannerTitle.className = "neuroglancer-skeleton-queue-reload-required-title";
    bannerTitle.textContent = "Reload required";
    const bannerReason = document.createElement("div");
    bannerReason.textContent = SPATIAL_SKELETON_RELOAD_REQUIRED_EDIT_REASON;
    const reloadButton = document.createElement("button");
    reloadButton.type = "button";
    reloadButton.textContent = "Reload page";
    this.registerEventListener(reloadButton, "click", () =>
      window.location.reload(),
    );
    banner.append(bannerTitle, bannerReason, reloadButton);

    const explanation = document.createElement("div");
    explanation.className = "neuroglancer-skeleton-queue-explanation";
    explanation.textContent =
      "Edits appear immediately and are saved in a safe order.";
    const queueListTitle = document.createElement("div");
    queueListTitle.className = "neuroglancer-skeleton-queue-section-title";
    queueListTitle.textContent = "Pending edits";
    this.queueList.className = "neuroglancer-skeleton-queue-list";
    const activityTitle = document.createElement("div");
    activityTitle.className = "neuroglancer-skeleton-queue-section-title";
    activityTitle.textContent = "Recent activity";
    const activityExplanation = document.createElement("div");
    activityExplanation.className =
      "neuroglancer-skeleton-queue-activity-explanation";
    activityExplanation.textContent = "Most recent completed actions.";
    this.activityList.className =
      "neuroglancer-skeleton-queue-list neuroglancer-skeleton-queue-activity-list";
    queuePanel.append(
      queueHeader,
      banner,
      explanation,
      queueListTitle,
      this.queueList,
      activityTitle,
      activityExplanation,
      this.activityList,
    );
    element.appendChild(queuePanel);

    this.registerDisposer(
      session.editQueueVersion.changed.add(() => this.updateQueuePanel()),
    );
    this.updateQueuePanel();
  }

  private updateQueuePanel() {
    const { session } = this;
    const reloadRequired = session.getReloadRequired() !== undefined;
    this.reloadRequiredBanner.hidden = !reloadRequired;
    const pendingEntries = session
      .getEditQueueRows()
      .filter((entry) => PENDING_STATUSES.has(entry.status));
    const pendingCount = pendingEntries.length;
    this.queueSummary.textContent = reloadRequired
      ? "Reload required"
      : pendingCount !== 0
        ? `${pendingCount} ${pendingCount === 1 ? "edit" : "edits"} pending`
        : "Up to date";
    this.queueList.replaceChildren(
      ...(pendingCount === 0
        ? [makeEmptyState("There are no pending skeleton edits.")]
        : pendingEntries.map(makeQueueRow)),
    );
    const activity = session.getEditQueueRecentActivity();
    this.activityList.replaceChildren(
      ...(activity.length === 0
        ? [makeEmptyState("There are no completed skeleton edits yet.")]
        : activity.map(makeActivityRow)),
    );
  }
}

/** Shows one persistent message the first time the layer needs a reload. */
class SpatialSkeletonReloadRequiredNotification extends RefCounted {
  private notification: StatusMessage | undefined;

  constructor(private readonly session: SpatialSkeletonEditSession) {
    super();
    this.registerDisposer(
      session.editQueueVersion.changed.add(() => this.update()),
    );
    this.update();
  }

  private update() {
    if (
      this.notification !== undefined ||
      this.session.getReloadRequired() === undefined
    ) {
      return;
    }
    this.notification = StatusMessage.showErrorMessage(
      SPATIAL_SKELETON_RELOAD_REQUIRED_EDIT_REASON,
      { label: "Reload page", callback: () => window.location.reload() },
    );
  }

  disposed() {
    this.notification?.dispose();
    super.disposed();
  }
}

export function registerSpatialSkeletonEditQueueTab(
  layer: SegmentationUserLayer,
  hidden: WatchableValueInterface<boolean>,
) {
  const session = layer.spatialSkeletonEditSession;
  layer.tabs.add("skeletonQueue", {
    label: "Queue",
    order: -44,
    getter: () => new SpatialSkeletonEditQueueTab(session),
    hidden,
  });
  layer.registerDisposer(
    new SpatialSkeletonAuthorityNotificationController(session),
  );
  layer.registerDisposer(
    new SpatialSkeletonReloadRequiredNotification(session),
  );
}
