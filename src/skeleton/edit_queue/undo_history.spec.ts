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

import { SpatialSkeletonUndoHistory } from "#src/skeleton/edit_queue/undo_history.js";

describe("undo and redo history", () => {
  it("Undo and Redo offer the most recent edit first, even before it is saved", () => {
    const history = new SpatialSkeletonUndoHistory();
    const first = history.pushExecute("First");
    const second = history.pushExecute("Second");

    expect(history.undoLabel.value).toBe("Second");
    const undoSecond = history.pushUndo()!;
    expect(undoSecond).toMatchObject({
      kind: "undo",
      entryId: second.entryId,
      semanticDependencyStepIds: [second.stepId],
    });
    expect(history.undoLabel.value).toBe("First");
    expect(history.redoLabel.value).toBe("Second");

    const undoFirst = history.pushUndo()!;
    expect(undoFirst.semanticDependencyStepIds).toEqual([undoSecond.stepId]);
    const redoFirst = history.pushRedo()!;
    expect(redoFirst).toMatchObject({
      kind: "redo",
      entryId: first.entryId,
      semanticDependencyStepIds: [undoFirst.stepId],
    });
  });

  it("an edit counts as saved only once every earlier edit is saved", () => {
    const history = new SpatialSkeletonUndoHistory();
    const first = history.pushExecute("First");
    const second = history.pushExecute("Second");

    history.confirm(second);
    expect(history.getPendingSteps()).toEqual([first, second]);
    history.confirm(first);
    expect(history.getPendingSteps()).toEqual([]);
    expect(history.undoLabel.value).toBe("Second");
  });

  it("an edit that never started can be withdrawn only if it is the newest one", () => {
    const history = new SpatialSkeletonUndoHistory();
    const original = history.pushExecute("Original");
    history.confirm(original);
    const undo = history.pushUndo()!;
    history.confirm(undo);

    const replacement = history.pushExecute("Replacement");
    expect(history.canRedo.value).toBe(false);
    history.abandonLatest(replacement);
    expect(history.canUndo.value).toBe(false);
    expect(history.redoLabel.value).toBe("Original");

    const first = history.pushExecute("First");
    const second = history.pushExecute("Second");
    expect(() => history.abandonLatest(first)).toThrow(/latest staged/);
    history.abandonLatest(second);
    history.abandonLatest(first);
  });

  it("reset clears Undo and Redo", () => {
    const history = new SpatialSkeletonUndoHistory();
    const confirmed = history.pushExecute("Confirmed");
    history.confirm(confirmed);
    const failed = history.pushExecute("Failed");
    history.pushExecute("Canceled later");

    expect(history.reset()).toBe(true);
    expect(history.canUndo.value).toBe(false);
    expect(history.canRedo.value).toBe(false);
    expect(history.getRetainedEntryIds()).toEqual([]);
    expect(history.getPendingSteps()).toEqual([]);

    expect(() => history.confirm(failed)).not.toThrow();
    expect(history.reset()).toBe(false);
  });

  it("Undo goes back at most the history limit", () => {
    const history = new SpatialSkeletonUndoHistory({ capacity: 3 });
    const tickets = Array.from({ length: 5 }, (_, index) =>
      history.pushExecute(`Command ${index + 1}`),
    );
    for (const ticket of tickets) history.confirm(ticket);

    expect(history.getRetainedEntryIds()).toEqual(
      tickets.slice(-3).map(({ entryId }) => entryId),
    );
    expect([
      history.pushUndo(),
      history.pushUndo(),
      history.pushUndo(),
    ]).not.toContain(undefined);
    expect(history.pushUndo()).toBeUndefined();
  });

  it("restores Redo and capacity entries displaced by a rejected Execute", () => {
    const history = new SpatialSkeletonUndoHistory({ capacity: 2 });
    const first = history.pushExecute("First");
    history.confirm(first);
    const second = history.pushExecute("Second");
    history.confirm(second);
    history.confirm(history.pushUndo()!);
    const failed = history.pushExecute("Failed");
    const later = history.pushExecute("Later");
    expect(history.canRedo.value).toBe(false);

    history.rollbackFrom(failed);
    expect(history.undoLabel.value).toBe("First");
    expect(history.redoLabel.value).toBe("Second");
    expect(history.getRetainedEntryIds()).toEqual([
      first.entryId,
      second.entryId,
    ]);
    history.confirm(later);
    expect(history.redoLabel.value).toBe("Second");
    const redo = history.pushRedo()!;
    expect(redo.stepId).toBeGreaterThan(later.stepId);
    history.confirm(redo);
    expect(history.undoLabel.value).toBe("Second");

    const overflow = history.pushExecute("Overflow");
    history.rollbackFrom(overflow);
    history.confirm(history.pushUndo()!);
    history.confirm(history.pushUndo()!);
    expect(history.pushUndo()).toBeUndefined();
    expect(history.redoLabel.value).toBe("First");
  });

  it.each(["undo", "redo"] as const)(
    "restores the source stack after rejected %s",
    (kind) => {
      const history = new SpatialSkeletonUndoHistory();
      const original = history.pushExecute("Original");
      history.confirm(original);
      if (kind === "redo") history.confirm(history.pushUndo()!);
      const failed = (
        kind === "undo" ? history.pushUndo() : history.pushRedo()
      )!;
      history.pushExecute("Canceled later");
      history.rollbackFrom(failed);
      expect(history.canUndo.value).toBe(kind === "undo");
      expect(history.canRedo.value).toBe(kind === "redo");
      const retry = (
        kind === "undo" ? history.pushUndo() : history.pushRedo()
      )!;
      expect(retry.entryId).toBe(original.entryId);
      history.confirm(retry);
      expect(history.canUndo.value).toBe(kind === "redo");
      expect(history.canRedo.value).toBe(kind === "undo");
    },
  );

  it("a rejected edit drops itself and later edits from history, and keeps earlier ones", () => {
    const history = new SpatialSkeletonUndoHistory({ capacity: 2 });
    const pending = history.pushExecute("Still saving");
    const reverted = history.pushExecute("Reverted before failure");
    const undo = history.pushUndo()!;
    history.confirm(reverted);
    history.confirm(undo);
    const failed = history.pushExecute("Failed");
    const later = history.pushExecute("Reverted after failure");
    const laterUndo = history.pushUndo()!;
    history.confirm(later);
    history.confirm(laterUndo);
    expect(history.getRetainedEntryIds()).toContain(reverted.entryId);

    history.rollbackFrom(failed);
    expect(history.getPendingSteps()).toEqual([pending, reverted, undo]);
    expect(history.undoLabel.value).toBe("Still saving");
    expect(history.redoLabel.value).toBe("Reverted before failure");
    history.confirm(later);
    history.confirm(laterUndo);
    history.confirm(pending);
    expect(history.getPendingSteps()).toEqual([]);
    expect(history.getRetainedEntryIds()).toEqual([
      pending.entryId,
      reverted.entryId,
    ]);
    expect(history.redoLabel.value).toBe("Reverted before failure");
  });

  it("rejects a missing rollback boundary instead of silently losing history", () => {
    const history = new SpatialSkeletonUndoHistory();
    const confirmed = history.pushExecute("Saved");
    history.confirm(confirmed);
    expect(() => history.rollbackFrom(confirmed)).toThrow(/rollback boundary/);
    expect(history.undoLabel.value).toBe("Saved");
  });

  it("resets history when its source changes", () => {
    const history = new SpatialSkeletonUndoHistory();
    history.pushExecute("Move");
    expect(history.setSource({ id: 1 })).toBe(true);
    expect(history.canUndo.value).toBe(false);
    expect(history.setSource(history)).toBe(true);
    expect(history.setSource(history)).toBe(false);
  });
});
