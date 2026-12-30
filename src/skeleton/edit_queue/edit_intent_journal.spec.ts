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

import type { SpatialSkeletonAction } from "#src/skeleton/edit_queue/edit_commands.js";
import type {
  SpatialSkeletonIntentAdmission,
  SpatialSkeletonIntentRecord,
  SpatialSkeletonIntentIdReservation,
} from "#src/skeleton/edit_queue/edit_intent_journal.js";
import { SpatialSkeletonIntentJournal } from "#src/skeleton/edit_queue/edit_intent_journal.js";
import type { SpatialSkeletonLogicalResourceHandle } from "#src/skeleton/edit_queue/logical_id_map.js";
import {
  spatialSkeletonLogicalNode,
  spatialSkeletonLogicalSegment,
} from "#src/skeleton/edit_queue/logical_id_map.js";

interface Types {
  readonly input: {
    readonly label: string;
    readonly action: SpatialSkeletonAction;
  };
  readonly plan: undefined;
  readonly preview: string;
  readonly inversePreview: string;
  readonly editRequest: unknown;
  readonly result: unknown;
  readonly reconciliation: unknown;
}

type Journal = SpatialSkeletonIntentJournal<Types>;
type IntentRecord = SpatialSkeletonIntentRecord<Types>;

let nextStepId = 1;

function makeJournal(capacity = 64): Journal {
  return new SpatialSkeletonIntentJournal<Types>(capacity);
}

function makeAdmission(
  label: string,
  handle: SpatialSkeletonLogicalResourceHandle,
  options: Partial<SpatialSkeletonIntentAdmission<Types>> & {
    readonly undoes?: IntentRecord;
  } = {},
): SpatialSkeletonIntentAdmission<Types> {
  const { undoes, ...rest } = options;
  const stepId = nextStepId++;
  return {
    historyStep: {
      stepId,
      entryId: undoes?.historyStep.entryId ?? stepId,
      label,
      kind: undoes === undefined ? "execute" : "undo",
      semanticDependencyStepIds: [],
    },
    input: { label, action: "moveNodes" },
    resources: [{ handle, access: "write" }],
    semanticDependencyIntentIds: [],
    preview: `after:${label}`,
    ...rest,
  };
}

function admitPreviewed(
  journal: Journal,
  admission: SpatialSkeletonIntentAdmission<Types>,
  reservation?: SpatialSkeletonIntentIdReservation,
) {
  const record = journal.admit(admission, reservation);
  journal.setPreviewState(record.intentId, "exact");
  return journal.get(record.intentId)!;
}

function dependsOn(journal: Journal, intentId: number, dependency: number) {
  return journal.hasUnresolvedDependency(
    intentId,
    (record) => record.intentId === dependency,
  );
}

function commitIntent(journal: Journal, intentId: number) {
  journal.claimAuthorityPlan(intentId);
  journal.markAuthorityCommitStarted(intentId);
  journal.recordCommittedEditRequestAttempt(intentId, {
    editRequest: undefined,
    result: undefined,
  });
  journal.markAuthorityCommitted(intentId);
  journal.resolveCommitted(intentId, "committed");
}

function reject(journal: Journal, intentId: number, rootError: unknown) {
  journal.rejectActiveSuffix(intentId, {
    rootReason: "rejected",
    rootError,
    laterError: new Error("Canceled because an earlier edit was not saved."),
  });
}

describe("pending edits", () => {
  it("an edit depends on earlier edits to the same skeleton and on edits history orders before it", () => {
    const journal = makeJournal();
    const segmentA = spatialSkeletonLogicalSegment("A");
    const segmentB = spatialSkeletonLogicalSegment("B");
    const nodeA = spatialSkeletonLogicalNode("A:node");

    const merge = admitPreviewed(journal, makeAdmission("merge", segmentA));
    const edit = admitPreviewed(journal, {
      ...makeAdmission("edit", nodeA),
      resources: [
        { handle: segmentA, access: "read" },
        { handle: nodeA, access: "write" },
      ],
    });
    const independent = admitPreviewed(
      journal,
      makeAdmission("independent", segmentB),
    );
    const historyOrdered = admitPreviewed(journal, {
      ...makeAdmission("history", segmentB),
      semanticDependencyIntentIds: [edit.intentId],
    });

    expect(dependsOn(journal, edit.intentId, merge.intentId)).toBe(true);
    expect(journal.hasUnresolvedDependency(independent.intentId)).toBe(false);
    expect(
      dependsOn(journal, historyOrdered.intentId, independent.intentId),
    ).toBe(true);
    expect(dependsOn(journal, historyOrdered.intentId, edit.intentId)).toBe(
      true,
    );
  });

  it("numbers edits in the order they were made, and a canceled number goes to the next edit", () => {
    const journal = makeJournal();
    const reserved = journal.reserveIntentId();
    const first = admitPreviewed(
      journal,
      makeAdmission("first", spatialSkeletonLogicalSegment(1)),
      reserved,
    );
    expect(first.intentId).toBe(1);

    journal.cancelIntentIdReservation(journal.reserveIntentId());
    const second = admitPreviewed(
      journal,
      makeAdmission("second", spatialSkeletonLogicalSegment(2)),
    );
    expect(second.intentId).toBe(2);
  });

  it("a rejected edit cancels every later pending edit", () => {
    const journal = makeJournal();
    const segmentA = spatialSkeletonLogicalSegment("A");
    const segmentB = spatialSkeletonLogicalSegment("B");
    const first = admitPreviewed(journal, makeAdmission("first", segmentA));
    const second = admitPreviewed(journal, makeAdmission("second", segmentA));
    const third = admitPreviewed(journal, {
      ...makeAdmission(
        "third",
        spatialSkeletonLogicalNode("created-by-second"),
      ),
      semanticDependencyIntentIds: [second.intentId],
    });
    const independent = admitPreviewed(
      journal,
      makeAdmission("independent", segmentB),
    );

    reject(journal, first.intentId, "CATMAID rejected merge");
    expect(journal.get(first.intentId)).toMatchObject({
      terminal: true,
      state: { authority: "unchanged", unchangedReason: "rejected" },
      rejectionReason: "CATMAID rejected merge",
      canceledLaterIntentCount: 3,
    });
    for (const intentId of [
      second.intentId,
      third.intentId,
      independent.intentId,
    ]) {
      expect(journal.get(intentId)).toMatchObject({
        terminal: true,
        state: { authority: "unchanged", unchangedReason: "not-started" },
      });
    }
    expect(journal.getFirstUnresolved()).toBeUndefined();
  });

  it("accepts pending edits up to its capacity, and always accepts an Undo that cancels an unsent edit", () => {
    const journal = makeJournal(2);
    const segmentA = spatialSkeletonLogicalSegment("A");
    const segmentB = spatialSkeletonLogicalSegment("B");
    const first = admitPreviewed(journal, makeAdmission("first", segmentA));
    const second = admitPreviewed(journal, makeAdmission("second", segmentB));

    expect(journal.canAdmit()).toBe(false);
    expect(journal.canCancel(second.intentId)).toBe(true);
    admitPreviewed(
      journal,
      makeAdmission("undo second", segmentB, {
        undoes: second,
        cancelsIntentId: second.intentId,
      }),
    );
    expect(journal.canAdmit()).toBe(false);

    commitIntent(journal, first.intentId);
    expect(journal.canAdmit()).toBe(true);
  });

  it("a finished edit no longer holds back later edits", () => {
    const journal = makeJournal();
    const segment = spatialSkeletonLogicalSegment("A");
    const first = admitPreviewed(journal, makeAdmission("first", segment));
    commitIntent(journal, first.intentId);
    const second = admitPreviewed(journal, makeAdmission("second", segment));
    commitIntent(journal, second.intentId);
    const active = admitPreviewed(journal, makeAdmission("active", segment));

    expect(journal.hasUnresolvedDependency(active.intentId)).toBe(false);
    expect(journal.compactTerminalRecords(new Set())).toHaveLength(2);
    expect(journal.get(second.intentId)).toBeUndefined();
  });

  it("keeps an edit and the Undo that cancels it until both finish", () => {
    const journal = makeJournal();
    const segment = spatialSkeletonLogicalSegment("A");
    const original = admitPreviewed(
      journal,
      makeAdmission("original", segment),
    );
    const undo = admitPreviewed(
      journal,
      makeAdmission("undo original", segment, {
        undoes: original,
        cancelsIntentId: original.intentId,
      }),
    );
    commitIntent(journal, original.intentId);

    expect(journal.compactTerminalRecords(new Set())).toHaveLength(0);
    expect(journal.get(original.intentId)).toBeDefined();

    commitIntent(journal, undo.intentId);
    expect(journal.compactTerminalRecords(new Set())).toHaveLength(2);
    expect([...journal.values()]).toEqual([]);
  });

  it("Undo of an unsent edit cancels both and later edits still wait for the edit before them", () => {
    const journal = makeJournal();
    const segment = spatialSkeletonLogicalSegment("A");
    const blocker = admitPreviewed(journal, makeAdmission("blocker", segment));
    const execute = admitPreviewed(journal, makeAdmission("execute", segment));
    const undo = admitPreviewed(
      journal,
      makeAdmission("undo execute", segment, {
        undoes: execute,
        cancelsIntentId: execute.intentId,
      }),
    );

    journal.resolveQueuedCancellationPair(execute.intentId, undo.intentId);
    for (const intentId of [execute.intentId, undo.intentId]) {
      expect(journal.get(intentId)).toMatchObject({
        terminal: true,
        state: { authority: "unchanged", unchangedReason: "no-op" },
      });
    }
    const follower = admitPreviewed(
      journal,
      makeAdmission("follower", segment),
    );
    expect(dependsOn(journal, follower.intentId, blocker.intentId)).toBe(true);
  });

  it("Undo does not cancel an unsent edit that a later edit depends on", () => {
    const journal = makeJournal();
    const segment = spatialSkeletonLogicalSegment("A");
    const execute = admitPreviewed(journal, makeAdmission("execute", segment));
    admitPreviewed(journal, {
      ...makeAdmission("observer", spatialSkeletonLogicalSegment("B")),
      semanticDependencyIntentIds: [execute.intentId],
    });
    expect(() =>
      admitPreviewed(
        journal,
        makeAdmission("undo execute", segment, {
          undoes: execute,
          cancelsIntentId: execute.intentId,
        }),
      ),
    ).toThrow(/active intent .* observed/);
  });

  it("refuses an edit that depends on a rejected edit", () => {
    const journal = makeJournal();
    const first = admitPreviewed(
      journal,
      makeAdmission("first", spatialSkeletonLogicalSegment("A")),
    );
    reject(journal, first.intentId, new Error("rejected"));
    expect(() =>
      admitPreviewed(journal, {
        ...makeAdmission("after rejection", spatialSkeletonLogicalSegment("B")),
        semanticDependencyIntentIds: [first.intentId],
      }),
    ).toThrow(/rejected intent/);
  });
});
