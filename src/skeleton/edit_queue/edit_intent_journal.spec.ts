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
  SpatialSkeletonIntentSequenceReservation,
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
  reservation?: SpatialSkeletonIntentSequenceReservation,
) {
  const record = journal.admit(admission, reservation);
  journal.setPreviewState(record.sequence, "exact");
  return journal.get(record.sequence)!;
}

function dependsOn(journal: Journal, sequence: number, dependency: number) {
  return journal.hasUnresolvedDependency(
    sequence,
    (record) => record.sequence === dependency,
  );
}

function commitIntent(journal: Journal, sequence: number) {
  journal.claimAuthorityPlan(sequence);
  journal.markAuthorityCommitStarted(sequence);
  journal.recordCommittedEditRequestAttempt(sequence, {
    editRequest: undefined,
    result: undefined,
  });
  journal.markAuthorityCommitted(sequence);
  journal.resolveCommitted(sequence, "committed");
}

function reject(journal: Journal, sequence: number, rootError: unknown) {
  journal.rejectActiveSuffix(sequence, {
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
      semanticDependencyIntentIds: [edit.sequence],
    });

    expect(dependsOn(journal, edit.sequence, merge.sequence)).toBe(true);
    expect(journal.hasUnresolvedDependency(independent.sequence)).toBe(false);
    expect(
      dependsOn(journal, historyOrdered.sequence, independent.sequence),
    ).toBe(true);
    expect(dependsOn(journal, historyOrdered.sequence, edit.sequence)).toBe(
      true,
    );
  });

  it("numbers edits in the order they were made, and a canceled number goes to the next edit", () => {
    const journal = makeJournal();
    const reserved = journal.reserveSequence();
    const first = admitPreviewed(
      journal,
      makeAdmission("first", spatialSkeletonLogicalSegment(1)),
      reserved,
    );
    expect(first.sequence).toBe(1);

    journal.cancelSequenceReservation(journal.reserveSequence());
    const second = admitPreviewed(
      journal,
      makeAdmission("second", spatialSkeletonLogicalSegment(2)),
    );
    expect(second.sequence).toBe(2);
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
      semanticDependencyIntentIds: [second.sequence],
    });
    const independent = admitPreviewed(
      journal,
      makeAdmission("independent", segmentB),
    );

    reject(journal, first.sequence, "CATMAID rejected merge");
    expect(journal.get(first.sequence)).toMatchObject({
      terminal: true,
      state: { authority: "unchanged", unchangedReason: "rejected" },
      rejectionReason: "CATMAID rejected merge",
      canceledLaterIntentCount: 3,
    });
    for (const sequence of [
      second.sequence,
      third.sequence,
      independent.sequence,
    ]) {
      expect(journal.get(sequence)).toMatchObject({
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
    expect(journal.canCancel(second.sequence)).toBe(true);
    admitPreviewed(
      journal,
      makeAdmission("undo second", segmentB, {
        undoes: second,
        cancelsIntentId: second.sequence,
      }),
    );
    expect(journal.canAdmit()).toBe(false);

    commitIntent(journal, first.sequence);
    expect(journal.canAdmit()).toBe(true);
  });

  it("a finished edit no longer holds back later edits", () => {
    const journal = makeJournal();
    const segment = spatialSkeletonLogicalSegment("A");
    const first = admitPreviewed(journal, makeAdmission("first", segment));
    commitIntent(journal, first.sequence);
    const second = admitPreviewed(journal, makeAdmission("second", segment));
    commitIntent(journal, second.sequence);
    const active = admitPreviewed(journal, makeAdmission("active", segment));

    expect(journal.hasUnresolvedDependency(active.sequence)).toBe(false);
    expect(journal.compactTerminalRecords(new Set())).toHaveLength(2);
    expect(journal.get(second.sequence)).toBeUndefined();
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
        cancelsIntentId: original.sequence,
      }),
    );
    commitIntent(journal, original.sequence);

    expect(journal.compactTerminalRecords(new Set())).toHaveLength(0);
    expect(journal.get(original.sequence)).toBeDefined();

    commitIntent(journal, undo.sequence);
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
        cancelsIntentId: execute.sequence,
      }),
    );

    journal.resolveQueuedCancellationPair(execute.sequence, undo.sequence);
    for (const sequence of [execute.sequence, undo.sequence]) {
      expect(journal.get(sequence)).toMatchObject({
        terminal: true,
        state: { authority: "unchanged", unchangedReason: "no-op" },
      });
    }
    const follower = admitPreviewed(
      journal,
      makeAdmission("follower", segment),
    );
    expect(dependsOn(journal, follower.sequence, blocker.sequence)).toBe(true);
  });

  it("Undo does not cancel an unsent edit that a later edit depends on", () => {
    const journal = makeJournal();
    const segment = spatialSkeletonLogicalSegment("A");
    const execute = admitPreviewed(journal, makeAdmission("execute", segment));
    admitPreviewed(journal, {
      ...makeAdmission("observer", spatialSkeletonLogicalSegment("B")),
      semanticDependencyIntentIds: [execute.sequence],
    });
    expect(() =>
      admitPreviewed(
        journal,
        makeAdmission("undo execute", segment, {
          undoes: execute,
          cancelsIntentId: execute.sequence,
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
    reject(journal, first.sequence, new Error("rejected"));
    expect(() =>
      admitPreviewed(journal, {
        ...makeAdmission("after rejection", spatialSkeletonLogicalSegment("B")),
        semanticDependencyIntentIds: [first.sequence],
      }),
    ).toThrow(/rejected intent/);
  });
});
