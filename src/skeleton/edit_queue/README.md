# Skeleton edit queue

Optimistic editing of spatially indexed skeletons. An edit shows on screen at
once and is saved in the background; if the datasource rejects it, the screen
and the Undo history go back. This folder holds the generic part. A datasource
supplies only a planner and an edit request adapter (`api.ts`).

## Terms

- **Authority**: the datasource that saves edits, for example a CATMAID server.
  Its copy of a skeleton is the **authoritative** one.
- **Optimistic edit**: an edit that shows before the authority confirms it.
- **Preview**: the local result of the queued edits, shown in place of the
  authoritative skeleton.
- **Intent**: one queue entry. Its **kind** is execute, undo or redo. Its
  command's **action** names the edit, for example `addNodes`.
- **Plan**: the datasource's list of edit requests for one intent. The
  **planner** builds it. An **attempt** is one request of the plan.
- **Recipe**: the plan, preview and inverse preview that the queue keeps for one
  history step. Undo and Redo plan from it, never from the datasource's state.
- **Intent preview**: the preview and inverse preview of one intent.
- **Journal**: the ordered record of admitted intents, their state and their
  dependencies.
- **History step**: one pushed Execute, Undo or Redo in the Undo history.
- **Edit request scope**: the key whose edit requests run one at a time, for
  example one CATMAID project. A **lock** on a scope is held, kept or released.
- **Outcome**: the final result of an intent: committed, unchanged, or reload
  required.
- **Reconciliation**: apply the authority's answer to the preview.
- **Rollback and replay**: remove previews, then apply the surviving ones again.
- **Logical id / physical id**: the id the app refers to / the id the authority
  stores. A **provisional id** is a physical id that the authority has not
  created yet.
- **Generation**: a counter that advances on each change of a skeleton, so that
  a stale read or preview is refused.
- **Reload required**: a permanent stop state. Local state may no longer match
  the authority, so only a page reload recovers.

The design follows client-side prediction in networked games. The authority is
the authoritative server; a preview is the prediction; reconciliation and
rollback and replay keep the same meaning.

## Where the code lives

| File | Holds |
|---|---|
| `api.ts` | The contract a datasource implements: planner, edit request adapter, preview hints. The only file a datasource imports. |
| `edit_queue.ts` | `SpatialSkeletonEditQueue`, the one owner of the edit flow. |
| `edit_intent_journal.ts` | The journal. |
| `request_scheduler.ts` | Locks per edit request scope, and the attempts that run under them. |
| `undo_history.ts` | The bounded Undo and Redo stacks, confirmed and previewed. |
| `engine_hooks.ts` | The preview, history and pending-edit hooks the queue calls. |
| `queue_input.ts` | The complete skeletons an Execute or Redo needs before it is planned. |
| `types.ts` | Intent state, outcomes, Reload required, Queue and Recent activity rows. |
| `complete_skeleton*.ts`, `logical_id_map.ts` | Complete skeletons, deltas and logical ids. |

eslint stops this folder from importing a datasource, and stops a datasource
from importing anything here but `api.ts`.

## Runtime structure

```text
submitExecute / submitUndo / submitRedo
  -> admit: check Reload required and capacity, push the history step,
     record the intent in the journal
  -> prepare: acquire complete inputs, plan, preparePreview, stagePreview
  -> send: take the scope lock, run each attempt of the plan
  -> reconcile: applyAuthoritative, confirm the history step, release the lock
```

Preparation of later intents runs while earlier ones are saving. Sending is in
intent order: one plan runs at a time, always the oldest unresolved intent.

## Design decisions

**One lock per edit request scope.** Each scope has one first-in, first-out
lock for the whole page, so two layers that edit the same CATMAID project never
send at the same time. A compound plan keeps its lock for all its attempts.
Each new intent, Undo and Redo included, takes the lock again, so it cannot
pass a waiting intent of another layer. Preparation and previews do not wait
for the lock.

**Failure before any commit.** If the authority rejects an intent and nothing
of it was committed, the queue cancels it and every later unsent intent, rolls
back their previews and replays the earlier ones in one step, and rolls the
history back to before the failed step. Later intents report "Canceled because
an earlier edit was not saved." A failed Execute never becomes a Redo.

**Undo of an unsent edit.** If an Undo arrives while its edit has not been sent,
both are canceled and neither is sent. The pair shows as Reverted.

**Reload required.** The queue enters it when local state can no longer be
trusted:

- `authority-indeterminate`: a request started and its result is unknown.
- `committed-preview-apply-failed`: the authority committed, but the preview
  could not apply it. A later attempt that fails after an earlier attempt of
  the same plan committed is this case too.
- `local-preview-reset-failed`: a rollback could not be shown.

The first cause wins. All unsent intents are canceled, the Undo history is
cleared, and Execute, Undo and Redo are refused. In the first two cases the
scope lock is kept, because the authority may have changed; in the third it is
released. There is no automatic retry and no compensating request.

**No check at outcome time.** A validated response and the complete inputs the
plan was built from are the proof. Reconciliation applies the returned ids and
any corrected delta, then adopts once. It does not read the skeleton again from
the authority.

**Ids during overlapping Undo and Redo.** An intent refers to nodes and
skeletons by logical id. Each intent's provisional ids are layered over the
authoritative ids until it commits. A request resolves physical ids just before
it is sent, under the lock, so an Undo can delete a node that an earlier Add is
still creating.

**Disposal.** Disposing the queue cancels unsent intents and rolls back their
previews. It never sends an inverse request.

## Edit tool and selection details

The UI submits every edit through `skeleton/edit/submit_edits.ts`. An action the
active source does not support, or any action under Reload required, creates no
intent, history step or request. Editing is also disabled while the layer's
segmentation group has equivalences, because an edit targets one skeleton id
and an equivalence would show it merged with others.

**A drag follows its node by logical id.** At mousedown the edit tool takes the
node's logical handle. Each pointer move and the mouseup resolve it to the
current physical id, so a saved Add, Split or Merge during the gesture cannot
send the Move to an old provisional id. The dragged position is tool state,
drawn in place of the stored position until the Move is queued. Deactivating
the tool, or leaving the mode, abandons the drag and a Shift+click Add that has
not finished: neither submits anything afterwards.

**Property editors keep focus.** Radius, Description and Confidence take the
node's logical handle when editing starts, resolve it to its current node when
they save, and compare against that node, not against the value they rendered. While one of them has focus, or a
press that started in the details is down, the details view waits to rebuild,
so a saved edit elsewhere does not steal focus or the pressed button. It
catches up on blur or pointer release.

**Undo and Redo buttons** ask the session whether Undo or Redo is possible and
take their labels from the Undo history. Under Reload required both are
disabled, and the edit tool leaves every mode.

## Add an editable datasource

Implement `EditableSkeletonSource` from `api.ts`:

1. `editPlannerProvider.createPlanner(context)` returns a planner and an edit
   request adapter.
2. The planner turns a command into a description, then into a plan and a
   preview delta, and turns committed attempts into a reconciliation.
3. The adapter sends one request, names its `editRequestScope`, and classifies
   a failure as not started, rejected or indeterminate. A wrong classification
   is the one way a datasource can corrupt state: when in doubt, answer
   indeterminate.
4. Optionally, a `provisionalPhysicalIdPolicy` chooses the provisional ids that
   the authority's ids cannot collide with.
