# NA-921 · Export a local skeleton as SWC

Design for review · 23 December 2026 · [NA-921](https://metacell.atlassian.net/browse/NA-921)

## What the tracer gets

Select one skeleton in the **Skeleton** tab and choose **Export SWC**. Neuroglancer
downloads `skeleton-<segmentId>.swc` with the entire tree, including branches outside
the viewport, collapsed rows and nodes hidden by filters. If a tracer adds five nodes
and sees them in the complete local preview, all five go into the file even while
CATMAID is saving them. Export has no effect on the edit queue or undo history.

The same action works for read-only CATMAID and precomputed skeletons. “Local”
means the complete version in the viewer at the instant of export. A download
records that version even if a pending edit later fails on the server.

NeuroGlass can call the same API with compartment labels, radius corrections and
study or task metadata. [NA-923](https://metacell.atlassian.net/browse/NA-923)
motivates a specific case where a label on one node applies to its descendants
until another label takes over. The client decides how to propagate it.

## Public API

Expose a synchronous method on `SegmentationUserLayer`. The caller supplies the
segment ID, so a host can target a task skeleton without changing the selection.
The method returns text. Only the UI initiates a download.

```ts
interface SwcNodeAttributes {
  readonly type: number;
  readonly radiusMicrometers: number;
}

interface SwcExportOptions {
  readonly headers?: readonly string[];
  readonly resolveNodeAttributes?: (context: {
    readonly node: SkeletonNode;
    readonly defaults: SwcNodeAttributes;
    readonly parent: SwcNodeAttributes | undefined;
  }) => Partial<SwcNodeAttributes> | undefined;
}

interface SegmentationUserLayer {
  exportSkeletonAsSwc(segmentId: bigint, options?: SwcExportOptions): string;
}
```

For a valid tree, invoke the resolver once per node, parent first. The client
receives a read-only view of the original node with its local IDs, the current
node's converted defaults and the parent's **final** attributes. The root has
no parent. The resolver can consult a map keyed by the original `bigint` ID,
including provisional IDs and precomputed vertex `0n`. SWC row IDs are local
to the file and never used for these lookups.

Apply each defined override independently. An omitted or `undefined` field
keeps that node's default. An explicit `0` is meaningful. Core never copies
attributes from a parent automatically. A resolver can change type and radius
only. Positions, connectivity and row numbering stay under Neuroglancer's control.
Callers prepare any external metadata before the call and keep it stable during
the traversal.

### Example for NeuroGlass

```ts
const plain = layer.exportSkeletonAsSwc(segmentId);

// These maps belong to the requested skeleton and use its current local IDs.
const labels = new Map<bigint, number>([
  [20n, 2],
  [40n, 3],
  [50n, 0],
]);
const radii = new Map<bigint, number>([[20n, 0.6]]);

const enriched = layer.exportSkeletonAsSwc(segmentId, {
  headers: ["Study Allen", "Task 42"],
  resolveNodeAttributes({ node, defaults, parent }) {
    return {
      type: labels.get(node.nodeId) ?? parent?.type ?? defaults.type,
      radiusMicrometers: radii.get(node.nodeId) ?? defaults.radiusMicrometers,
    };
  },
});
```

For this example, every source radius is 250 nm. The diagram shows local IDs
on the left and the resulting SWC body on the right.

```text
Local tree                       id type x y z radius parent
10  unlabelled                    1  0   0 0 0 0.25   -1
└─ 20  axon                       2  2   1 0 0 0.6     1
   ├─ 30  inherits axon           3  2   2 0 0 0.25    2
   ├─ 40  basal dendrite          4  3   1 1 0 0.25    2
   │  └─ 50  explicitly unknown   5  0   1 2 0 0.25    4
   └─ 60  inherits axon           6  2   1 0 1 0.25    2
```

Node 30 inherits its parent's type and keeps its own radius. Node 50 stops
inheritance. Node 60 still inherits the axon label from node 20.
The example assumes the client wants inheritance for every type. A client can
exclude soma or supply explicit per-node values using the same API.

## From selection to file

The integration points below refer to
[`feature/edit-mode` at 41401e65](https://github.com/MetaCell/neuroglancer/tree/41401e65b08e9dc83e5e3df80fcc12c09247cf67).

### 1. Capture the complete local tree

Use the layer's [`SkeletonNodeAccess`](https://github.com/MetaCell/neuroglancer/blob/41401e65b08e9dc83e5e3df80fcc12c09247cf67/src/skeleton/navigation.ts#L739-L751).
Read `getSegmentNodes`, optional `getSegmentLoopEdges`, `parentsInferred` and
source geometry together before invoking client code. Hold that one snapshot
throughout export. Avoid reading mutable viewer selection or chunk buffers
again during traversal. Keep client inputs isolated from writable cache data.

| State of the requested segment                                  | Behaviour                                                 |
| --------------------------------------------------------------- | --------------------------------------------------------- |
| Complete local tree, including a published preview              | Export immediately, including provisional nodes.          |
| Only spatial browse chunks, no loaded data or an empty skeleton | Explain that a complete skeleton must be loaded.          |
| A local edit is still a marker and the tab shows an older tree  | Disable export until the exact local preview is ready.    |
| Removed segment or untrusted state requiring reload             | Explain that the skeleton must be reselected or reloaded. |

Share the availability checks between the layer method and the tab. Match
preparations by segment ID and stable handle as the Skeleton tab does in
`getSpatialSkeletonDetailsPreparationState`. An edit to a different skeleton
does not block this one. Export never fetches a replacement tree or waits for
server acknowledgement.

### 2. Normalize geometry and check the tree

Use the source's physical coordinate system. Ignore camera, display alignment
and voxel readouts. Convert coordinates and radii to micrometres exactly once.
Add a small source-specific adapter alongside node access for physical units
and geometry metadata. Both adapters produce a common snapshot with original
nodes, positions in µm, optional radii in µm, parent provenance and loop edges.
The traversal and serializer need no datasource imports.

| Source      | Position and radius                                                                                                                                                                        | Parents                                                             |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------- |
| CATMAID     | Divide project coordinates and measured radius in nm by 1,000.                                                                                                                             | Preserve explicit parent IDs.                                       |
| Precomputed | Apply the skeleton metadata affine to stored positions, then divide nm by 1,000. Scale a stored radius by the uniform spatial scale before conversion. Translation affects positions only. | Reuse the viewer's inferred parents and check the extra loop edges. |

The current [precomputed node conversion](https://github.com/MetaCell/neuroglancer/blob/41401e65b08e9dc83e5e3df80fcc12c09247cf67/src/skeleton/topology.ts#L263-L302)
exposes positions and topology. Also make the optional scalar `float32`
[`radius` vertex attribute](https://github.com/MetaCell/neuroglancer/blob/41401e65b08e9dc83e5e3df80fcc12c09247cf67/src/datasource/precomputed/skeletons.md)
available when preparing the snapshot. Use the same skeleton metadata whether
the source is standalone or attached to a volume. If a measured radius has no
unique physical scale because of shear or nonuniform scaling, report the
ambiguity. With no measured radius, an anisotropic position transform is fine.

Require one nonempty connected tree. Reject duplicate IDs, missing parents,
self-parenting, multiple roots, cycles, unreachable nodes and extra loop edges.
Validate the parent links and the extra edges before export, since an inferred
spanning tree alone can hide loops. Never silently remove branches or join
components. One isolated root is valid.

[Viewer topology inference](https://github.com/MetaCell/neuroglancer/blob/41401e65b08e9dc83e5e3df80fcc12c09247cf67/src/skeleton/topology.ts#L199-L214)
ignores some malformed edges. Check the original precomputed endpoint indices
while preparing the snapshot. Reject self-edges and out-of-range endpoints.
Count repeated pairs, including reversed duplicates, as one undirected edge
because they describe the same connection. Leave rendering behaviour unchanged.

### 3. Resolve attributes and serialize

Build a child index and walk the tree iteratively, depth first, ordering siblings
by ascending original node ID. Assign sequential SWC IDs from 1. The root's
parent is `-1`. Every other parent refers to an earlier row. Keep original IDs
as `bigint` throughout lookup and comparison.

Default to type `0` (unknown). Use the measured radius where available. For a
missing radius or CATMAID's negative unset value, propose `0` µm and document
this convention in a header. A client can supply a different fallback. Validate
the resolved type as a nonnegative safe integer and the final radius as finite
and nonnegative. Reject nonfinite coordinates and malformed resolver results.

The pure writer receives only resolved rows and header text. Follow the
[SWC specification](https://swc-specification.readthedocs.io/en/latest/swc.html)
with seven space-separated values per row, decimal points independent of locale,
no exponent notation and a final newline. Prefix every header line with `# `.
Reject embedded line breaks in caller headers. Record units, the local origin
of the snapshot and any inferred parentage. Include client metadata only when
explicitly supplied. Keep ordinary node descriptions and task data private by
default.

### 4. Deliver the result

Place **Export SWC** beside the selected skeleton's details in
`src/ui/skeleton_tab.ts`. Explain disabled states and recheck availability on
click. Use `saveBlobToFile` with the completed UTF-8 text. The built-in button
uses the defaults. NeuroGlass calls the layer method with options from its own
action and chooses how to deliver the returned string.

On failure, the API throws an error identifying the cause and the offending
node where applicable. The UI displays the message. A resolver exception or
invalid tree must never produce a partial file.

## Approaches considered

| Approach                                                  | Trade-off                                                                                                                 |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Map of resolved attributes per node                       | Simple for dense labels. Each client must implement traversal to support subtree inheritance.                             |
| **Parent-first `resolveNodeAttributes` callback, chosen** | One shared traversal supports sparse labels and independent radius overrides. Metadata must be available synchronously.   |
| Whole-skeleton enrichment callback                        | Allows asynchronous lookups and arbitrary analysis. Adds snapshot lifetime and cancellation concerns to a local download. |

The chosen callback replaces the narrower `resolveNodeType` proposal. Clients
can customize both SWC attribute fields without changing the serializer.

## Acceptance checks

- Export equivalent CATMAID and precomputed trees with a known transform. Check
  positions, radii, parent references, the inferred-parent header and identical
  results for attached and standalone precomputed data.
- Export a pending local addition, move and deletion before confirmation. Cover
  a provisional ID beyond JavaScript's safe integer range, vertex `0n`, a
  preparing split and an unrelated queued edit. Verify zero network requests
  and unchanged viewer state.
- Reproduce the example above. Test absent, partial and zero overrides, missing
  radii, client headers and a thrown resolver. Verify the default export still
  works after an enriched export.
- Verify repeatable output for shuffled nodes with fixed IDs, a deep chain and
  reversed duplicate edges. Reject a forest, a cycle, an extra loop edge,
  a self-edge, an invalid endpoint, invalid numbers and ambiguous radius units
  without starting a download.
- Exercise the Skeleton tab with filters, collapsed branches and a read-only
  layer. Confirm the filename, full row count and actionable failure messages.

## Boundaries

NA-921 covers one local tree per file. Bulk export, server snapshots, automatic
backups, label storage and editing, shader colours, and NeuroGlass task UI stay
outside this change. [NGLANCERSU-17](https://metacell.atlassian.net/browse/NGLANCERSU-17)
also asks for review data. That belongs to the host workflow and does not add
columns to SWC. Module layout, temporary data structures and test fixture
organization are implementation choices.
