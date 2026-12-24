import { runInNewContext } from "node:vm";
import { expect, it, vi } from "vitest";
import {
  exportSwc,
  type SwcExportOptions,
  type SwcSample,
  type SwcSnapshot,
} from "#src/skeleton/swc/export.js";
import type { XYZ } from "#src/skeleton/swc/serialize.js";

function rows(text: string): number[][] {
  return text
    .split("\n")
    .filter((line) => line && !line.startsWith("#"))
    .map((line) => line.split(" ").map(Number));
}

function sample(
  nodeId: bigint,
  parentNodeId?: bigint,
  xyz: XYZ = [0, 0, 0],
): SwcSample {
  return {
    node: {
      nodeId,
      parentNodeId,
      segmentId: 10n,
      position: new Float32Array(xyz.map((x) => x * 1000)),
      attributes: { radius: new Float32Array([250]) },
      description: "Private node description",
    },
    xyz,
    radiusMicrometers: 0.25,
  };
}

function snapshot(samples: readonly SwcSample[]): SwcSnapshot {
  return { samples, loopEdges: [], parentsInferred: false };
}

const orderedTree = snapshot([
  sample(10n),
  sample(20n, 10n, [1, 0, 0]),
  sample(30n, 20n, [2, 0, 0]),
  sample(40n, 20n, [1, 1, 0]),
  sample(50n, 40n, [1, 2, 0]),
  sample(60n, 20n, [1, 0, 1]),
]);
const tree = snapshot(
  [5, 3, 0, 4, 2, 1].map((index) => orderedTree.samples[index]),
);

const labels = new Map<bigint, number>([
  [20n, 2],
  [40n, 3],
  [50n, 0],
]);
const radii = new Map<bigint, number>([[20n, 0.6]]);
const untrackedOptions = {
  headers: ["Study Allen", "Task 42"],
  resolveNodeAttributes({ node, defaults, parent }) {
    return {
      type: labels.get(node.nodeId) ?? parent?.type ?? defaults.type,
      radiusMicrometers: radii.get(node.nodeId) ?? defaults.radiusMicrometers,
    };
  },
} satisfies SwcExportOptions;

it("resolves attributes along each parent chain", () => {
  const visited: bigint[] = [];
  const options: SwcExportOptions = {
    ...untrackedOptions,
    resolveNodeAttributes(context) {
      visited.push(context.node.nodeId);
      return untrackedOptions.resolveNodeAttributes(context);
    },
  };
  const text = exportSwc(tree, options);
  expect(text).toBe(exportSwc(orderedTree, untrackedOptions));
  expect(visited).toEqual([10n, 20n, 30n, 40n, 50n, 60n]);
  expect(rows(text)).toEqual([
    [1, 0, 0, 0, 0, 0.25, -1],
    [2, 2, 1, 0, 0, 0.6, 1],
    [3, 2, 2, 0, 0, 0.25, 2],
    [4, 3, 1, 1, 0, 0.25, 2],
    [5, 0, 1, 2, 0, 0.25, 4],
    [6, 2, 1, 0, 1, 0.25, 2],
  ]);
  expect(text).toContain("# Task 42\n");
  expect(rows(exportSwc(tree))[1]).toEqual([2, 0, 1, 0, 0, 0.25, 1]);
});

it("preserves zero, uses the current node's omitted fields and accepts a lone root", () => {
  const single = snapshot([{ ...sample(0n), radiusMicrometers: undefined }]);
  expect(
    rows(exportSwc(single, { resolveNodeAttributes: () => ({ type: 0 }) })),
  ).toEqual([[1, 0, 0, 0, 0, 0, -1]]);
  expect(exportSwc(single)).toContain("# Missing radius: 0 um\n");
  expect(
    rows(
      exportSwc(tree, {
        resolveNodeAttributes: ({ node }) =>
          node.nodeId === 10n
            ? { type: 2, radiusMicrometers: 0 }
            : { type: undefined },
      }),
    ).slice(0, 2),
  ).toEqual([
    [1, 2, 0, 0, 0, 0, -1],
    [2, 0, 1, 0, 0, 0.25, 1],
  ]);
});

it("writes local provenance and caller headers without private descriptions or IDs", () => {
  const text = exportSwc({ ...tree, parentsInferred: true }, untrackedOptions);
  expect(text.split("\n").filter((line) => line.startsWith("#"))).toEqual([
    "# Local skeleton snapshot",
    "# Units: um",
    "# Parents inferred",
    "# Study Allen",
    "# Task 42",
  ]);
  expect(exportSwc(tree)).not.toContain("# Parents inferred");
  expect(exportSwc(tree)).not.toContain("# Missing radius:");
});

it("handles deep trees and preserves distinct bigint IDs", () => {
  const chain = snapshot(
    Array.from({ length: 50_000 }, (_, i) =>
      sample(BigInt(i), i === 0 ? undefined : BigInt(i - 1)),
    ),
  );
  expect(rows(exportSwc(chain))).toHaveLength(50_000);

  const largeIdVisits: bigint[] = [];
  exportSwc(
    snapshot([sample(2n ** 63n + 1n, 0n), sample(2n ** 63n, 0n), sample(0n)]),
    {
      resolveNodeAttributes: ({ node }) => {
        largeIdVisits.push(node.nodeId);
        return undefined;
      },
    },
  );
  expect(largeIdVisits).toEqual([0n, 2n ** 63n, 2n ** 63n + 1n]);
});

it.each([
  ["empty", snapshot([])],
  ["duplicate", snapshot([sample(0n), sample(0n, 0n)])],
  ["orphaned", snapshot([sample(0n), sample(1n, 2n)])],
  ["self-parented", snapshot([sample(0n), sample(1n, 1n)])],
  ["cyclic", snapshot([sample(0n, 1n), sample(1n, 0n)])],
  [
    "disconnected cycle",
    snapshot([sample(0n), sample(1n, 2n), sample(2n, 1n)]),
  ],
  ["multiple roots", snapshot([sample(0n), sample(1n)])],
  [
    "looped",
    {
      ...tree,
      loopEdges: [{ firstNodeId: 10n, secondNodeId: 30n }],
    },
  ],
] as const)("rejects %s trees before resolving any nodes", (_, invalidTree) => {
  const spy = vi.fn();
  expect(() =>
    exportSwc(invalidTree, { resolveNodeAttributes: spy }),
  ).toThrow();
  expect(spy).not.toHaveBeenCalled();
});

it.each([
  { xyz: [0, NaN, 0] },
  { xyz: [0, 0, Infinity] },
  { xyz: [0, 0] },
  { xyz: [0, 0, 0, 0] },
  { radiusMicrometers: -1 },
  { radiusMicrometers: NaN },
  { radiusMicrometers: Infinity },
])("rejects malformed geometry %o before invoking the resolver", (fields) => {
  const invalid = { ...sample(20n, 10n), ...fields } as SwcSample;
  const spy = vi.fn();
  expect(() =>
    exportSwc(snapshot([sample(10n), invalid]), { resolveNodeAttributes: spy }),
  ).toThrow(/20/);
  expect(spy).not.toHaveBeenCalled();
});

it.each(
  [
    { type: -1 },
    { type: 1.5 },
    { type: Number.MAX_SAFE_INTEGER + 1 },
    { type: null },
    { type: "2" },
    { type: NaN },
    { radiusMicrometers: -1 },
    { radiusMicrometers: NaN },
    { radiusMicrometers: Infinity },
    { radiusMicrometers: null },
    { radiusMicrometers: "0.5" },
    null,
    false,
    [],
    new Map(),
    new Date(0),
    Promise.resolve({ type: 2 }),
    // oxlint-disable-next-line unicorn/no-thenable -- Exercise rejection of thenables.
    { then() {} },
  ].map((result) => ({ result })),
)("rejects invalid overrides %o with node context", ({ result }) => {
  const badOptions = {
    resolveNodeAttributes: () => result,
  } as SwcExportOptions;
  expect(() => exportSwc(tree, badOptions)).toThrow(/10/);
});

it("rejects asynchronous callback failures with node context", () => {
  const badOptions = {
    resolveNodeAttributes: async () => {
      throw new Error("Asynchronous failure");
    },
  } as unknown as SwcExportOptions;
  expect(() => exportSwc(tree, badOptions)).toThrow(/10/);
});

it("handles rejected promises from another realm while reporting the node", async () => {
  const resolveNodeAttributes = runInNewContext(
    "async () => { throw new Error('foreign promise rejected'); }",
  );
  expect(() => exportSwc(tree, { resolveNodeAttributes })).toThrow(/node 10/);
  // Give Vitest a turn to detect an unhandled rejection.
  await new Promise((resolve) => setTimeout(resolve, 0));
});

it("a resolver that throws on the third node leaves future exports unchanged", () => {
  const before = snapshot(
    tree.samples.map(({ node, xyz }) =>
      sample(node.nodeId, node.parentNodeId, [...xyz]),
    ),
  );
  const plainBefore = exportSwc(tree);
  const failure = new Error("Cannot resolve task metadata");
  const throwsOnThird: SwcExportOptions = {
    resolveNodeAttributes({ node, defaults, parent }) {
      expect(Object.isFrozen(node)).toBe(true);
      expect(Object.isFrozen(node.position)).toBe(true);
      expect(Object.isFrozen(node.attributes)).toBe(true);
      expect(Object.isFrozen(node.attributes!.radius)).toBe(true);
      expect(Object.isFrozen(defaults)).toBe(true);
      if (parent) expect(Object.isFrozen(parent)).toBe(true);
      expect(() => {
        (node.position as number[])[0] = 123;
      }).toThrow();
      expect(() => {
        (node.attributes!.radius as number[])[0] = 456;
      }).toThrow();
      if (node.nodeId === 30n) throw failure;
      return { type: 2 };
    },
  };
  expect(() => exportSwc(tree, throwsOnThird)).toThrow(/30/);
  expect(() => exportSwc(tree, throwsOnThird)).toThrow(
    /Cannot resolve task metadata/,
  );
  try {
    exportSwc(tree, throwsOnThird);
  } catch (error) {
    expect((error as Error).cause).toBe(failure);
  }
  expect(tree).toEqual(before);
  expect(exportSwc(tree)).toBe(plainBefore);
});

it("captures remaining rows, callback nodes and headers before caller code runs", () => {
  const first = sample(10n);
  const secondPosition: [number, number, number] = [1, 0, 0];
  const child = sample(20n, 10n, secondPosition);
  const sourceLabels = ["axon"];
  const second = { ...child, node: { ...child.node, labels: sourceLabels } };
  const headers = ["Task 42"];
  const text = exportSwc(snapshot([first, second]), {
    headers,
    resolveNodeAttributes({ node }) {
      if (node.nodeId === 10n) {
        headers[0] = "Changed";
        sourceLabels[0] = "soma";
        (second.node.position as Float32Array)[0] = 2000;
        secondPosition[0] = 2;
        (second.node.attributes!.radius as Float32Array)[0] = 500;
      } else {
        expect(node.labels).toEqual(["axon"]);
        expect(Object.isFrozen(node.labels)).toBe(true);
        expect(node.position[0]).toBe(1000);
        expect(node.attributes!.radius[0]).toBe(250);
      }
      return undefined;
    },
  });
  expect(text).toContain("# Task 42\n");
  expect(rows(text)[1]).toEqual([2, 0, 1, 0, 0, 0.25, 1]);
});
