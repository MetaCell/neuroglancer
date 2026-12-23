import { expect, it } from "vitest";
import { serializeSwc } from "#src/skeleton/swc/serialize.js";

it("writes one comment per header and seven decimal fields per row", () => {
  expect(serializeSwc([[1, 0, 1e-7, -0, -2, 0, -1]], ["Task 42"])).toBe(
    "# Task 42\n1 0 0.0000001 0 -2 0 -1\n",
  );
});

it("rejects injected data and invalid numbers", () => {
  expect(() => serializeSwc([], ["ok\n1 2 3"])).toThrow(/header/i);
  expect(() => serializeSwc([], ["ok\r1 2 3"])).toThrow(/header/i);
  expect(() => serializeSwc([[1, 0, Infinity, 0, 0, 0, -1]], [])).toThrow(
    /finite/i,
  );
  expect(() => serializeSwc([[1, 0, -Infinity, 0, 0, 0, -1]], [])).toThrow(
    /finite/i,
  );
  expect(() => serializeSwc([[1, 0, NaN, 0, 0, 0, -1]], [])).toThrow(/finite/i);
});

it("expands positive and negative exponents without losing precision", () => {
  expect(
    serializeSwc([[1, 0, 1.2345678901234568e21, -2.54e-9, 0, 5e-8, -1]], []),
  ).toBe("1 0 1234567890123456800000 -0.00000000254 0 0.00000005 -1\n");
});
