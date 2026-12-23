import { expect, it } from "vitest";
import { serializeSwc } from "#src/skeleton/swc/serialize.js";

it("writes one comment per header and seven decimal fields per row", () => {
  expect(serializeSwc([[1, 0, 1e-7, -0, -2, 0, -1]], ["Task 42"])).toBe(
    "# Task 42\n1 0 0.0000001 0 -2 0 -1\n",
  );
});

it.each([
  "\n",
  "\r",
  "\v",
  "\f",
  "\u001c",
  "\u001d",
  "\u001e",
  "\u0085",
  "\u2028",
  "\u2029",
])("rejects a header containing line separator %j", (separator) => {
  expect(() => serializeSwc([], [`Study${separator}1 2 3 4 5 6 -1`])).toThrow(
    /header/i,
  );
});

it("rejects invalid numbers", () => {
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
