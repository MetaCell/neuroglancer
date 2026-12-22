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

import { CodecKind } from "#src/datasource/zarr/codec/index.js";
import { registerCodec } from "#src/datasource/zarr/codec/resolve.js";
import {
  verifyObject,
  verifyObjectProperty,
  verifyPositiveInt,
} from "#src/util/json.js";

// `tiff_strips` decodes a chunk that references the strip data of a TIFF
// file. A chunk whose length equals the decoded size holds uncompressed
// strips; any other chunk holds LZW strips (see lzw.ts), so one array can
// point at files that were written with and without compression.
export interface Configuration {
  stripSize: number;
  decodedSize: number;
}

registerCodec({
  name: "tiff_strips",
  kind: CodecKind.bytesToBytes,
  resolve(
    configuration: unknown,
    decodedSize: number | undefined,
  ): { configuration: Configuration } {
    verifyObject(configuration);
    const stripSize = verifyObjectProperty(
      configuration,
      "strip_size",
      verifyPositiveInt,
    );
    if (decodedSize === undefined) {
      throw new Error("tiff_strips requires a fixed decoded chunk size");
    }
    return { configuration: { stripSize, decodedSize } };
  },
});
