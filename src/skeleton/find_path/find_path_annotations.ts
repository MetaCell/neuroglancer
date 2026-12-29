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
 * @file Shows the Find Path endpoints and path as local annotations, and reports
 * which of them the user deleted.
 */

import {
  type Annotation,
  type AnnotationReference,
  AnnotationType,
  type LocalAnnotationSource,
  type Point,
  type PolyLine,
} from "#src/annotation/index.js";
import type { SpatialSkeletonFindPathEndpoint } from "#src/skeleton/find_path/find_path.js";
import type { SkeletonNavigationTarget } from "#src/skeleton/navigation.js";
import { RefCounted } from "#src/util/disposable.js";

export const SPATIAL_SKELETON_FIND_PATH_ASSOCIATED_SEGMENTS_RELATIONSHIP =
  "associated segments";

export const SPATIAL_SKELETON_FIND_PATH_SOURCE_DESCRIPTION =
  "find path first node";
export const SPATIAL_SKELETON_FIND_PATH_TARGET_DESCRIPTION =
  "find path second node";
export const SPATIAL_SKELETON_FIND_PATH_PATH_DESCRIPTION = "find path";

interface ShownEndpoint {
  readonly endpoint: SpatialSkeletonFindPathEndpoint;
  readonly annotationReference: AnnotationReference;
}

interface ShownPath {
  readonly path: readonly SkeletonNavigationTarget[];
  readonly annotationReference: AnnotationReference;
}

export interface SpatialSkeletonFindPathAnnotationsOptions {
  readonly annotationSource: LocalAnnotationSource;
  readonly onSourceDeleted: () => void;
  readonly onTargetDeleted: () => void;
  readonly onPathDeleted: () => void;
}

export class SpatialSkeletonFindPathAnnotations extends RefCounted {
  private shownSource: ShownEndpoint | undefined;
  private shownTarget: ShownEndpoint | undefined;
  private shownPath: ShownPath | undefined;
  private deletingOwnAnnotation = false;

  constructor(
    private readonly options: SpatialSkeletonFindPathAnnotationsOptions,
  ) {
    super();
    this.registerDisposer(
      options.annotationSource.childDeleted.add((annotationId) => {
        this.handleAnnotationDeleted(annotationId);
      }),
    );
  }

  get sourceAnnotation(): Annotation | undefined {
    return this.shownSource?.annotationReference.value ?? undefined;
  }

  get targetAnnotation(): Annotation | undefined {
    return this.shownTarget?.annotationReference.value ?? undefined;
  }

  show(
    source: SpatialSkeletonFindPathEndpoint | undefined,
    target: SpatialSkeletonFindPathEndpoint | undefined,
    path: readonly SkeletonNavigationTarget[] | undefined,
  ) {
    this.shownSource = this.showEndpoint(
      this.shownSource,
      source,
      SPATIAL_SKELETON_FIND_PATH_SOURCE_DESCRIPTION,
    );
    this.shownTarget = this.showEndpoint(
      this.shownTarget,
      target,
      SPATIAL_SKELETON_FIND_PATH_TARGET_DESCRIPTION,
    );
    this.showPath(path, source?.segmentId);
  }

  private deleteAnnotation(reference: AnnotationReference) {
    this.deletingOwnAnnotation = true;
    try {
      this.options.annotationSource.delete(reference);
    } finally {
      this.deletingOwnAnnotation = false;
    }
    reference.dispose();
  }

  private showEndpoint(
    shown: ShownEndpoint | undefined,
    endpoint: SpatialSkeletonFindPathEndpoint | undefined,
    description: string,
  ): ShownEndpoint | undefined {
    if (shown?.endpoint === endpoint) return shown;
    if (shown !== undefined) {
      this.deleteAnnotation(shown.annotationReference);
    }
    if (endpoint === undefined) return undefined;

    const annotation: Point = {
      id: "",
      point: endpoint.position,
      type: AnnotationType.POINT,
      properties: [],
      relatedSegments: [BigUint64Array.of(endpoint.segmentId)],
      description,
    };
    return {
      endpoint,
      annotationReference: this.options.annotationSource.add(annotation),
    };
  }

  private showPath(
    path: readonly SkeletonNavigationTarget[] | undefined,
    segmentId: bigint | undefined,
  ) {
    if (this.shownPath?.path === path) return;
    if (this.shownPath !== undefined) {
      this.deleteAnnotation(this.shownPath.annotationReference);
      this.shownPath = undefined;
    }
    if (path === undefined || path.length < 2 || segmentId === undefined) {
      return;
    }

    const annotation: PolyLine = {
      id: "",
      type: AnnotationType.POLYLINE,
      points: path.map((node) => new Float32Array(node.position)),
      properties: [],
      relatedSegments: [BigUint64Array.of(segmentId)],
      description: SPATIAL_SKELETON_FIND_PATH_PATH_DESCRIPTION,
    };
    this.shownPath = {
      path,
      annotationReference: this.options.annotationSource.add(annotation),
    };
  }

  private handleAnnotationDeleted(annotationId: string) {
    if (this.deletingOwnAnnotation) return;
    const { options } = this;
    if (this.shownSource?.annotationReference.id === annotationId) {
      this.shownSource.annotationReference.dispose();
      this.shownSource = undefined;
      options.onSourceDeleted();
    } else if (this.shownTarget?.annotationReference.id === annotationId) {
      this.shownTarget.annotationReference.dispose();
      this.shownTarget = undefined;
      options.onTargetDeleted();
    } else if (this.shownPath?.annotationReference.id === annotationId) {
      this.shownPath.annotationReference.dispose();
      this.shownPath = undefined;
      options.onPathDeleted();
    }
  }

  disposed() {
    this.shownSource?.annotationReference.dispose();
    this.shownTarget?.annotationReference.dispose();
    this.shownPath?.annotationReference.dispose();
    this.shownSource = undefined;
    this.shownTarget = undefined;
    this.shownPath = undefined;
    super.disposed();
  }
}
