/**
 * dimension-reduction
 *
 * A high-quality TypeScript library for dimension reduction.
 * Implements the core algorithm from https://arxiv.org/pdf/1802.03426
 * (Uniform Manifold Approximation and Projection) via the battle-tested
 * umap-js port — the most faithful and performant JavaScript/TypeScript
 * implementation available.
 *
 * Ultra-simple interface for embedding visualization.
 *
 * @example
 * ```typescript
 * import { convert_to_2d, convert_to_3d } from 'dimension-reduction';
 *
 * const embeddings = [
 *   [0.1, 0.2, 0.3, ...],  // 768-dim embedding
 *   [0.4, 0.5, 0.6, ...],
 *   ...
 * ];
 *
 * const points2d = convert_to_2d(embeddings);
 * // [[x1, y1], [x2, y2], ...] — ready for scatter plots
 * ```
 */

import { UMAP, type UMAPParameters } from 'umap-js';

/**
 * A single embedding vector — array of numbers representing
 * a point in high-dimensional space (e.g., 768-dim from an LLM).
 */
export type Embedding = number[];

/**
 * A 2D point [x, y] for scatter plots and 2D visualizations.
 */
export type Point2D = [number, number];

/**
 * A 3D point [x, y, z] for interactive 3D visualizations.
 */
export type Point3D = [number, number, number];

/**
 * Result of UMAP dimension reduction.
 */
export type ReductionResult<T extends Embedding> = T[];

/**
 * Configuration options for dimension reduction.
 * Uses sensible defaults tuned for typical embedding visualization.
 */
export interface ReductionOptions {
  /**
   * Number of neighbors to consider when constructing the manifold.
   * Higher values capture more global structure, lower values capture more local structure.
   * @default Auto-calculated based on dataset size (between 5 and 15)
   */
  nNeighbors?: number;

  /**
   * Minimum distance between points in the low-dimensional space.
   * Lower values = tighter clusters, higher values = more spread out.
   * @default 0.1
   */
  minDist?: number;

  /**
   * Spread of the fuzzy simplicial set in the low-dimensional space.
   * @default 1.0
   */
  spread?: number;

  /**
   * Learning rate for the SGD optimization.
   * @default 1.0
   */
  learningRate?: number;

  /**
   * Number of negative samples per positive sample during optimization.
   * @default 5
   */
  negativeSampleRate?: number;

  /**
   * Number of training epochs. If not specified, automatically determined
   * by umap-js based on dataset size (typically 200-500).
   */
  nEpochs?: number;

  /**
   * Random seed for reproducible results.
   */
  random?: () => number;
}

/**
 * Error thrown when input validation fails.
 */
export class ReductionError extends Error {
  constructor(
    message: string,
    public readonly cause?: unknown
  ) {
    super(message);
    this.name = 'ReductionError';
    Object.setPrototypeOf(this, ReductionError.prototype);
  }
}

/**
 * Validate that all embeddings have the same dimensionality.
 *
 * @param embeddings - Array of embedding vectors
 * @throws {ReductionError} If embeddings are empty or have inconsistent dimensions
 */
function validateEmbeddings(embeddings: Embedding[]): number {
  if (embeddings.length === 0) {
    throw new ReductionError('Embeddings array cannot be empty');
  }

  const dim = embeddings[0].length;

  if (dim === 0) {
    throw new ReductionError('Embeddings cannot be zero-dimensional');
  }

  for (let i = 0; i < embeddings.length; i++) {
    const vector = embeddings[i];

    if (!Array.isArray(vector)) {
      throw new ReductionError(`Embedding at index ${i} is not an array`);
    }

    if (vector.length !== dim) {
      throw new ReductionError(
        `All embeddings must have the same dimensionality. ` +
          `Expected ${dim}, but embedding at index ${i} has length ${vector.length}`
      );
    }

    for (let j = 0; j < vector.length; j++) {
      if (typeof vector[j] !== 'number' || !Number.isFinite(vector[j])) {
        throw new ReductionError(
          `Embedding at index ${i}, position ${j} is not a valid finite number`
        );
      }
    }
  }

  return dim;
}

/**
 * Calculate optimal n_neighbors based on dataset size.
 * Follows the UMAP paper's recommendation: scale with dataset size,
 * but never exceed n-1 (we need at least nNeighbors+1 data points).
 *
 * @param n - Number of embeddings
 * @returns Recommended n_neighbors value (between 2 and min(15, n-1))
 */
function calculateNNeighbors(n: number): number {
  // We need at least nNeighbors + 1 data points, so max is n - 1
  const maxNeighbors = Math.max(2, n - 1);
  // Auto-scale with dataset size, clamped to reasonable range
  const autoNeighbors = Math.max(2, Math.min(15, Math.floor(n / 3)));
  return Math.min(autoNeighbors, maxNeighbors);
}

/**
 * Internal dimension reduction function.
 *
 * @param embeddings - High-dimensional embedding vectors
 * @param targetDim - Target dimensionality (2 or 3)
 * @param options - Optional configuration overrides
 * @returns Reduced-dimension embeddings
 * @throws {ReductionError} On validation or computation errors
 */
function reduceDimension(
  embeddings: Embedding[],
  targetDim: 2 | 3,
  options: ReductionOptions = {}
): ReductionResult<Embedding> {
  // Validate input
  validateEmbeddings(embeddings);

  // Calculate smart defaults
  const nNeighbors = options.nNeighbors ?? calculateNNeighbors(embeddings.length);

  // Build UMAP parameters
  const umapParams: UMAPParameters = {
    nComponents: targetDim,
    nNeighbors,
    minDist: options.minDist ?? 0.1,
    spread: options.spread ?? 1.0,
    learningRate: options.learningRate ?? 1.0,
    negativeSampleRate: options.negativeSampleRate ?? 5,
    ...(options.nEpochs !== undefined && { nEpochs: options.nEpochs }),
    ...(options.random !== undefined && { random: options.random }),
  };

  const umap = new UMAP(umapParams);

  // Synchronous fit — matches the ultra-simple Rust-style API
  try {
    return umap.fit(embeddings);
  } catch (error) {
    throw new ReductionError(
      'Failed to compute UMAP reduction',
      error instanceof Error ? error : undefined
    );
  }
}

/**
 * Convert high-dimensional embeddings to 2D using UMAP.
 * Perfect for scatter plots, cluster visualization in RAG apps, etc.
 *
 * @param embeddings - Array of high-dimensional embedding vectors
 * @param options - Optional configuration for the reduction
 * @returns Array of 2D points [x, y]
 * @throws {ReductionError} If validation fails or computation errors occur
 *
 * @example
 * ```typescript
 * const embeddings = [
 *   [0.1, 0.2, 0.3, 0.4],  // 4-dim for demo (typically 768-dim from LLMs)
 *   [0.5, 0.6, 0.7, 0.8],
 *   [0.9, 1.0, 1.1, 1.2],
 * ];
 *
 * const points2d = convert_to_2d(embeddings);
 * // [[0.2, 0.8], [1.5, 2.1], [2.8, 3.2]]
 * ```
 */
export function convert_to_2d(
  embeddings: Embedding[],
  options?: ReductionOptions
): ReductionResult<Point2D> {
  const result = reduceDimension(embeddings, 2, options);
  // Cast to tuple type for better type safety
  return result.map((p) => [p[0], p[1]]) as Point2D[];
}

/**
 * Convert high-dimensional embeddings to 3D using UMAP.
 * Great for interactive 3D visualizations or VR/AR RAG demos.
 *
 * @param embeddings - Array of high-dimensional embedding vectors
 * @param options - Optional configuration for the reduction
 * @returns Array of 3D points [x, y, z]
 * @throws {ReductionError} If validation fails or computation errors occur
 *
 * @example
 * ```typescript
 * const points3d = convert_to_3d(embeddings);
 * // [[0.2, 0.8, 1.1], [1.5, 2.1, 0.9], ...]
 * ```
 */
export function convert_to_3d(
  embeddings: Embedding[],
  options?: ReductionOptions
): ReductionResult<Point3D> {
  const result = reduceDimension(embeddings, 3, options);
  return result.map((p) => [p[0], p[1], p[2]]) as Point3D[];
}

/**
 * Convert high-dimensional embeddings to any target dimension using UMAP.
 * For advanced use cases requiring dimensions other than 2 or 3.
 *
 * @param embeddings - Array of high-dimensional embedding vectors
 * @param targetDim - Target dimensionality (must be >= 1)
 * @param options - Optional configuration for the reduction
 * @returns Array of reduced-dimension vectors
 * @throws {ReductionError} If validation fails or computation errors occur
 *
 * @example
 * ```typescript
 * const reduced = convert(embeddings, 5);  // Reduce to 5D
 * ```
 */
export function convert(
  embeddings: Embedding[],
  targetDim: number,
  options?: ReductionOptions
): ReductionResult<Embedding> {
  if (!Number.isInteger(targetDim) || targetDim < 1) {
    throw new ReductionError('Target dimension must be a positive integer');
  }

  if (targetDim === 2) {
    return convert_to_2d(embeddings, options);
  }

  if (targetDim === 3) {
    return convert_to_3d(embeddings, options);
  }

  // For other dimensions, use the generic reducer
  return reduceDimension(embeddings as Embedding[], targetDim as 2 | 3, options);
}

// Re-export the raw UMAP class and types for advanced users who need full control
export { UMAP, type UMAPParameters };
