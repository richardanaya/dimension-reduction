import { describe, it, expect, vi } from 'vitest';
import {
  convert,
  convert_to_2d,
  convert_to_3d,
  convert_to_2d as convertTo2D, // alias for JS-style usage
  convert_to_3d as convertTo3D, // alias for JS-style usage
  ReductionError,
  type Embedding,
  type Point2D,
  type Point3D,
} from './index';

describe('convert_to_2d', () => {
  it('should reduce simple 4D embeddings to 2D', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2, 0.3, 0.4],
      [0.5, 0.6, 0.7, 0.8],
      [0.9, 1.0, 1.1, 1.2],
      [1.3, 1.4, 1.5, 1.6],
      [1.7, 1.8, 1.9, 2.0],
      [2.1, 2.2, 2.3, 2.4],
    ];

    const result = convert_to_2d(embeddings);

    expect(result).toHaveLength(6);
    result.forEach((point) => {
      expect(point).toHaveLength(2);
      expect(typeof point[0]).toBe('number');
      expect(typeof point[1]).toBe('number');
      expect(Number.isFinite(point[0])).toBe(true);
      expect(Number.isFinite(point[1])).toBe(true);
    });
  });

  it('should handle larger datasets', () => {
    // Generate 20 random 10D embeddings
    const embeddings: Embedding[] = Array.from({ length: 20 }, () =>
      Array.from({ length: 10 }, () => Math.random())
    );

    const result = convert_to_2d(embeddings);

    expect(result).toHaveLength(20);
    result.forEach((point) => {
      expect(point).toHaveLength(2);
    });
  });

  it('should accept custom options', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2, 0.3],
      [0.4, 0.5, 0.6],
      [0.7, 0.8, 0.9],
      [1.0, 1.1, 1.2],
      [1.3, 1.4, 1.5],
    ];

    const result = convert_to_2d(embeddings, {
      nNeighbors: 3,
      minDist: 0.05,
      spread: 0.5,
    });

    expect(result).toHaveLength(5);
    expect(result[0]).toHaveLength(2);
  });

  it('should throw on empty embeddings', () => {
    expect(() => convert_to_2d([])).toThrow(ReductionError);
    expect(() => convert_to_2d([])).toThrow('Embeddings array cannot be empty');
  });

  it('should throw on mismatched dimensions', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2, 0.3],
      [0.4, 0.5], // wrong dimension
      [0.7, 0.8, 0.9],
    ];

    expect(() => convert_to_2d(embeddings)).toThrow(ReductionError);
    expect(() => convert_to_2d(embeddings)).toThrow(
      'All embeddings must have the same dimensionality'
    );
  });

  it('should throw on zero-dimensional embeddings', () => {
    const embeddings: Embedding[] = [[], []];

    expect(() => convert_to_2d(embeddings)).toThrow(ReductionError);
    expect(() => convert_to_2d(embeddings)).toThrow('Embeddings cannot be zero-dimensional');
  });

  it('should throw on non-array embedding', () => {
    const embeddings = [[0.1, 0.2], null, [0.3, 0.4]] as unknown as Embedding[];

    expect(() => convert_to_2d(embeddings)).toThrow(ReductionError);
  });

  it('should throw on NaN or infinite values', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2, 0.3],
      [0.4, NaN, 0.6], // NaN value
      [0.7, 0.8, 0.9],
    ];

    expect(() => convert_to_2d(embeddings)).toThrow(ReductionError);
    expect(() => convert_to_2d(embeddings)).toThrow('is not a valid finite number');
  });

  it('should throw on infinite values', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2, 0.3],
      [0.4, Infinity, 0.6], // Infinity value
      [0.7, 0.8, 0.9],
    ];

    expect(() => convert_to_2d(embeddings)).toThrow(ReductionError);
  });
});

describe('convert_to_3d', () => {
  it('should reduce simple 4D embeddings to 3D', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2, 0.3, 0.4],
      [0.5, 0.6, 0.7, 0.8],
      [0.9, 1.0, 1.1, 1.2],
      [1.3, 1.4, 1.5, 1.6],
      [1.7, 1.8, 1.9, 2.0],
      [2.1, 2.2, 2.3, 2.4],
    ];

    const result = convert_to_3d(embeddings);

    expect(result).toHaveLength(6);
    result.forEach((point) => {
      expect(point).toHaveLength(3);
      expect(typeof point[0]).toBe('number');
      expect(typeof point[1]).toBe('number');
      expect(typeof point[2]).toBe('number');
      expect(Number.isFinite(point[0])).toBe(true);
      expect(Number.isFinite(point[1])).toBe(true);
      expect(Number.isFinite(point[2])).toBe(true);
    });
  });

  it('should handle larger datasets', () => {
    const embeddings: Embedding[] = Array.from({ length: 15 }, () =>
      Array.from({ length: 8 }, () => Math.random())
    );

    const result = convert_to_3d(embeddings);

    expect(result).toHaveLength(15);
    result.forEach((point) => {
      expect(point).toHaveLength(3);
    });
  });

  it('should throw on empty embeddings', () => {
    expect(() => convert_to_3d([])).toThrow(ReductionError);
  });

  it('should throw on mismatched dimensions', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2, 0.3, 0.4],
      [0.5, 0.6, 0.7], // wrong dimension
    ];

    expect(() => convert_to_3d(embeddings)).toThrow(ReductionError);
  });
});

describe('convert (generic)', () => {
  it('should reduce to 2D when targetDim is 2', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2, 0.3],
      [0.4, 0.5, 0.6],
      [0.7, 0.8, 0.9],
      [1.0, 1.1, 1.2],
      [1.3, 1.4, 1.5],
      [1.6, 1.7, 1.8],
    ];

    const result = convert(embeddings, 2);

    expect(result).toHaveLength(6);
    result.forEach((point) => {
      expect(point).toHaveLength(2);
    });
  });

  it('should reduce to 3D when targetDim is 3', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2, 0.3],
      [0.4, 0.5, 0.6],
      [0.7, 0.8, 0.9],
      [1.0, 1.1, 1.2],
      [1.3, 1.4, 1.5],
      [1.6, 1.7, 1.8],
    ];

    const result = convert(embeddings, 3);

    expect(result).toHaveLength(6);
    result.forEach((point) => {
      expect(point).toHaveLength(3);
    });
  });

  it('should reduce to 5D when targetDim is 5', () => {
    const embeddings: Embedding[] = Array.from({ length: 10 }, () =>
      Array.from({ length: 20 }, () => Math.random())
    );

    const result = convert(embeddings, 5);

    expect(result).toHaveLength(10);
    result.forEach((point) => {
      expect(point).toHaveLength(5);
    });
  });

  it('should throw on invalid targetDim (0)', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2],
      [0.3, 0.4],
    ];

    expect(() => convert(embeddings, 0)).toThrow(ReductionError);
    expect(() => convert(embeddings, 0)).toThrow('Target dimension must be a positive integer');
  });

  it('should throw on invalid targetDim (negative)', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2],
      [0.3, 0.4],
    ];

    expect(() => convert(embeddings, -1)).toThrow(ReductionError);
  });

  it('should throw on invalid targetDim (decimal)', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2],
      [0.3, 0.4],
    ];

    expect(() => convert(embeddings, 2.5)).toThrow(ReductionError);
  });

  it('should accept custom options', () => {
    const embeddings: Embedding[] = Array.from({ length: 10 }, () =>
      Array.from({ length: 10 }, () => Math.random())
    );

    const result = convert(embeddings, 4, {
      nNeighbors: 5,
      minDist: 0.2,
      learningRate: 0.5,
    });

    expect(result).toHaveLength(10);
    result.forEach((point) => {
      expect(point).toHaveLength(4);
    });
  });
});

describe('ReductionError', () => {
  it('should be an instance of Error', () => {
    const error = new ReductionError('Test error');
    expect(error).toBeInstanceOf(Error);
    expect(error).toBeInstanceOf(ReductionError);
  });

  it('should have correct name', () => {
    const error = new ReductionError('Test error');
    expect(error.name).toBe('ReductionError');
  });

  it('should preserve message', () => {
    const error = new ReductionError('Test error message');
    expect(error.message).toBe('Test error message');
  });

  it('should accept a cause', () => {
    const cause = new Error('Original error');
    const error = new ReductionError('Wrapped error', cause);
    expect(error.cause).toBe(cause);
  });
});

describe('reproducibility with random seed', () => {
  it('should produce same results with same random seed', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2, 0.3, 0.4],
      [0.5, 0.6, 0.7, 0.8],
      [0.9, 1.0, 1.1, 1.2],
      [1.3, 1.4, 1.5, 1.6],
      [1.7, 1.8, 1.9, 2.0],
      [2.1, 2.2, 2.3, 2.4],
    ];

    // Create seeded random generator
    let seed = 42;
    const seededRandom = () => {
      seed = (seed * 9301 + 49297) % 233280;
      return seed / 233280;
    };

    const result1 = convert_to_2d(embeddings, { random: seededRandom });

    // Reset seed and try again
    seed = 42;
    const result2 = convert_to_2d(embeddings, { random: seededRandom });

    // Results should be identical with same seed
    expect(result1).toEqual(result2);
  });
});

describe('JS-style API aliases', () => {
  it('should export camelCase aliases', () => {
    const embeddings: Embedding[] = [
      [0.1, 0.2, 0.3],
      [0.4, 0.5, 0.6],
      [0.7, 0.8, 0.9],
      [1.0, 1.1, 1.2],
      [1.3, 1.4, 1.5],
      [1.6, 1.7, 1.8],
    ];

    const result2D = convertTo2D(embeddings);
    const result3D = convertTo3D(embeddings);

    expect(result2D[0]).toHaveLength(2);
    expect(result3D[0]).toHaveLength(3);
  });
});

describe('TypeScript types', () => {
  it('should work with Embedding type', () => {
    const embedding: Embedding = [0.1, 0.2, 0.3, 0.4];
    expect(embedding).toHaveLength(4);
  });

  it('should work with Point2D type', () => {
    const point: Point2D = [1.0, 2.0];
    expect(point[0]).toBe(1.0);
    expect(point[1]).toBe(2.0);
  });

  it('should work with Point3D type', () => {
    const point: Point3D = [1.0, 2.0, 3.0];
    expect(point[0]).toBe(1.0);
    expect(point[1]).toBe(2.0);
    expect(point[2]).toBe(3.0);
  });
});
