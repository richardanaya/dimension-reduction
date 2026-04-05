import { defineConfig } from 'tsup';

export default defineConfig({
  entry: ['src/index.ts'],
  format: ['cjs', 'esm'],
  dts: true,
  splitting: false,
  sourcemap: true,
  clean: true,
  minify: false,
  target: 'node18',
  outDir: 'dist',
  // Generate separate type files for each format
  outExtension({ format }) {
    return {
      dts: format === 'esm' ? '.d.mts' : '.d.ts',
    };
  },
});
