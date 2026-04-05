# Contributing

Thank you for your interest in contributing to dimension-reduction!

## Development Setup

```bash
# Clone the repository
git clone git@github.com:richardanaya/dimension-reduction.git
cd dimension-reduction

# Install dependencies
npm install

# Run tests
npm test

# Build the library
npm run build

# Run type checking
npm run typecheck

# Format code
npm run format
```

## Scripts

- `npm run build` — Build the library for production
- `npm run dev` — Build in watch mode for development
- `npm test` — Run the test suite
- `npm run test:watch` — Run tests in watch mode
- `npm run test:coverage` — Run tests with coverage report
- `npm run typecheck` — Run TypeScript type checking
- `npm run format` — Format all files with Prettier
- `npm run format:check` — Check formatting without modifying files

## Code Style

- **Prettier** — Code formatting is enforced via Prettier
- **TypeScript** — Strict mode enabled; all code must be type-safe
- **Tests** — All functionality must have corresponding tests

## Pull Request Process

1. Ensure tests pass: `npm test`
2. Ensure formatting is correct: `npm run format:check`
3. Update documentation if needed (README, CHANGELOG)
4. Submit your PR with a clear description of changes

## Reporting Issues

When reporting issues, please include:

- Node.js version
- TypeScript version
- Minimal reproduction code
- Expected vs actual behavior
