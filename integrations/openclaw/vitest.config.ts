import { existsSync, readFileSync, realpathSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { defineConfig } from "vitest/config";

const configuredRoot = process.env.OPENCLAW_ROOT?.trim();
if (!configuredRoot) {
  throw new Error("OPENCLAW_ROOT must point to the OpenClaw package or source checkout");
}

const openClawRoot = realpathSync(configuredRoot);
const packageJsonPath = resolve(openClawRoot, "package.json");
const packageJson = JSON.parse(readFileSync(packageJsonPath, "utf8")) as { name?: string };
if (packageJson.name !== "openclaw") {
  throw new Error("OPENCLAW_ROOT does not contain the OpenClaw package");
}

async function hostAliases() {
  const dist = resolve(openClawRoot, "dist/plugin-sdk");
  if (existsSync(resolve(dist, "websocket-runtime.js"))) {
    // Test the same runtime modules loaded by a packaged Gateway.
    return [{ find: /^openclaw\/plugin-sdk\/([\w-]+)$/, replacement: `${dist}/$1.js` }];
  }
  const sharedConfigUrl = pathToFileURL(
    resolve(openClawRoot, "test/vitest/vitest.shared.config.ts"),
  ).href;
  const { sharedVitestConfig } = await import(sharedConfigUrl);
  return sharedVitestConfig.resolve?.alias ?? [];
}

export default defineConfig({
  resolve: {
    alias: await hostAliases(),
  },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
    testTimeout: 10_000,
  },
});
