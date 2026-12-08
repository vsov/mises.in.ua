#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

output=${1:-$(mktemp -d)}
mkdir -p "$output"
output=$(cd "$output" && pwd)
if [ -n "$(ls -A "$output")" ]; then
  printf 'Use an empty build directory: %s\n' "$output" >&2
  exit 1
fi
printf 'Build directory: %s\n' "$output"

hugo --environment production --destination "$output"
npx --yes pagefind@1.6.0 --site "$output" --glob 'article/**/index.html' --output-subdir pagefind/staging

node --input-type=module - "$output" <<'JS'
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, readdirSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const root = join(process.argv[2], "pagefind");
const staging = join(root, "staging");
const entry = JSON.parse(readFileSync(join(staging, "pagefind-entry.json"), "utf8"));
if (!Object.values(entry.languages).some(lang => lang.page_count > 0)) {
  throw new Error("Pagefind produced an empty index");
}
const hash = createHash("sha256");
for (const file of readdirSync(staging, { recursive: true, withFileTypes: true })
  .filter(file => file.isFile()).map(file => join(file.parentPath, file.name)).sort()) {
  hash.update(file.slice(staging.length));
  hash.update(createHash("sha256").update(readFileSync(file)).digest());
}
const release = hash.digest("hex");
mkdirSync(join(root, "releases"));
renameSync(staging, join(root, "releases", release));
writeFileSync(join(root, "index.json"), JSON.stringify({ release }) + "\n");
JS
