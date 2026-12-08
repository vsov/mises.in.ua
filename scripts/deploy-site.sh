#!/bin/sh
set -eu

build=${1:?Usage: sh scripts/deploy-site.sh BUILD_DIRECTORY}
target=mises@prx:html
transport='ssh -o BatchMode=yes -o ConnectTimeout=10'
for file in index.html search/index.html sitemap.xml pagefind/index.json \
  resources/PlanBiosebook.pdf resources/PlanBa5ebook.pdf resources/plan-b-a5.pdf resources/plan-b.epub
do
  test -s "$build/$file"
done
release=$(node --input-type=module - "$build/pagefind/index.json" <<'JS'
import { readFileSync } from "node:fs";
const { release } = JSON.parse(readFileSync(process.argv[2], "utf8"));
if (!/^[a-f0-9]{64}$/.test(release)) throw new Error("Invalid search index release");
console.log(release);
JS
)
test -s "$build/pagefind/releases/$release/pagefind.js"

# Keep old index bundles usable for readers who opened the search before a deploy.
rsync -a --exclude='/pagefind/index.json' -e "$transport" "$build/pagefind" "$target/"
rsync -a --delete --delay-updates --exclude='/pagefind/' \
  --filter='P /js/archive-search.min.*.js' -e "$transport" "$build/" "$target/"
rsync -a -e "$transport" "$build/pagefind/index.json" "$target/pagefind/index.json"
