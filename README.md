# mises.in.ua

## Production build

Use Hugo Extended and Node.js 22 or later. Build Hugo and its pinned Pagefind
index together, then publish the same directory:

```sh
build=$(mktemp -d)
sh scripts/build-site.sh "$build"
sh scripts/deploy-site.sh "$build"
```

The deploy script uploads the versioned search bundle before the site and
switches its manifest last. Do not use a bare Hugo build with `rsync --delete`:
it will not include the search index. Older bundles under `pagefind/releases/`
are retained so in-flight searches keep working. Review their disk usage and
remove obsolete versions separately after a retention period.

To verify search ranking and the three filters, serve the build locally
(`python3 -m http.server --directory "$build" 8429`) and run:

```sh
node scripts/check-search.mjs "$build" http://localhost:8429/
```
