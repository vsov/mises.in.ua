import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [build, site] = process.argv.slice(2);
if (!build || !site) throw new Error("Usage: node scripts/check-search.mjs BUILD_DIRECTORY SITE_URL");
const { release } = JSON.parse(readFileSync(resolve(build, "pagefind/index.json"), "utf8"));
const directory = `pagefind/releases/${release}/`;
const module = await import(pathToFileURL(resolve(build, directory, "pagefind.js")));
const basePath = new URL(directory, site).href;
await module.options({ basePath, baseUrl: "/" });
const entry = await (await fetch(new URL("pagefind-entry.json", basePath))).json();
const sitemap = readFileSync(resolve(build, "sitemap.xml"), "utf8");
const articleCount = [...sitemap.matchAll(/<loc>https:\/\/mises\.in\.ua\/article\/[^<]+<\/loc>/g)].length;
assert.equal(entry.languages["ru-ru"].page_count, articleCount, "Every canonical article is indexed");
const filters = await module.filters();
for (const key of ["author", "tag", "year"]) assert.ok(Object.keys(filters[key]).length, key);

const mises = "ultimate-foundation-economic-science-8";
const duplicate = "why-ordinary-people-enable-totalitarians-part-2";
const shostak = "forget-what-experts-claim-about-deflation-it-strengthens-economy";
const cases = [
  ["эпистемологические корни монизма", mises],
  ["почему бедные не могли голосовать", "why-poor-could-not-vote-early-america"],
  ["праксеологическим тестом", "covid-was-praxeological-test-too-many-libertarians-failed"],
  ["процентные ставки определяют цены активов", "how-interest-rates-set-asset-prices-one-weird-trick"],
  ["золотой стандарт БРИКС", "why-brics-gold-standard-fiction"],
  ["какие страны на самом деле являются социалистическими", "which-countries-are-actually-socialist"],
  ["возникновение антипрогресса", "when-progress-turns-against-itself-rise-anti-progress"],
  ["кому принадлежат радиочастоты и море", "who-owns-airwaves-and-sea"],
  ["критиков рынка не понимают в предпринимателях", "what-most-critics-markets-get-wrong-about-entrepreneurs"],
  ["как думать об экономике регуляторное вмешательство", "how_to_think_about_the_economy-9"],
  ["Sassywood", "anarchy-unbound-11"],
  ["почему обычные люди поддерживают тоталитаристов часть II", duplicate],
  ["римские историки объясняли упадок Рима", "how-roman-historians-explained-the-fall-of-rome"],
  ["руководство по австрийской экономической теории для новичков", "a-beginners-guide-to-austrian-economics"],
  ["что скрывает CPI", "what-dowgold-ratio-shows-cpi-hides"],
  ["эпистемологического корня монизма", mises],
  ["социалистических стран на самом деле", "which-countries-are-actually-socialist"],
  ["\"божественного вмешательства\"", mises],
  ["монизма", mises, { author: "Людвиг фон Мизес" }],
  ["монизма", mises, { tag: "Праксеология" }],
  ["монизма", mises, { year: "2026" }],
  [null, mises, { author: "Людвиг фон Мизес", tag: "Праксеология", year: "2026" }],
  ["эпистемологические корни манизма", mises, {}, true],
  ["Френк Шостак дефляция укрепляет экономику", shostak, {}, true],
  ["Frank Shostak deflation strengthens economy", shostak, {}, true],
];

let hits = 0;
const failures = [];
for (const [term, slug, where = {}, exploratory = false] of cases) {
  const options = term ? { filters: where } : { filters: where, sort: { date: "desc" } };
  const { results } = await module.search(term, options);
  const first = await Promise.all(results.slice(0, 5).map(result => result.data()));
  assert.ok(first.every(result => result.url.startsWith("/article/") &&
    result.url !== "/article/why-ordinary-people-enable-totalitarians/"));
  assert.ok(first.every(result => Object.entries(where).every(([k, v]) => result.filters[k]?.includes(v))));
  const rank = first.findIndex(result => result.url === `/article/${slug}/`) + 1;
  if (rank) hits++;
  else if (!exploratory) failures.push([term, slug]);
  console.log(`${rank ? `#${rank}` : exploratory ? "MISS (exploratory)" : "MISS"}  ${term ?? "(filters only)"}${Object.keys(where).length ? ` ${JSON.stringify(where)}` : ""}`);
}
console.log(`Top 5: ${hits}/${cases.length}; indexed articles: ${articleCount}.`);
assert.deepEqual(failures, [], "Required search cases must appear in the top five");
