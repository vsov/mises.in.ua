const root = document.querySelector(".archive-search");
const form = root.querySelector("form");
const query = form.elements.q;
const names = ["author", "tag", "year"];
const status = root.querySelector('[role="status"]');
const list = root.querySelector("ol");
const more = root.querySelector("[data-search-more]");
const button = form.querySelector('button[type="submit"]');
const collator = new Intl.Collator("ru");
const pageSize = 10;
let engine;
let request = 0;
let results = [];
let shown = 0;

function restore() {
  const params = new URLSearchParams(location.search);
  query.value = (params.get("q") || "").slice(0, query.maxLength);
  for (const name of names) form.elements[name].value = params.get(name) || "";
}

function resultItem(data) {
  const url = new URL(data.url, location.origin);
  if (url.origin !== location.origin || !url.pathname.startsWith("/article/")) {
    throw new Error("Unexpected search result URL");
  }
  const row = document.createElement("li");
  const link = document.createElement("a");
  link.href = url.href;
  link.textContent = data.meta.title || url.pathname;
  row.append(link);
  const byline = [...(data.filters.author || []), ...(data.filters.year || [])];
  if (byline.length) {
    const meta = document.createElement("div");
    meta.className = "archive-search__byline";
    meta.textContent = byline.join(" · ");
    row.append(meta);
  }
  if (data.excerpt) {
    const excerpt = document.createElement("p");
    // Pagefind escapes content before adding highlight markup to excerpt.
    excerpt.innerHTML = data.excerpt;
    row.append(excerpt);
  }
  return row;
}

async function showNext(id) {
  more.disabled = true;
  try {
    const chunk = await Promise.all(results.slice(shown, shown + pageSize).map(result => result.data()));
    if (id !== request) return;
    list.append(...chunk.map(resultItem));
    shown += chunk.length;
    more.hidden = shown >= results.length;
    status.textContent = `Найдено: ${results.length}. Показано: ${shown}.`;
  } catch {
    if (id === request) status.textContent = "Не удалось загрузить результаты. Попробуйте ещё раз.";
  } finally {
    if (id === request) more.disabled = false;
  }
}

async function search(updateURL) {
  const id = ++request;
  const term = query.value.trim();
  const filters = Object.fromEntries(names.filter(name => form.elements[name].value)
    .map(name => [name, form.elements[name].value]));
  if (updateURL) {
    const url = new URL(location.href);
    url.search = new URLSearchParams(term ? { q: term, ...filters } : filters);
    if (url.href !== location.href) history.pushState(null, "", url);
  }
  list.replaceChildren();
  more.hidden = true;
  shown = 0;
  results = [];
  if (!term && !Object.keys(filters).length) {
    status.textContent = "Введите запрос или выберите фильтр.";
    return;
  }
  status.textContent = "Ищем…";
  try {
    const options = term ? { filters } : { filters, sort: { date: "desc" } };
    const response = await engine.search(term || null, options);
    if (id !== request) return;
    results = response.results;
    if (results.length) await showNext(id);
    else status.textContent = "Ничего не найдено. Попробуйте изменить запрос или фильтры.";
  } catch {
    if (id === request) status.textContent = "Поиск не ответил. Попробуйте ещё раз.";
  }
}

async function init() {
  const response = await fetch(root.dataset.index, { cache: "no-store" });
  if (!response.ok) throw new Error("Missing search index");
  const { release } = await response.json();
  if (!/^[a-f0-9]{64}$/.test(release)) throw new Error("Invalid index release");
  engine = await import(new URL(`releases/${release}/pagefind.js`, response.url).href);
  const filters = await engine.filters();
  for (const name of names) {
    const values = Object.keys(filters[name] || {});
    values.sort(name === "year" ? (a, b) => Number(b) - Number(a) : collator.compare);
    const select = form.elements[name];
    for (const value of values) select.add(new Option(value, value));
    select.disabled = values.length === 0;
    select.addEventListener("change", () => search(true));
  }
  button.disabled = false;
  form.addEventListener("submit", event => {
    event.preventDefault();
    search(true);
  });
  more.addEventListener("click", () => showNext(request));
  window.addEventListener("popstate", () => {
    restore();
    search(false);
  });
  restore();
  await search(false);
}

init().catch(() => {
  status.textContent = "Индекс поиска недоступен. Попробуйте позже или откройте архив.";
});
