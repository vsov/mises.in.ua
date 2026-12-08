const share = document.querySelector(".article-share");
const copy = share.querySelector("[data-share-copy]");
const url = share.querySelector("[data-share-url]");
const status = share.querySelector('[role="status"]');

copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(url.value);
    url.hidden = true;
    status.textContent = "Ссылка скопирована";
  } catch {
    url.hidden = false;
    url.focus();
    url.select();
    status.textContent = "Скопируйте выделенную ссылку вручную";
  }
});

copy.hidden = false;
