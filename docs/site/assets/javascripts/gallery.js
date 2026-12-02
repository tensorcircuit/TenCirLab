// Gallery filters: chips within a facet are alternatives (OR), facets combine (AND).
document$.subscribe(() => {
  const gallery = document.querySelector(".tl-gallery");
  if (!gallery) return;
  const cards = [...gallery.querySelectorAll(".tl-card")];
  const chips = [...document.querySelectorAll(".tl-chip")];
  const count = document.querySelector(".tl-count");
  const clear = document.querySelector(".tl-clear");

  const update = () => {
    const active = {};
    for (const chip of chips.filter((c) => c.classList.contains("is-active"))) {
      (active[chip.dataset.facet] ??= []).push(chip.dataset.value);
    }
    let shown = 0;
    for (const card of cards) {
      const match = Object.entries(active).every(([facet, values]) => {
        const own = card.dataset[facet].split(" ");
        return values.some((v) => own.includes(v));
      });
      card.hidden = !match;
      shown += match;
    }
    count.textContent = `${shown} of ${cards.length} reproductions`;
    clear.hidden = Object.keys(active).length === 0;
  };

  chips.forEach((chip) =>
    chip.addEventListener("click", () => {
      chip.classList.toggle("is-active");
      update();
    })
  );
  clear.addEventListener("click", () => {
    chips.forEach((c) => c.classList.remove("is-active"));
    update();
  });
  update();
});
