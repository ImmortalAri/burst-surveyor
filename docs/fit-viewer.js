const panels = Array.from(document.querySelectorAll('[data-fit-viewer] figure[data-stage]'));

if (panels.length > 0) {
  const tabs = document.createElement('div');
  tabs.setAttribute('role', 'tablist');
  tabs.setAttribute('aria-label', 'Fit stage');
  panels[0].before(tabs);

  function selectStage(active, updateLink = false) {
    panels.forEach((panel, index) => {
      const selected = index === active;
      const button = tabs.children[index];
      button.setAttribute('aria-selected', String(selected));
      button.tabIndex = selected ? 0 : -1;
      panel.hidden = !selected;
    });
    if (updateLink) history.replaceState(null, '', '#' + panels[active].id);
  }

  panels.forEach((panel, index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = panel.dataset.stage;
    button.id = 'tab-' + panel.id;
    button.setAttribute('role', 'tab');
    button.setAttribute('aria-controls', panel.id);
    panel.setAttribute('role', 'tabpanel');
    panel.setAttribute('aria-labelledby', button.id);
    panel.tabIndex = 0;
    button.addEventListener('click', () => selectStage(index, true));
    button.addEventListener('keydown', event => {
      const count = panels.length;
      const target = {
        ArrowRight: (index + 1) % count,
        ArrowLeft: (index + count - 1) % count,
        Home: 0,
        End: count - 1,
      }[event.key];
      if (target === undefined) return;
      event.preventDefault();
      selectStage(target, true);
      tabs.children[target].focus();
    });
    tabs.append(button);
  });

  function selectFromLink() {
    const active = panels.findIndex(panel => '#' + panel.id === location.hash);
    if (active >= 0 || !location.hash) selectStage(Math.max(0, active));
  }

  selectStage(0);
  selectFromLink();
  window.addEventListener('hashchange', selectFromLink);
}
