// Without JavaScript, all figures and their direct links remain available.
function tabs(panels, label, title, activate) {
  const bar = document.createElement('div');
  bar.setAttribute('role', 'tablist');
  bar.setAttribute('aria-label', label);
  panels[0].before(bar);

  const buttons = panels.map((panel, index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = title(panel);
    button.id = 'tab-' + panel.id;
    button.setAttribute('role', 'tab');
    button.setAttribute('aria-controls', panel.id);
    panel.setAttribute('role', 'tabpanel');
    panel.setAttribute('aria-labelledby', button.id);
    panel.tabIndex = 0;
    button.addEventListener('click', () => activate(panel));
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
      activate(panels[target]);
      buttons[target].focus({preventScroll: true});
    });
    bar.append(button);
    return button;
  });

  return active => panels.forEach((panel, index) => {
    const selected = panel === active;
    buttons[index].setAttribute('aria-selected', String(selected));
    buttons[index].tabIndex = selected ? 0 : -1;
    panel.hidden = !selected;
  });
}

// Keep the controls in one place so readers can advance without chasing the plot.
function walkthrough(figures) {
  const controls = document.createElement('nav');
  controls.className = 'steps';
  controls.setAttribute('aria-label', 'Fit walkthrough');
  const menu = document.createElement('select');
  menu.setAttribute('aria-label', 'Jump to a step');
  figures.forEach((figure, i) => {
    const option = document.createElement('option');
    option.textContent = `${i + 1} / ${figures.length} · ${figure.dataset.stage}`;
    menu.append(option);
  });
  menu.addEventListener('change', () => select(figures[menu.selectedIndex]));
  function button(label, offset) {
    const control = document.createElement('button');
    control.type = 'button';
    control.textContent = label;
    control.addEventListener('click', () => {
      const target = figures[menu.selectedIndex + offset];
      if (target) select(target);
    });
    return control;
  }
  const back = button('← Back', -1);
  const next = button('Next →', 1);
  controls.append(back, menu, next);
  figures[0].before(controls);
  return active => {
    const index = figures.indexOf(active);
    menu.selectedIndex = index;
    back.disabled = index === 0;
    next.disabled = index === figures.length - 1;
    figures.forEach(figure => { figure.hidden = figure !== active; });
  };
}

const bursts = Array.from(document.querySelectorAll('[data-fit-viewer]'));
const stages = new Map();
const showBurst = tabs(bursts, 'Synthetic burst', burst => burst.querySelector('h2').textContent, select);
for (const burst of bursts) {
  const figures = Array.from(burst.querySelectorAll('figure'));
  const show = burst.hasAttribute('data-walkthrough')
    ? walkthrough(figures)
    : tabs(figures, 'Fit stage', figure => figure.dataset.stage, select);
  stages.set(burst, show);
  show(figures[0]);
}

function select(panel, updateLink = true) {
  const burst = panel.closest('[data-fit-viewer]');
  if (!burst) return;
  showBurst(burst);
  stages.get(burst)(panel === burst ? burst.querySelector('figure') : panel);
  if (updateLink) history.replaceState(null, '', '#' + panel.id);
}

function followLink() {
  const target = location.hash ? document.getElementById(location.hash.slice(1)) : bursts[0];
  if (target?.matches('[data-fit-viewer], figure[data-stage]')) select(target, false);
}

select(bursts[0], false);
followLink();
window.addEventListener('hashchange', followLink);
