import {$, element, request, sourceLink} from '../client.js';

const articles = new Map();
export function article(id) {
  if (!articles.has(id)) articles.set(id, request('/api/v1/articles/' + id));
  return articles.get(id);
}

export function renderRelations(edges, nodes, selected) {
  const visible = selected ? edges.filter(edge => edge.source === selected || edge.target === selected) : edges;
  $('relations-title').textContent = `${selected ? 'Связи выбранного узла' : 'Связи фрагмента'}: ${visible.length}`;
  $('reset-node').hidden = !selected;
  $('edges').replaceChildren();
  if (!visible.length) element('p', selected ? 'В этом фрагменте нет связей для выбранного узла.' : 'В этом фрагменте нет связей.', $('edges'), 'help');
  for (const edge of visible) {
    const details = element('details', '', $('edges'));
    const left = nodes.get(edge.source)?.label || edge.source;
    const right = nodes.get(edge.target)?.label || edge.target;
    element('summary', edge.relation === 'CO_OCCURS'
      ? `[${edge.article_id}] ${left} / ${right}` : `[${edge.article_id}] ${left} упоминает ${right}`, details);
    element('p', `${edge.relation} / статья [${edge.article_id}]`, details, 'relation-meta');
    if (edge.evidence) {element('p', 'Фрагмент предложения-источника:', details, 'help'); element('blockquote', edge.evidence, details);}
    else element('p', 'Статья содержит упоминание этой сущности.', details, 'help');
    const source = element('p', '', details, 'source-info');
    let loaded = false;
    details.addEventListener('toggle', async () => {
      if (!details.open || loaded) return;
      loaded = true;
      source.textContent = 'Источник загружается...';
      try {
        const data = await article(edge.article_id);
        source.replaceChildren();
        sourceLink(data.url, `[${data.id}] ${data.title}`, source);
        element('span', ` / ${data.source} / публикация ${data.published_at.slice(0, 10)}`, source);
      } catch {
        source.textContent = 'Не удалось загрузить сведения об источнике.';
        loaded = false;
      }
    });
  }
}
