import {$, element, request} from './client.js';

async function init() {
  const {strategies} = await request('/api/v1/strategies');
  const groups = new Map();
  for (const row of strategies) {
    if (!groups.has(row.group)) groups.set(row.group, []);
    groups.get(row.group).push(row);
  }
  $('catalog-status').textContent = `${strategies.length} конфигураций. Описания и параметры соответствуют текущему коду.`;
  for (const [group, rows] of groups) {
    const section = element('section', '', $('catalog'), 'catalog-group');
    element('h2', group, section);
    for (const row of rows) {
      const details = element('details', '', section);
      const summary = element('summary', row.title, details);
      if (row.demo) element('span', 'В приложении', summary, 'badge');
      element('p', row.description, details);
      element('p', row.name, details, 'hit-meta');
      const c = row.config;
      const graph = c.graph_weight ? (c.graph_mode === 'query' ? 'сущности вопроса' : 'расширение первых статей') : 'выключен';
      const source = c.source_weight ? (c.source_mode === 'graph' ? 'PUBLISHED_BY' : 'поля статей') : 'без дополнительного балла';
      element('div', `Контекст: ${c.context_tokens} / top-k: ${c.k} / RRF: ${c.rrf_constant}\nВес BM25: ${c.lexical_weight} / сущности: ${c.graph_weight} / издания: ${c.source_weight}\nГраф: ${graph} / издания: ${source} / сохранено позиций: ${c.protected_hits}\nСжатие: ${c.compress ? 'да' : 'нет'} / ранний отказ: ${c.abstain ? 'да' : 'нет'}`, details, 'config');
    }
  }
}
init().catch(error => {$('catalog-status').classList.add('error'); $('catalog-status').textContent = error.message;});
