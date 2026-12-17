import {$, element, sourceLink} from './client.js';

function inline(parent, value, articleIds) {
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\[\d+\])/g;
  let offset = 0;
  for (const match of value.matchAll(pattern)) {
    parent.append(document.createTextNode(value.slice(offset, match.index)));
    const token = match[0];
    if (token.startsWith('**')) element('strong', token.slice(2, -2), parent);
    else if (token.startsWith('`')) element('code', token.slice(1, -1), parent);
    else {
      const id = Number(token.slice(1, -1));
      if (articleIds.has(id)) {
        const link = element('a', token, parent, 'citation');
        link.href = '#hit-' + id;
        link.addEventListener('click', () => {
          const details = $('hit-' + id);
          if (details) details.open = true;
        });
      } else parent.append(document.createTextNode(token));
    }
    offset = match.index + token.length;
  }
  parent.append(document.createTextNode(value.slice(offset)));
}

function renderAnswer(answer, hits) {
  const articleIds = new Set(hits.map(hit => hit.article_id));
  for (const block of answer.split(/\n\s*\n/)) {
    if (!block.trim()) continue;
    const lines = block.split('\n');
    if (lines.every(line => /^\s*[-*]\s+/.test(line))) {
      const list = element('ul', '', $('answer'));
      for (const line of lines) inline(element('li', '', list), line.replace(/^\s*[-*]\s+/, ''), articleIds);
    } else if (/^#{1,6}\s+/.test(block)) {
      inline(element('h3', '', $('answer')), block.replace(/^#{1,6}\s+/, ''), articleIds);
    } else inline(element('p', '', $('answer')), block, articleIds);
  }
}

function renderPath(path, details) {
  const box = element('div', '', details, 'path');
  if (path.query_source) {
    element('code', 'PUBLISHED_BY', box);
    element('p', `Издание из вопроса: ${path.source}. Статья ${path.target_article} опубликована в этом издании.`, box);
  } else if (path.query_entity) {
    element('code', 'MENTIONS', box);
    element('p', `Сущность вопроса: ${path.entity.replace(/^entity:/, '')}. Статья ${path.target_article} упоминает её.`, box);
  } else {
    element('code', 'MENTIONS / MENTIONS', box);
    element('p', `Статьи ${path.seed_article} и ${path.target_article} связаны через общую сущность: ${path.entity.replace(/^entity:/, '')}.`, box);
  }
}

function renderHit(hit, position) {
  const details = element('details', '', $('hits'));
  details.id = 'hit-' + hit.article_id;
  element('summary', `${position + 1}. [${hit.article_id}] ${hit.title}`, details, 'hit-title');
  element('p', `${hit.source} / публикация ${hit.published_at.slice(0, 10)} / балл ${hit.score.toFixed(3)}`, details, 'hit-meta');
  element('p', hit.evidence, details, 'hit-evidence');
  sourceLink(hit.url, 'Открыть источник', details);
  for (const path of hit.graph_paths) renderPath(path, details);
  if (!hit.graph_paths.length) element('p', 'Для этой статьи нет дополнительного графового пути в выбранной стратегии.', details, 'help');
}

export function renderResult(value, titles) {
  const result = value.retrieval || value;
  $('results').hidden = false;
  $('answer').replaceChildren();
  $('usage').replaceChildren();
  $('hits').replaceChildren();
  $('result-strategy').textContent = titles.get(result.strategy) || result.strategy;
  $('result-query').textContent = result.query;
  $('context').textContent = result.context || 'Контекст пуст.';
  $('context-details').open = false;
  if (value.answer) renderAnswer(value.answer, result.hits);
  const facts = [
    ['Статей', result.hits.length],
    ['Контекст cl100k_base', result.context_tokens],
    ['Ранний отказ', result.abstained ? 'да' : 'нет'],
  ];
  if (value.usage) {
    facts.push(['Bonsai input', value.usage.prompt_tokens ?? 'нет данных'],
      ['Bonsai output', value.usage.completion_tokens ?? 'нет данных'],
      ['Bonsai total', value.usage.total_tokens ?? 'нет данных']);
  }
  for (const [label, number] of facts) {
    const item = element('span', label + ': ', $('usage'));
    element('strong', String(number), item);
  }
  result.hits.forEach(renderHit);
  $('results').scrollIntoView({block: 'start'});
}
