import {$, element, sourceLink} from '../client.js';
import {layout, lines} from './layout.js';
import {article, renderRelations} from './relations.js';

const NS = 'http://www.w3.org/2000/svg';
const color = kind => kind === 'ARTICLE' ? 'var(--article)' : kind === 'ORG'
  ? 'var(--org)' : kind === 'PERSON' ? 'var(--person)' : 'var(--entity)';
function svg(tag, attributes, parent) {
  const item = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) item.setAttribute(key, value);
  parent.append(item);
  return item;
}

export function drawGraph(graph) {
  $('graph').replaceChildren();
  $('node-details').hidden = true;
  const nodes = new Map(graph.nodes.map(node => [node.id, node]));
  if (!nodes.size) {
    element('p', 'Сущность не найдена в графе. Попробуйте OpenAI, Microsoft или Google.', $('graph'), 'empty');
    renderRelations([], nodes, null);
    $('reset-node').onclick = null;
    return;
  }
  const {positions, width, height} = layout(graph);
  const root = svg('svg', {viewBox: `0 0 ${width} ${height}`, role: 'group', 'aria-label': 'Фрагмент графа. Выберите узел для просмотра связей.'}, $('graph'));
  const defs = svg('defs', {}, root);
  const marker = svg('marker', {id: 'mentions-arrow', viewBox: '0 0 8 8', refX: 7, refY: 4, markerWidth: 6, markerHeight: 6, orient: 'auto'}, defs);
  svg('path', {d: 'M0 0L8 4L0 8', fill: '#779386'}, marker);
  const edgeElements = [];
  for (const edge of graph.edges) {
    const a = positions.get(edge.source), b = positions.get(edge.target);
    if (!a || !b) continue;
    const cooccurs = edge.relation === 'CO_OCCURS';
    const end = b.x - (cooccurs ? 0 : 10);
    const curve = a.x === b.x ? a.x - 60 : (a.x + b.x) / 2;
    const path = svg('path', {
      d: `M${a.x} ${a.y}C${curve} ${a.y} ${curve} ${b.y} ${end} ${b.y}`,
      class: 'graph-edge' + (cooccurs ? ' co-occurs' : ''),
      ...(cooccurs ? {} : {'marker-end': 'url(#mentions-arrow)'}),
    }, root);
    svg('title', {}, path).textContent = edge.relation;
    edgeElements.push({edge, path});
  }
  const nodeElements = [];
  for (const position of positions.values()) {
    const {node, x, y, side} = position;
    const group = svg('g', {class: 'graph-node', tabindex: 0, role: 'button', 'aria-pressed': 'false', 'aria-label': `${node.kind}: ${node.label}`}, root);
    svg('circle', {cx: x, cy: y, r: node.id === graph.center ? 10 : 6, fill: color(node.kind)}, group);
    svg('title', {}, group).textContent = `${node.kind}: ${node.label}`;
    const labels = lines(node.label, side === 'center' ? 26 : 32);
    const label = svg('text', {
      x: side === 'left' ? x - 14 : side === 'center' ? x : x + 14,
      y: side === 'center' ? y + 27 : y - (labels.length - 1) * 6 + 4,
      'text-anchor': side === 'left' ? 'end' : side === 'center' ? 'middle' : 'start',
    }, group);
    labels.forEach((line, i) => svg('tspan', {x: label.getAttribute('x'), dy: i ? 13 : 0}, label).textContent = line);
    group.addEventListener('click', () => select(node.id));
    group.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); select(node.id);}
    });
    nodeElements.push({node, group});
  }
  async function select(id) {
    const linked = new Set(id ? [id] : []);
    for (const {edge} of edgeElements) {
      if (edge.source === id || edge.target === id) {linked.add(edge.source); linked.add(edge.target);}
    }
    for (const {node, group} of nodeElements) {
      group.classList.toggle('selected', node.id === id);
      group.setAttribute('aria-pressed', String(node.id === id));
      group.classList.toggle('dim', Boolean(id) && !linked.has(node.id));
    }
    for (const {edge, path} of edgeElements) {
      const active = edge.source === id || edge.target === id;
      path.classList.toggle('active', active);
      path.classList.toggle('dim', Boolean(id) && !active);
    }
    renderRelations(graph.edges, nodes, id);
    const panel = $('node-details');
    panel.replaceChildren();
    panel.dataset.node = id || '';
    panel.hidden = !id;
    if (!id) return;
    const node = nodes.get(id);
    element('span', `${node.kind === 'ARTICLE' ? 'Статья' : 'Метка spaCy: ' + node.kind} / ${node.id}`, panel, 'node-kind');
    element('p', node.label, panel);
    if (node.kind === 'ARTICLE') {
      try {
        const data = await article(Number(node.id.split(':')[1]));
        if (panel.dataset.node !== id) return;
        sourceLink(data.url, 'Открыть статью-источник', panel);
        element('p', `${data.source} / публикация ${data.published_at.slice(0, 10)}`, panel, 'help');
      } catch { if (panel.dataset.node === id) element('p', 'Сведения об источнике недоступны.', panel, 'help'); }
    }
  }
  $('reset-node').onclick = () => select(null);
  renderRelations(graph.edges, nodes, null);
}
