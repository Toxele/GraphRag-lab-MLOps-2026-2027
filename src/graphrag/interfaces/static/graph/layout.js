export function layout(graph) {
  const articles = graph.nodes.filter(node => node.kind === 'ARTICLE');
  const entities = graph.nodes.filter(node => node.kind !== 'ARTICLE' && node.id !== graph.center);
  const articleOrder = new Map(articles.map((node, index) => [node.id, index]));
  const anchors = new Map();
  for (const edge of graph.edges) {
    if (edge.relation !== 'MENTIONS') continue;
    if (!anchors.has(edge.target)) anchors.set(edge.target, []);
    anchors.get(edge.target).push(articleOrder.get(edge.source) ?? 0);
  }
  const mean = node => {
    const values = anchors.get(node.id) || [articles.length];
    return values.reduce((sum, value) => sum + value, 0) / values.length;
  };
  entities.sort((a, b) => mean(a) - mean(b) || a.id.localeCompare(b.id));
  const height = Math.max(420, Math.max(articles.length, entities.length) * 34 + 80);
  const positions = new Map();
  function column(nodes, x, side) {
    nodes.forEach((node, index) => {
      positions.set(node.id, {node, x, y: 44 + (index + .5) * (height - 88) / Math.max(nodes.length, 1), side});
    });
  }
  column(articles, 300, 'left');
  column(entities, graph.center ? 730 : 620, 'right');
  if (graph.center) {
    const node = graph.nodes.find(item => item.id === graph.center);
    if (node) positions.set(node.id, {node, x: 510, y: height / 2, side: 'center'});
  }
  return {positions, width: 1000, height};
}

export function lines(label, size = 29) {
  const words = label.split(/\s+/).flatMap(word => word.match(new RegExp(`.{1,${size}}`, 'gu')) || []);
  const result = [''];
  for (const word of words) {
    const last = result.length - 1;
    if (result[last] && result[last].length + word.length + 1 > size) result.push(word);
    else result[last] += (result[last] ? ' ' : '') + word;
  }
  return result.slice(0, 2).map((line, index) => index === 1 && result.length > 2 ? line.slice(0, size - 3) + '...' : line);
}
