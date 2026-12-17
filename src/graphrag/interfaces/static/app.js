import {$, element, request} from './client.js';
import {renderResult} from './results.js';
import {drawGraph} from './graph/view.js';

const titles = new Map();
let strategies = [];
let graphRequest = 0;

function describeStrategy() {
  const selected = strategies.find(row => row.name === $('strategy').value);
  if (!selected) return;
  $('strategy-help').textContent = `${selected.description} Контекст: ${selected.config.context_tokens} токенов cl100k_base.`;
}

async function run(action) {
  const controls = [$('search'), $('ask'), $('strategy'), $('query'), ...$('examples').querySelectorAll('button')];
  controls.forEach(control => control.disabled = true);
  $('status').classList.remove('error');
  $('status').textContent = action === 'ask' ? 'Поиск и подготовка ответа Bonsai...' : 'Поиск документов...';
  try {
    const value = await request('/api/v1/' + action, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query: $('query').value, strategy: $('strategy').value}),
    });
    renderResult(value, titles);
    $('status').textContent = action === 'ask' ? 'Ответ готов. Проверьте ссылки и фрагменты источников.' : 'Выдача готова. LLM не вызывалась.';
  } catch (error) {
    $('status').classList.add('error');
    $('status').textContent = error.message;
  } finally { controls.forEach(control => control.disabled = false); }
}

async function loadGraph(focused) {
  const current = ++graphRequest;
  $('graph-status').classList.remove('error');
  $('graph-status').textContent = 'Загрузка фрагмента...';
  const entity = $('entity').value.trim();
  if (focused && !entity) {
    $('graph-status').textContent = 'Введите название сущности.';
    return;
  }
  try {
    const graph = await request('/api/v1/graph' + (focused ? '?entity=' + encodeURIComponent(entity) : ''));
    if (current !== graphRequest) return;
    drawGraph(graph);
    $('graph-status').textContent = graph.nodes.length ? `Фрагмент: ${graph.nodes.length} узлов, ${graph.edges.length} связей. Выберите узел, чтобы выделить его связи и открыть полное название.` : 'Для этой сущности фрагмент не найден.';
  } catch (error) {
    if (current !== graphRequest) return;
    $('graph-status').classList.add('error');
    $('graph-status').textContent = error.message;
  }
}

async function init() {
  const [examples, manifest] = await Promise.all([request('/api/v1/examples'), request('/api/v1/manifest')]);
  strategies = examples.strategy_details;
  for (const row of strategies) {
    titles.set(row.name, row.title);
    element('option', row.title, $('strategy')).value = row.name;
  }
  $('strategy').value = examples.default_strategy;
  describeStrategy();
  for (const row of examples.examples) {
    const button = element('button', row.type.replace('_query', ''), $('examples'));
    button.onclick = () => {$('query').value = row.query;};
  }
  $('query').value = examples.examples.find(row => row.type === 'comparison_query').query;
  $('manifest').textContent = `Полный индекс: ${manifest.nodes} узлов, ${manifest.edges} связей, ${manifest.points} чанков Qdrant. Токены LLM на индексацию: ${manifest.llm_index_input_tokens + manifest.llm_index_output_tokens}. На экране показан фрагмент.`;
  await loadGraph(true);
}

$('strategy').onchange = describeStrategy;
$('search').onclick = () => run('search');
$('ask').onclick = () => run('ask');
$('focus').onclick = () => loadGraph(true);
$('overview').onclick = () => loadGraph(false);
$('entity').onkeydown = event => {if (event.key === 'Enter') loadGraph(true);};
init().catch(error => {$('status').classList.add('error'); $('status').textContent = error.message;});
