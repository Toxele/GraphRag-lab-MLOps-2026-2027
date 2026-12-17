export const $ = id => document.getElementById(id);

export function element(tag, value = '', parent = null, className = '') {
  const node = document.createElement(tag);
  node.textContent = value;
  if (className) node.className = className;
  if (parent) parent.append(node);
  return node;
}

export async function request(path, options = {}) {
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok) {
    const detail = typeof value.detail === 'string' ? value.detail : 'Некорректный запрос';
    throw Error(`${detail} (HTTP ${response.status})`);
  }
  return value;
}

export function sourceLink(url, title, parent) {
  if (!/^https?:\/\//i.test(url)) return;
  const link = element('a', title, parent);
  link.href = url;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
}
