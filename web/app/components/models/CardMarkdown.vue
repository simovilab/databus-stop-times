<script lang="ts">
// Renders card.md from parsed data (utils/markdown) with h(): no v-html, so
// nothing in the card is ever interpreted as HTML. Headings are shifted down
// two levels to sit under the page's own h1/h2.
import { h, type VNode, type VNodeArrayChildren } from 'vue'
import { parseMarkdown, type Block, type Inline } from '~/utils/markdown'

function inline(nodes: Inline[]): VNodeArrayChildren {
  return nodes.map((n): VNode | string => {
    switch (n.t) {
      case 'text': return n.v
      case 'code': return h('code', n.v)
      case 'strong': return h('strong', inline(n.c))
      case 'em': return h('em', inline(n.c))
      case 'link': return h('a', { href: n.href, target: '_blank', rel: 'noopener noreferrer nofollow' }, inline(n.c))
    }
  })
}

function block(b: Block, i: number): VNode {
  switch (b.t) {
    case 'h': return h(`h${Math.min(6, b.level + 2)}`, { key: i }, inline(b.c))
    case 'p': return h('p', { key: i }, inline(b.c))
    case 'ul':
    case 'ol': return h(b.t, { key: i }, b.items.map((it, j) => h('li', { key: j }, inline(it))))
    case 'pre': return h('pre', { key: i }, h('code', b.v))
    case 'hr': return h('hr', { key: i })
    case 'table':
      return h('div', { key: i, class: 'md-table' }, [
        h('table', [
          h('thead', h('tr', b.head.map((c, j) => h('th', { key: j, scope: 'col' }, inline(c))))),
          h('tbody', b.rows.map((r, j) => h('tr', { key: j }, r.map((c, k) => h('td', { key: k }, inline(c))))))
        ])
      ])
  }
}

export default defineComponent({
  name: 'ModelsCardMarkdown',
  props: { source: { type: String, required: true } },
  setup(props) {
    const blocks = computed(() => parseMarkdown(props.source))
    return () => h('div', { class: 'md' }, blocks.value.map(block))
  }
})
</script>

<style scoped>
.md { font-size: 12px; line-height: 1.7; color: var(--color-main); max-width: 84ch; }
.md :deep(h3) { font-size: 13px; color: var(--color-bright); font-weight: 600; margin: 18px 0 6px; }
.md :deep(h3:first-child) { margin-top: 0; }
.md :deep(h4), .md :deep(h5), .md :deep(h6) {
  font-size: 10px; text-transform: uppercase; letter-spacing: 0.14em; color: var(--color-dim); font-weight: 400; margin: 18px 0 6px;
}
.md :deep(p) { margin: 6px 0; }
.md :deep(ul), .md :deep(ol) { margin: 6px 0; padding-left: 18px; }
.md :deep(ul) { list-style: square; }
.md :deep(ol) { list-style: decimal; }
.md :deep(li) { padding: 1px 0; }
.md :deep(li::marker) { color: var(--color-ref); }
.md :deep(strong) { color: var(--color-bright); font-weight: 600; }
.md :deep(code) { color: var(--color-bright); background: var(--color-raise); padding: 0 4px; border: 1px solid var(--color-hair); font-size: 11px; }
.md :deep(pre) { margin: 8px 0; padding: 10px 12px; background: var(--color-void); border: 1px solid var(--color-hair); overflow-x: auto; font-size: 11px; line-height: 1.6; }
.md :deep(pre code) { background: none; border: none; padding: 0; color: var(--color-main); }
.md :deep(a) { color: var(--color-accent); text-decoration: underline; text-underline-offset: 3px; }
.md :deep(hr) { border: none; border-top: 1px solid var(--color-line); margin: 14px 0; }
.md :deep(.md-table) { overflow-x: auto; margin: 8px 0; }
.md :deep(table) { border-collapse: collapse; font-size: 11px; font-variant-numeric: tabular-nums; }
.md :deep(th) { text-align: left; font-weight: 400; color: var(--color-dim); padding: 4px 12px 4px 0; border-bottom: 1px solid var(--color-line); white-space: nowrap; }
.md :deep(td) { padding: 4px 12px 4px 0; border-bottom: 1px solid var(--color-hair); white-space: nowrap; }
</style>
