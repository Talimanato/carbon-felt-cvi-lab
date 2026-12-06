import { strToU8, zipSync } from 'three/examples/jsm/libs/fflate.module.js';

const word = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';
const office = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
const packageNs = 'http://schemas.openxmlformats.org/package/2006';
const xml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>';

function paragraph(text: string, tag = ''): string {
  const escaped = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const size = tag === 'H1' ? 36 : tag === 'H2' ? 28 : 24;
  const emphasis = tag ? `<w:b/><w:sz w:val="${size}"/>` : '';
  return `<w:p><w:r><w:rPr>${emphasis}</w:rPr><w:t xml:space="preserve">${escaped}</w:t></w:r></w:p>`;
}

function plainText(element: Element): string {
  return (element.textContent ?? '').replace(/\s+/g, ' ').trim();
}

function documentBody(element: Element): string {
  if (element.matches('img, svg, script, style')) return '';
  if (element.tagName === 'TABLE') {
    const table = element as HTMLTableElement;
    const columns = Math.max(1, ...Array.from(table.rows, row =>
      Array.from(row.cells).reduce((count, cell) => count + cell.colSpan, 0)));
    const rows = Array.from(table.rows, row => {
      const cells = Array.from(row.cells, cell => {
        const columnSpan = cell.colSpan > 1 ? `<w:tcPr><w:gridSpan w:val="${cell.colSpan}"/></w:tcPr>` : '';
        return `<w:tc>${columnSpan}${paragraph(plainText(cell), cell.tagName === 'TH' ? 'TH' : '')}</w:tc>`;
      });
      return `<w:tr>${cells.join('')}</w:tr>`;
    });
    // Word requires a paragraph between a table and the next block.
    const grid = `<w:tblGrid>${'<w:gridCol/>'.repeat(columns)}</w:tblGrid>`;
    return `<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/></w:tblPr>${grid}${rows.join('')}</w:tbl><w:p/>`;
  }
  if (element.matches('.cfg-row, .kpi')) {
    return paragraph(Array.from(element.children, plainText).join('  '));
  }
  if (element.matches('h1, h2, h3, p, li, footer, figcaption') || !element.children.length) {
    const text = plainText(element);
    return text ? paragraph(text, /^H[123]$/.test(element.tagName) ? element.tagName : '') : '';
  }
  return Array.from(element.children, documentBody).join('');
}

export function generateWordReport(reportHtml: string): Blob {
  const html = new DOMParser().parseFromString(reportHtml, 'text/html');
  const contents = documentBody(html.body);
  const types = `${xml}<Types xmlns="${packageNs}/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>`;
  const relationships = `${xml}<Relationships xmlns="${packageNs}/relationships"><Relationship Id="rId1" Type="${office}/officeDocument" Target="word/document.xml"/></Relationships>`;
  const document = `${xml}<w:document xmlns:w="${word}"><w:body>${contents}<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1040" w:right="1040" w:bottom="1040" w:left="1040" w:header="520" w:footer="520" w:gutter="0"/></w:sectPr></w:body></w:document>`;
  const bytes = zipSync({
    '[Content_Types].xml': strToU8(types),
    '_rels/.rels': strToU8(relationships),
    'word/document.xml': strToU8(document),
  });
  return new Blob([Uint8Array.from(bytes)], {
    type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  });
}
