// Runs one drawing function of the dashboard page in node, with a stand-in
// document, and prints the HTML it made.  Used by test_cross_origin_doors.py.
//   node page_render.js <template.html> <part> <data.json>
// part: agents | nav | targets | popout
const fs = require('fs');
const [tplPath, part, dataPath] = process.argv.slice(2);
const src = fs.readFileSync(tplPath, 'utf8');
const data = JSON.parse(fs.readFileSync(dataPath, 'utf8'));

function slice(startText, endText) {
  const start = src.indexOf(startText);
  if (start < 0) throw new Error('not in the page: ' + startText);
  const end = src.indexOf(endText, start);
  if (end < 0) throw new Error('no end for: ' + startText);
  return src.slice(start, end + endText.length);
}

const helpers = slice('function esc(v) {', 'function seg(v) { return encodeURIComponent(String(v == null ? \'\' : v)); }');
const box = { innerHTML: '' };
const document = { getElementById: () => box };

if (part === 'agents') {
  const fn = new Function('document', 'selectedAgent', '_statusColors',
    helpers + slice('function renderAgents(agents) {', '\n}\n') + 'return renderAgents;')(document, null, {});
  fn(data);
  process.stdout.write(box.innerHTML);
} else if (part === 'nav') {
  let activeOrg = '', activeProject = '';
  const fn = new Function('document', 'activeOrg', 'activeProject', 'activeChannel',
    helpers + slice('function renderChannelList(nav) {', '\n}\n') + 'return renderChannelList;')(document, activeOrg, activeProject, 'dev');
  fn(data);
  process.stdout.write(box.innerHTML);
} else if (part === 'targets') {
  const fn = new Function('document',
    helpers + slice('function _populateNewChTargets(nav) {', '\n}\n') + 'return _populateNewChTargets;')(document);
  fn(data);
  process.stdout.write(box.innerHTML);
} else if (part === 'popout') {
  const location = { origin: 'http://127.0.0.1:8420' };
  const html = new Function('selectedAgent', 'location',
    helpers + slice('const popHtml = [', "].join('\\n');") + 'return popHtml;')(data.name, location);
  process.stdout.write(html);
} else {
  throw new Error('unknown part ' + part);
}
