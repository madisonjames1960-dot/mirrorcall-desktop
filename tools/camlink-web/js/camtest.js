// Build-machine test page for the MirrorCall Camera link (test copy only, not linked anywhere).
// Sends a plain coloured picture (40, 200, 120) through camlink.js, exactly as the studio would.
import { createCamLink } from '/js/camlink.js';

const c = document.createElement('canvas');
c.width = 1280; c.height = 720;
const g = c.getContext('2d');
function paint() { g.fillStyle = 'rgb(40,200,120)'; g.fillRect(0, 0, 1280, 720); }
paint();
setInterval(paint, 200);
const stream = c.captureStream(24);
const source = { stream, version: 1, tag: { text: 'Digital twin', corner: 'top-right' } };
const link = createCamLink({
  getSource: () => source,
  onState: (i) => {
    document.getElementById('s').textContent = i.state + (i.inUse ? ' (in use)' : '') + (i.backend ? ' ' + i.backend : '');
    document.getElementById('n').textContent = String(i.sent);
    window.camState = i;
  },
});
link.enable();
setInterval(() => { document.getElementById('n').textContent = String(link.sent); window.camSent = link.sent; }, 500);
