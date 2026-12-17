const elements = {"top": {"id": "top"}, "start": {"id": "start"}, "idea": {"id": "idea"}, "arrow": {"id": "arrow", "viewbox": "0 0 10 10", "refx": "9", "refy": "5", "markerwidth": "7", "markerheight": "7", "orient": "auto"}, "frame": {"id": "frame"}, "frames": {"id": "frames"}, "step": {"id": "step"}, "reset": {"id": "reset"}, "elapsed": {"id": "elapsed", "aria-live": "polite"}, "him": {"id": "him"}, "task": {"id": "task"}, "ppo": {"id": "ppo"}, "control": {"id": "control"}, "aValue": {"id": "aValue"}, "a": {"type": "range", "id": "a", "min": "-5", "max": "5", "step": ".05", "value": ".4"}, "qValue": {"id": "qValue"}, "q": {"type": "range", "id": "q", "min": "-2.6", "max": "-.5", "step": ".01", "value": "-1.4"}, "dqValue": {"id": "dqValue"}, "dq": {"type": "range", "id": "dq", "min": "-15", "max": "15", "step": ".1", "value": "0"}, "nominal": {"id": "nominal"}, "target": {"id": "target"}, "raw": {"id": "raw"}, "torque": {"id": "torque"}, "saturation": {"id": "saturation"}, "transfer": {"id": "transfer"}, "debug": {"id": "debug"}, "sources": {"id": "sources"}};
elements.frames.children=Array.from({length:6},()=>({}));
const document={getElementById:id=>elements[id],querySelectorAll:s=>[elements.a,elements.q,elements.dq]};

const byId = id => document.getElementById(id);
let frameIndex = 0;
function drawHistory() {
  Array.from(byId('frames').children).forEach((node, i) => {
    node.textContent = i > frameIndex ? '补零' : '帧 ' + (frameIndex - i);
  });
  byId('elapsed').textContent = frameIndex * 20 + ' ms';
}
byId('step').onclick = () => { frameIndex++; drawHistory(); };
byId('reset').onclick = () => { frameIndex = 0; drawHistory(); };
function updatePD() {
  const [a, q, dq] = ['a','q','dq'].map(id => {
    const v = Number(byId(id).value);
    byId(id + 'Value').textContent = v.toFixed(2);
    return v;
  });
  const target = -1.4 + 0.5 * a;
  const raw = 50 * (target - q) - 1.2 * dq;
  byId('target').textContent = target.toFixed(2);
  byId('raw').textContent = raw.toFixed(2);
  byId('torque').textContent = Math.max(-30, Math.min(30, raw)).toFixed(2);
  byId('saturation').textContent = Math.abs(raw) > 30 ? '已饱和' : '未饱和';
}
document.querySelectorAll('input').forEach(element => element.oninput = updatePD);
byId('nominal').onclick = () => {
  byId('a').value = 0.4;
  byId('q').value = -1.4;
  byId('dq').value = 0;
  updatePD();
};
drawHistory();
updatePD();

for(let i=0;i<6;i++)elements.step.onclick();
if(elements.frames.children[5].textContent!=='帧 1')throw Error('history');
elements.reset.onclick();
if(elements.frames.children[1].textContent!=='补零')throw Error('clear');
if(elements.torque.textContent!=='10.00')throw Error('initial torque');
elements.a.value=2;elements.a.oninput();
if(elements.torque.textContent!=='30.00')throw Error('upper limit');
elements.a.value=-2;elements.a.oninput();
if(elements.torque.textContent!=='-30.00')throw Error('lower limit');
elements.nominal.onclick();
if(elements.torque.textContent!=='10.00')throw Error('reset');
print("History & PD OK");
