const chatbox = document.getElementById('chatbox');
const msg     = document.getElementById('msg');
const btnSend = document.getElementById('btnSend');
const kb      = document.getElementById('kbStatus');
const typing  = document.getElementById('typing');
document.getElementById('y').textContent = new Date().getFullYear();

const LOGO_BOT  = 'assets/nasexoplanet-logo.png';
const LOGO_USER = 'assets/nasa-logo.png';

function push(me, text){
  const div = document.createElement('div');
  div.className = 'msg ' + (me ? 'me' : 'bot');
  div.textContent = text;

  const img = document.createElement('img');
  img.className = 'bubble-logo';
  img.src = me ? LOGO_USER : LOGO_BOT;
  img.alt = me ? 'NASA' : 'NasExoPlanet.ai';
  img.onerror = () => { img.style.display = 'none'; };

  div.appendChild(img);
  chatbox.appendChild(div);
  chatbox.scrollTop = chatbox.scrollHeight;
}

async function send(text){
  if(!text || !text.trim()) return;
  push(true, text.trim());
  msg.value='';
  typing.style.display = 'flex';
  try{
    const r = await fetch('/chat', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ q: text })
    });
    const data = await r.json();
    push(false, data.answer || '(sin respuesta)');
  }catch(e){
    push(false, 'Hubo un problema al responder. Intenta de nuevo.');
  }finally{
    typing.style.display = 'none';
  }
}

btnSend.onclick = () => send(msg.value);

// Enter = enviar | Shift+Enter = salto de línea
msg.addEventListener('keydown', (ev) => {
  if(ev.key === 'Enter' && !ev.shiftKey){
    ev.preventDefault();
    send(msg.value);
  }
});

// Mensaje de bienvenida (queda precioso con el layout)
window.addEventListener('load', () => {
  setTimeout(() => {
    push(false, "¡Hola! Soy NasExoPlanet.ai 👋 ¿En qué te ayudo hoy?");
  }, 100);
});

// Estado (sin exponer métricas técnicas)
(async () => {
  try{
    const r = await fetch('/status');
    const s = await r.json();
    if(s.ready){
      const m = (s.missions || []).join(', ') || '—';
      kb.textContent = `Conocimiento listo • Misiones: ${m} • Filas: ${s.rows.toLocaleString()}`;
    }else{
      kb.textContent = 'Conocimiento aún no construido (coloca CSV/PDF en data/raw).';
    }
  }catch{
    kb.textContent = 'No se pudo obtener el estado.';
  }
})();
