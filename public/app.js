function setLoading(state){
  document.getElementById('loading').classList.toggle('hidden', !state);
}

async function ask() {
  const q = document.getElementById('q').value.trim();
  if (!q) return;
  const answerEl = document.getElementById('answer');
  const sourcesEl = document.getElementById('sources');
  answerEl.textContent = '';
  sourcesEl.innerHTML = '';
  setLoading(true);
  try {
    const res = await fetch('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q, top_k: 4 })
    });
    const data = await res.json();
    answerEl.textContent = data.answer || '';
    if (data.sources && data.sources.length) {
      sourcesEl.innerHTML = data.sources.map((s, i) => (
        `<div class="source">
           <div class="source-header">
             <span class="culture">${s.culture}</span>
             <span class="title">${i+1}. ${s.title}</span>
             <span class="score">score: ${Number(s.score).toFixed(3)}</span>
           </div>
           <div class="snippet">${s.text}</div>
         </div>`
      )).join('');
    }
  } catch (e) {
    answerEl.textContent = 'Error: ' + e.message;
  } finally {
    setLoading(false);
  }
}

window.addEventListener('DOMContentLoaded', () => {
  document.getElementById('go').addEventListener('click', ask);
  document.getElementById('q').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') ask();
  });
  document.querySelectorAll('.chip').forEach(el => {
    el.addEventListener('click', () => {
      const q = document.getElementById('q');
      q.value = `Compare ${el.textContent} across cultures`;
      ask();
    });
  });
});