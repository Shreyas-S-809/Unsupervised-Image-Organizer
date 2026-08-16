(() => {
  const el = id => document.getElementById(id);
  let files = [], session = null, items = [], groups = 0, version = 0, busy = false;
  const message = (text, error = false) => {
    el('folder-status').textContent = text;
    el('folder-status').classList.toggle('error', error);
  };
  function setBusy(value) {
    busy = value;
    el('folder-input').disabled = value;
    el('folder-run').disabled = value || !files.length;
    el('folder-export').disabled = value;
  }
  async function api(action, data = {}, key = session) {
    const url = action === 'create' ? '/api/organize/create' : `/api/organize/${key}/${action}`;
    const response = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.error || 'Unable to process this collection.');
    }
    return response;
  }
  function skipped(name, reason) {
    el('folder-errors').hidden = false;
    const li = document.createElement('li'); li.textContent = `${name}: ${reason}`;
    el('folder-error-list').append(li);
  }
  async function clear() {
    version++;
    const previous = session; session = null;
    files = []; items = [];
    el('folder-input').value = '';
    el('folder-results').hidden = true;
    el('folder-grid').replaceChildren();
    el('folder-errors').hidden = true;
    el('folder-error-list').replaceChildren();
    el('folder-progress').hidden = true;
    el('folder-clear').disabled = true;
    el('folder-selection').textContent = 'JPEG, PNG and WebP · Up to 500 images / 200 MB total · 10 MB per image';
    setBusy(false); message('Select a folder to get started.');
    if (previous) {
      try { await api('discard', {}, previous); }
      catch { message('Collection cleared from this page. Temporary server copies will expire when a new collection is opened.', true); }
    }
  }
  el('folder-clear').addEventListener('click', clear);
  el('folder-input').addEventListener('change', async event => {
    const chosen = Array.from(event.target.files);
    const clearing = clear();
    const selectionVersion = version;
    await clearing;
    if (selectionVersion !== version) return;
    let total = 0;
    for (const file of chosen) {
      const name = file.webkitRelativePath || file.name;
      if (!/\.(jpe?g|png|webp)$/i.test(file.name)) { skipped(name, 'Unsupported format'); continue; }
      if (!file.size || file.size > 10 * 1024 * 1024) { skipped(name, 'Empty or larger than 10 MB'); continue; }
      files.push(file); total += file.size;
    }
    el('folder-selection').textContent = `${files.length} supported images selected · ${(total / 1024 / 1024).toFixed(1)} MB`;
    el('folder-clear').disabled = false;
    if (files.length > 500 || total > 200 * 1024 * 1024) {
      files = []; message('Select a smaller collection: maximum 500 images and 200 MB.', true);
    } else message(files.length ? 'Ready to discover groups in this collection.' : 'No supported images found.', !files.length);
    setBusy(false);
  });
  function render() {
    const reviewCount = items.filter(item => item.cluster === 0).length;
    const discovered = new Set(items.filter(item => item.cluster > 0).map(item => item.cluster)).size;
    el('folder-summary').textContent = `${items.length} images · ${discovered} groups · ${reviewCount} in Review`;
    el('folder-grid').replaceChildren();
    for (const group of [...Array(groups).keys()].map(i => i + 1).concat(0)) {
      const members = items.filter(item => item.cluster === group);
      if (!members.length) continue;
      const section = document.createElement('section'); section.className = 'folder-group';
      const title = document.createElement('h3'); title.textContent = `${group ? `Cluster ${group}` : 'Review'} · ${members.length} images`;
      const grid = document.createElement('div'); grid.className = 'folder-images';
      for (const item of members) {
        const card = document.createElement('div'); card.className = 'folder-image';
        const img = document.createElement('img'); img.src = `/api/organize/${session}/thumbnail/${item.id}`; img.alt = item.name; img.loading = 'lazy';
        const name = document.createElement('p'); name.textContent = item.name; name.title = item.name;
        const select = document.createElement('select'); select.setAttribute('aria-label', `Group for ${item.name}`);
        for (let index = 0; index <= groups; index++) {
          const option = document.createElement('option'); option.value = index; option.textContent = index ? `Cluster ${index}` : 'Review'; select.append(option);
        }
        select.value = item.cluster;
        select.addEventListener('change', () => { item.cluster = Number(select.value); render(); });
        card.append(img, name, select); grid.append(card);
      }
      section.append(title, grid); el('folder-grid').append(section);
    }
  }
  el('folder-run').addEventListener('click', async () => {
    if (busy || !files.length) return;
    const current = ++version;
    setBusy(true); el('folder-clear').disabled = false;
    el('folder-results').hidden = true;
    el('folder-progress').hidden = false; el('folder-progress').value = 0; el('folder-progress').max = files.length;
    try {
      // Reuse extracted features when organizing this same collection again.
      if (!session) {
        message('Preparing the image model…');
        const created = await (await api('create')).json();
        if (current !== version) { await api('discard', {}, created.session); return; }
        session = created.session;
        for (let index = 0; index < files.length; index++) {
          if (current !== version) return;
          const file = files[index];
          message(`Reading visual features · ${index + 1} / ${files.length} · ${file.name}`);
          const response = await fetch(`/api/organize/${session}/images`, {method: 'POST', headers: {'X-Image-Name': encodeURIComponent(file.webkitRelativePath || file.name)}, body: file});
          if (current !== version) return;
          if (!response.ok) {
            const error = await response.json();
            if (response.status !== 400) throw new Error(error.error);
            skipped(file.name, error.error);
          }
          el('folder-progress').value = index + 1;
        }
      }
      message('Finding visual groups…');
      const result = await (await api('cluster')).json();
      if (current !== version) return;
      items = result.items; groups = result.groups;
      render(); el('folder-results').hidden = false;
      message(result.note);
    } catch (error) {
      if (current === version) {
        message(error.message || 'Could not reach the server. Try again.', true);
        // A failed upload must restart from the beginning, not silently export a partial collection.
        const previous = session; session = null;
        if (previous) api('discard', {}, previous).catch(() => {});
      }
    } finally { if (current === version) { setBusy(false); el('folder-progress').hidden = true; } }
  });
  el('folder-export').addEventListener('click', async () => {
    if (busy || !session) return;
    const current = version;
    setBusy(true); message('Preparing organized copies…');
    try {
      const response = await api('export', {assignments: items.map(item => item.cluster)});
      const blob = await response.blob();
      if (current !== version) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a'); link.href = url; link.download = 'organized-images.zip'; document.body.append(link); link.click(); link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 60000);
      message('Download ready. Extract the ZIP to see your cluster folders. Your originals are unchanged.');
    } catch (error) { if (current === version) message(error.message, true); }
    finally { if (current === version) setBusy(false); }
  });
})();
