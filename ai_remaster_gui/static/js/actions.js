async function postJson(path, payload) {
  return await api(path, {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

function choiceDialog({ title, message, choices }) {
  return new Promise(resolve => {
    const existing = document.getElementById('choiceDialogModal');
    if (existing) existing.remove();

    const modal = document.createElement('div');
    modal.id = 'choiceDialogModal';
    modal.className = 'image-modal';
    modal.innerHTML = `
      <div class="image-modal-backdrop"></div>
      <div class="prompt-modal-panel choice-dialog-panel" role="dialog" aria-modal="true" aria-labelledby="choiceDialogTitle">
        <div class="image-modal-heading">
          <strong id="choiceDialogTitle"></strong>
        </div>
        <p id="choiceDialogMessage" class="choice-dialog-message"></p>
        <div id="choiceDialogButtons" class="choice-dialog-buttons"></div>
      </div>
    `;

    const finish = value => {
      document.removeEventListener('keydown', onKeyDown);
      modal.remove();
      resolve(value);
    };
    const onKeyDown = event => {
      if (event.key === 'Escape') finish(null);
    };

    modal.querySelector('#choiceDialogTitle').textContent = title || 'Confirm';
    modal.querySelector('#choiceDialogMessage').textContent = message || '';
    const buttons = modal.querySelector('#choiceDialogButtons');
    choices.forEach(choice => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = choice.label;
      if (choice.className) button.className = choice.className;
      button.onclick = () => finish(choice.value);
      buttons.appendChild(button);
    });

    modal.querySelector('.image-modal-backdrop').onclick = () => finish(null);
    document.addEventListener('keydown', onKeyDown);
    document.body.appendChild(modal);
    // Focus the choice marked default (Enter picks it), else Cancel, else the first.
    const focusChoice = choices.find(choice => choice.default) || choices.find(choice => choice.value === null);
    const initial = focusChoice ? buttons.children[choices.indexOf(focusChoice)] : buttons.firstElementChild;
    if (initial) initial.focus();
  });
}

async function redrawWithState(nextState, snap, forceSignature = false) {
  state = nextState || await api(stateUrl());
  pruneSelected();
  draw(false);
  if (forceSignature) lastRenderSignature = renderSignature();
  restoreScrollState(snap);
}

async function scrubShot(manifest, index, time, frame = null) {
  const snap = captureScrollState();
  const payload = { manifest, index, time };
  if (frame !== null && frame !== undefined && Number.isFinite(Number(frame))) payload.frame = Math.max(0, Math.round(Number(frame)));
  const result = await postJson('/api/shot-scrub', payload);
  if (!result.ok) return alert(result.error || 'Could not update shot frame');

  await refreshReferenceRowFromState(result.state, index);
  restoreScrollState(snap);
}

async function refreshReferenceRowFromState(nextState, index) {
  state = nextState || await api(stateUrl());
  pruneSelected();
  refreshShotRows('references', [index]);
  updateRunLogs();
  lastRenderSignature = renderSignature();
}

async function saveShotPrompt(manifest, index, prompt, reference_index = 0) {
  const result = await postJson('/api/shot-prompt', { manifest, index, prompt, reference_index });
  if (!result.ok) return alert(result.error || 'Could not save prompt');

  state = await api(stateUrl());
}

async function saveOutpaintChunk(index) {
  const snap = captureScrollState();
  const payload = outpaintChunkForm(index);
  const result = await postJson('/api/outpaint-chunk', payload);
  if (!result.ok) return alert(result.error || 'Could not save chunk');

  if (result.state) {
    state = result.state;
    draw(false);
    lastRenderSignature = renderSignature();
    lastOutpaintVisualSignature = outpaintVisualSignature();
    restoreScrollState(snap);
    return;
  }

  await redrawWithState(result.state, snap);
}

function outpaintChunkForm(index) {
  const customCheckbox = document.getElementById(`chunkCustom_${index}`);
  const autoStartGuideCheckbox = document.getElementById(`chunkAutoStartGuide_${index}`);
  const offsetOverrideCheckbox = document.getElementById(`chunkOffsetOverride_${index}`);
  return {
    index,
    seed: document.getElementById(`chunkSeed_${index}`).value,
    custom_length: !!(customCheckbox && customCheckbox.checked),
    custom_seconds: outpaintChunkCustomSeconds(index),
    offset_x: document.getElementById(`chunkOffset_x_${index}`)?.value || '0',
    offset_y: document.getElementById(`chunkOffset_y_${index}`)?.value || '0',
    offset_override: !!(offsetOverrideCheckbox && offsetOverrideCheckbox.checked),
    auto_start_guide: autoStartGuideCheckbox ? !!autoStartGuideCheckbox.checked : true,
    prompt_suffix: document.getElementById(`chunkPrompt_${index}`).value,
    negative_suffix: document.getElementById(`chunkNegative_${index}`).value,
  };
}

function openImageModal(src, title) {
  let modal = document.getElementById('imageModal');
  if (!modal) {
    modal = document.createElement('div');
    modal.id = 'imageModal';
    modal.className = 'image-modal hidden';
    modal.innerHTML = `
      <div class="image-modal-backdrop" onclick="closeImageModal()"></div>
      <div class="image-modal-panel">
        <div class="image-modal-heading">
          <strong id="imageModalTitle"></strong>
          <button type="button" onclick="closeImageModal()" aria-label="Close image preview">Close</button>
        </div>
        <img id="imageModalImg" alt="">
      </div>
    `;
    document.body.appendChild(modal);
  }

  document.getElementById('imageModalTitle').textContent = title || 'Image preview';
  document.getElementById('imageModalImg').src = src;
  modal.classList.remove('hidden');
}

function closeImageModal() {
  const modal = document.getElementById('imageModal');
  if (!modal) return;
  modal.classList.add('hidden');
  const img = document.getElementById('imageModalImg');
  if (img) img.removeAttribute('src');
}

const outpaintMaskEditor = {
  drawing: false,
  subtract: false,
  brushSize: 28,
  lastPoint: null,
};

function ensureOutpaintMaskModal() {
  if (document.getElementById('outpaintMaskModal')) return;
  const modal = document.createElement('div');
  modal.id = 'outpaintMaskModal';
  modal.className = 'image-modal hidden';
  modal.innerHTML = `
    <div class="image-modal-backdrop" onclick="closeOutpaintMaskEditor()"></div>
    <div class="outpaint-mask-panel">
      <div class="image-modal-heading">
        <strong>Custom Outpaint Mask</strong>
        <button type="button" onclick="closeOutpaintMaskEditor()">Close</button>
      </div>
      <p class="shot-empty">Paint over source pixels that <span id="outpaintMaskModelName">${outpaintModelName()}</span> should regenerate on every frame. The existing hatched border is already outpainted and does not need painting.</p>
      <div class="outpaint-mask-layout">
        <div class="outpaint-mask-canvas-wrap">
          <canvas id="outpaintMaskImageCanvas"></canvas>
          <canvas id="outpaintMaskPaintCanvas"></canvas>
        </div>
        <aside>
          <div class="reference-tool-grid">
            <button id="outpaintMaskAdd" class="reference-tool-button active" type="button" title="Paint mask" onclick="setOutpaintMaskTool(false)">${referenceIcon('brush-add')}</button>
            <button id="outpaintMaskSubtract" class="reference-tool-button" type="button" title="Erase mask" onclick="setOutpaintMaskTool(true)">${referenceIcon('brush-subtract')}</button>
            <button class="reference-tool-button" type="button" title="Clear painted mask" onclick="resetOutpaintMaskCanvas()">${referenceIcon('clear')}</button>
          </div>
          <label>Brush size</label>
          <input id="outpaintMaskBrushSize" type="range" min="2" max="180" value="28" oninput="outpaintMaskEditor.brushSize=Number(this.value)">
          <div class="actions">
            <button class="primary" type="button" onclick="saveOutpaintMask()">Save Mask</button>
          </div>
          <div id="outpaintMaskStatus" class="shot-empty"></div>
        </aside>
      </div>
    </div>
  `;
  document.body.appendChild(modal);
  const wrap = modal.querySelector('.outpaint-mask-canvas-wrap');
  wrap.addEventListener('pointerdown', event => {
    if (event.button !== 0) return;
    outpaintMaskEditor.drawing = true;
    outpaintMaskEditor.lastPoint = null;
    drawOutpaintMaskPoint(event);
    wrap.setPointerCapture?.(event.pointerId);
  });
  wrap.addEventListener('pointermove', event => {
    if (outpaintMaskEditor.drawing && (event.buttons & 1)) drawOutpaintMaskPoint(event);
  });
  window.addEventListener('pointerup', () => {
    outpaintMaskEditor.drawing = false;
    outpaintMaskEditor.lastPoint = null;
  });
}

async function openOutpaintMaskEditor() {
  const preview = document.getElementById('aspectPreviewImg');
  if (!preview || !preview.src) return alert('Choose source material before editing the outpaint mask.');
  ensureOutpaintMaskModal();
  // The modal is built once; keep its model name in step with the current selection.
  document.getElementById('outpaintMaskModelName').textContent = outpaintModelName();
  const modal = document.getElementById('outpaintMaskModal');
  const imageCanvas = document.getElementById('outpaintMaskImageCanvas');
  const paintCanvas = document.getElementById('outpaintMaskPaintCanvas');
  const image = new Image();
  image.onload = async () => {
    const scale = Math.min(1, 1400 / Math.max(image.naturalWidth, image.naturalHeight));
    const width = Math.max(1, Math.round(image.naturalWidth * scale));
    const height = Math.max(1, Math.round(image.naturalHeight * scale));
    for (const canvas of [imageCanvas, paintCanvas]) {
      canvas.width = width;
      canvas.height = height;
      canvas.style.aspectRatio = `${width}/${height}`;
    }
    imageCanvas.getContext('2d').drawImage(image, 0, 0, width, height);
    paintCanvas.getContext('2d').clearRect(0, 0, width, height);
    const maskState = state.custom_outpaint_mask || {};
    if (maskState.exists && maskState.path) {
      const mask = new Image();
      mask.onload = () => {
        const scratch = document.createElement('canvas');
        scratch.width = width;
        scratch.height = height;
        const scratchCtx = scratch.getContext('2d');
        scratchCtx.drawImage(mask, 0, 0, width, height);
        const pixels = scratchCtx.getImageData(0, 0, width, height);
        for (let i = 0; i < pixels.data.length; i += 4) {
          const selected = pixels.data[i] >= 16;
          pixels.data[i] = 224;
          pixels.data[i + 1] = 92;
          pixels.data[i + 2] = 73;
          pixels.data[i + 3] = selected ? 156 : 0;
        }
        paintCanvas.getContext('2d').putImageData(pixels, 0, 0);
      };
      mask.src = media(maskState.path) + '&t=' + (maskState.mtime || Date.now());
    }
  };
  image.src = preview.src;
  modal.classList.remove('hidden');
  setOutpaintMaskTool(false);
}

function closeOutpaintMaskEditor() {
  document.getElementById('outpaintMaskModal')?.classList.add('hidden');
}

function setOutpaintMaskTool(subtract) {
  outpaintMaskEditor.subtract = !!subtract;
  document.getElementById('outpaintMaskAdd')?.classList.toggle('active', !subtract);
  document.getElementById('outpaintMaskSubtract')?.classList.toggle('active', !!subtract);
}

function drawOutpaintMaskPoint(event) {
  const canvas = document.getElementById('outpaintMaskPaintCanvas');
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  const point = {
    x: (event.clientX - rect.left) * canvas.width / rect.width,
    y: (event.clientY - rect.top) * canvas.height / rect.height,
  };
  const ctx = canvas.getContext('2d');
  const last = outpaintMaskEditor.lastPoint || point;
  ctx.save();
  ctx.globalCompositeOperation = outpaintMaskEditor.subtract ? 'destination-out' : 'source-over';
  ctx.strokeStyle = 'rgba(224,92,73,.62)';
  ctx.fillStyle = 'rgba(224,92,73,.62)';
  ctx.lineWidth = outpaintMaskEditor.brushSize;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(last.x, last.y);
  ctx.lineTo(point.x, point.y);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(point.x, point.y, outpaintMaskEditor.brushSize / 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  outpaintMaskEditor.lastPoint = point;
}

function resetOutpaintMaskCanvas() {
  const canvas = document.getElementById('outpaintMaskPaintCanvas');
  canvas?.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
}

async function saveOutpaintMask() {
  const canvas = document.getElementById('outpaintMaskPaintCanvas');
  const status = document.getElementById('outpaintMaskStatus');
  if (!canvas) return;
  if (status) status.textContent = 'Saving mask...';
  const result = await postJson('/api/outpaint-custom-mask-save', { image: canvas.toDataURL('image/png') });
  if (!result.ok) {
    if (status) status.textContent = result.error || 'Could not save mask.';
    return;
  }
  state = result.state || state;
  closeOutpaintMaskEditor();
  draw(false);
  lastRenderSignature = renderSignature();
}

async function clearOutpaintMask() {
  const result = await postJson('/api/outpaint-custom-mask-clear', {});
  if (!result.ok) return alert(result.error || 'Could not clear custom mask.');
  state = result.state || state;
  draw(false);
  lastRenderSignature = renderSignature();
}

const referenceEditor = {
  mode: 'reference',
  manifest: '',
  index: -1,
  referenceIndex: 0,
  item: null,
  chunkIndex: -1,
  guideIndex: -1,
  row: null,
  guide: null,
  guideSourcePath: '',
  engine: 'qwen',
  tool: 'brush-add',
  brushSize: 28,
  sampledColor: '',
  sampledColorSource: '',
  samPoints: [],
  drawing: false,
  preview: '',
  previewPollTimer: null,
  previewPollStartedAt: 0,
  imageSrc: '',
  fullCanvas: null,
  imageScale: 1,
  paintStrokes: 0,
  paintUndo: [],
  lastPaintPoint: null,
  recolourSourceRgb: null,
  recolourSourceRgbFull: null,
  recolourStroke: null,
};

function openReferenceEditor(manifest, index, referenceIndex = 0) {
  const rows = (state.shot_views && state.shot_views.references) || [];
  const row = rows[index];
  // Each of a shot's references is edited on its own; reference 1 is the shot row itself.
  const item = row && ((row.reference_items || [])[referenceIndex] || (referenceIndex === 0 ? row : null));
  if (!row || !item || !item.color_reference) return;
  referenceEditor.mode = 'reference';
  referenceEditor.manifest = manifest;
  referenceEditor.index = index;
  referenceEditor.referenceIndex = referenceIndex;
  referenceEditor.item = item;
  referenceEditor.chunkIndex = -1;
  referenceEditor.guideIndex = -1;
  referenceEditor.row = row;
  referenceEditor.guide = null;
  referenceEditor.guideSourcePath = '';
  referenceEditor.preview = '';
  referenceEditor.samPoints = [];
  ensureReferenceEditorModal();
  document.getElementById('referenceEditTitle').textContent = referenceIndex
    ? `Shot ${index + 1} Reference ${referenceIndex + 1} Editor`
    : `Shot ${index + 1} Reference Editor`;
  document.getElementById('referenceEditInstruction').value = item.prompt || row.prompt || '';
  clearReferenceSample();
  document.getElementById('referenceEditPreview').innerHTML = missingImage('No preview yet');
  document.getElementById('referenceEditRecent').innerHTML = referenceRecentHtml(row);
  setReferenceEditEngine('qwen');
  document.getElementById('referenceEditModal').classList.remove('hidden');
  setReferenceTool(referenceEditor.tool);
  loadReferenceEditorImage(media(item.color_reference) + '&t=' + (item.color_reference_mtime || Date.now()));
}

async function openGuideEditor(chunkIndex, guideIndex, fallbackPath = '') {
  const rows = (state.outpaint_chunks && state.outpaint_chunks.rows) || [];
  const row = rows.find(item => Number(item.index) === Number(chunkIndex));
  const guide = row && (row.guides || [])[guideIndex];
  if (!row || !guide) return;
  let srcPath = guide.image_exists ? guide.image : (guide.source_preview || fallbackPath);
  if (!srcPath) {
    const frameIdx = Number(guide.frame_idx || 0);
    const result = await api(`/api/outpaint-guide-preview?chunk_index=${chunkIndex}&frame_idx=${frameIdx}`);
    srcPath = (result && result.preview) || guide.image;
    if (result && result.preview) guide.source_preview = result.preview;
  }
  if (!srcPath) return alert('Guide preview is still loading.');
  referenceEditor.mode = 'guide';
  referenceEditor.manifest = '';
  referenceEditor.index = -1;
  referenceEditor.referenceIndex = 0;
  referenceEditor.item = null;
  referenceEditor.chunkIndex = chunkIndex;
  referenceEditor.guideIndex = guideIndex;
  referenceEditor.row = row;
  referenceEditor.guide = guide;
  referenceEditor.guideSourcePath = srcPath;
  referenceEditor.preview = '';
  referenceEditor.samPoints = [];
  ensureReferenceEditorModal();
  document.getElementById('referenceEditTitle').textContent = `Chunk ${chunkIndex + 1} Guide ${guideIndex + 1} Editor`;
  document.getElementById('referenceEditInstruction').value = GUIDE_EDIT_PROMPT;
  clearReferenceSample();
  document.getElementById('referenceEditPreview').innerHTML = missingImage('No preview yet');
  document.getElementById('referenceEditRecent').innerHTML = guideRecentHtml(row, guideIndex);
  setReferenceEditEngine(settings('outpaint').guide_edit_method || 'qwen');
  document.getElementById('referenceEditModal').classList.remove('hidden');
  setReferenceTool(referenceEditor.tool);
  loadReferenceEditorImage(media(srcPath) + '&t=' + (guide.image_mtime || Date.now()));
}

function referenceIcon(name) {
  const common = 'viewBox="0 0 24 24" aria-hidden="true" focusable="false"';
  const plus = '<path d="M18 15v6M15 18h6"/>';
  const minus = '<path d="M15 18h6"/>';
  const icons = {
    'sam-add': `<svg ${common}><path d="M12 3v3M12 18v3M3 12h3M18 12h3"/><circle cx="12" cy="12" r="5"/><path d="M9.5 12h5M12 9.5v5"/>${plus}</svg>`,
    'sam-subtract': `<svg ${common}><path d="M12 3v3M12 18v3M3 12h3M18 12h3"/><circle cx="12" cy="12" r="5"/><path d="M9.5 12h5"/>${minus}</svg>`,
    'brush-add': `<svg ${common}><path d="M14 4l6 6-8.5 8.5c-1.2 1.2-3.1 1.2-4.2 0l-1.8-1.8c-1.2-1.2-1.2-3.1 0-4.2L14 4z"/><path d="M13 5l6 6"/><path d="M4 20c1.7.2 3-.2 4-1.2"/>${plus}</svg>`,
    'brush-subtract': `<svg ${common}><path d="M14 4l6 6-8.5 8.5c-1.2 1.2-3.1 1.2-4.2 0l-1.8-1.8c-1.2-1.2-1.2-3.1 0-4.2L14 4z"/><path d="M13 5l6 6"/><path d="M4 20c1.7.2 3-.2 4-1.2"/>${minus}</svg>`,
    wand: `<svg ${common}><path d="M4 20l10-10"/><path d="M13 5l1 3 3 1-3 1-1 3-1-3-3-1 3-1 1-3z"/><path d="M18 3v3M20 5h-4M6 5v2M7 6H5"/></svg>`,
    dropper: `<svg ${common}><path d="M14 5l5 5"/><path d="M11 8l5 5-7.5 7.5H4v-4.5L11 8z"/><path d="M13 6l2-2c.8-.8 2.2-.8 3 0l2 2c.8.8.8 2.2 0 3l-2 2"/></svg>`,
    rehue: `<svg ${common}><path d="M12 4l5 5-7 7c-1 1-2.6 1-3.6 0l-1.4-1.4c-1-1-1-2.6 0-3.6L12 4z"/><path d="M11 5l5 5"/><path d="M17.5 14a3.5 3.5 0 1 1-2.5 1"/><path d="M15 13.5h3v3"/></svg>`,
    recolour: `<svg ${common}><path d="M12 4l5 5-7 7c-1 1-2.6 1-3.6 0l-1.4-1.4c-1-1-1-2.6 0-3.6L12 4z"/><path d="M11 5l5 5"/><path d="M19 13.5c1.1 1.5 1.8 2.6 1.8 3.5a1.8 1.8 0 0 1-3.6 0c0-.9.7-2 1.8-3.5z"/></svg>`,
    clear: `<svg ${common}><path d="M4 7h16"/><path d="M9 7V4h6v3"/><path d="M7 7l1 13h8l1-13"/><path d="M10 11v5M14 11v5"/></svg>`,
    invert: `<svg ${common}><circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 0 0 16z"/></svg>`,
  };
  return icons[name] || '';
}

function referenceToolButton(tool, label) {
  return `<button class="reference-tool-button" type="button" data-tool="${tool}" title="${label}" aria-label="${label}" onclick="setReferenceTool('${tool}')">${referenceIcon(tool)}<span class="sr-only">${label}</span></button>`;
}

function referenceMaskActionButton(action, icon, label) {
  return `<button class="reference-tool-button" type="button" title="${label}" aria-label="${label}" onclick="${action}">${referenceIcon(icon)}<span class="sr-only">${label}</span></button>`;
}

function ensureReferenceEditorModal() {
  if (document.getElementById('referenceEditModal')) return;
  const modal = document.createElement('div');
  modal.id = 'referenceEditModal';
  modal.className = 'image-modal hidden';
  modal.innerHTML = `
    <div class="image-modal-backdrop" onclick="closeReferenceEditor()"></div>
    <div class="reference-editor-panel">
      <div class="image-modal-heading">
        <strong id="referenceEditTitle"></strong>
        <button type="button" onclick="closeReferenceEditor()">Close</button>
      </div>
      <div class="reference-editor-layout">
        <div class="reference-canvas-wrap">
          <canvas id="referenceImageCanvas"></canvas>
          <canvas id="referenceMaskCanvas"></canvas>
        </div>
        <aside class="reference-editor-tools">
          <label>Instruction</label>
          <textarea id="referenceEditInstruction" placeholder="make the selected coat green"></textarea>
          <div class="reference-tool-grid">
            ${referenceToolButton('sam-add', 'SAM2 add to mask')}
            ${referenceToolButton('brush-add', 'Brush add to mask')}
            ${referenceToolButton('wand', 'Magic wand selection')}
            ${referenceToolButton('sam-subtract', 'SAM2 subtract from mask')}
            ${referenceToolButton('brush-subtract', 'Brush subtract from mask')}
            ${referenceToolButton('rehue', 'ReHue brush (change hue, keep brightness)')}
            ${referenceToolButton('recolour', 'ReColor brush (replace sampled colour and value)')}
          </div>
          <label>Brush size</label>
          <input id="referenceBrushSize" type="range" min="4" max="120" value="28" oninput="referenceEditor.brushSize=Number(this.value)">
          <div class="reference-mask-actions">
            ${referenceMaskActionButton('clearReferenceMask()', 'clear', 'Clear mask')}
            ${referenceMaskActionButton('invertReferenceMask()', 'invert', 'Invert mask')}
          </div>
          <div class="sample-row">
            <label id="referenceColorButton" class="reference-color-button">
              <span id="referenceSampleSwatch"></span>
              <span id="referenceEditSample">Current color: none</span>
              <input id="referenceColorPicker" class="reference-color-picker" type="color" value="#808080" aria-label="Choose colour" oninput="chooseReferenceColor(this.value,false)" onchange="chooseReferenceColor(this.value,true)">
            </label>
            ${referenceToolButton('dropper', 'Sample colour')}
          </div>
          <div class="actions">
            <button type="button" onclick="undoReferencePaint()">Undo stroke</button>
            <button type="button" onclick="discardReferencePaint()">Discard paint</button>
            <button class="primary" type="button" onclick="saveReferencePaint()">Save paint</button>
          </div>
          <label>Recent reference images</label>
          <div id="referenceEditRecent" class="recent-reference-strip"></div>
          <div id="referenceEditEngineRow" class="hidden">
            <label for="referenceEditEngine">Edit with</label>
            <select id="referenceEditEngine" onchange="setReferenceEditEngine(this.value)">
              <option value="qwen">Qwen 2511 (local)</option>
              <option value="qwen21">Qwen-Image-2.1 (local, non-commercial)</option>
              <option value="openai">OpenAI Cloud Editing</option>
            </select>
            <div id="referenceEditEngineWarning" class="hidden">${qwen21LicenseWarning('guide frames')}</div>
          </div>
          <div class="actions">
            <button id="referenceEditApply" class="primary" type="button" onclick="submitReferenceEditPreview()">Apply with Qwen</button>
            <button type="button" onclick="acceptReferenceEditPreview()">Accept</button>
            <button type="button" onclick="revertReferenceEdit()">Revert</button>
          </div>
          <div id="referenceEditStatus" class="shot-empty"></div>
          <label>Preview</label>
          <div id="referenceEditPreview"></div>
        </aside>
      </div>
    </div>
  `;
  document.body.appendChild(modal);
  wireReferenceEditorCanvas();
}

function referenceRecentHtml(row) {
  const paths = row.recent_color_references || [];
  if (!paths.length) return '<p class="shot-empty">No nearby colour references yet.</p>';
  return paths.map(path => `<img src="${media(path)}" alt="" title="${esc(path)}" onclick="sampleReferenceImageColor(event,this)">`).join('');
}

function guideRecentHtml(row, guideIndex) {
  const guides = (row.guides || []).filter((guide, index) => index !== guideIndex);
  const paths = guides.map(guide => guide.image_exists ? guide.image : guide.source_preview).filter(Boolean);
  if (!paths.length) return '<p class="shot-empty">No nearby guide previews yet.</p>';
  return paths.map(path => `<img src="${media(path)}" alt="" title="${esc(path)}" onclick="sampleReferenceImageColor(event,this)">`).join('');
}

function closeReferenceEditor() {
  if (referenceEditor.paintStrokes && !confirm('Discard your unsaved recolour strokes?')) return;
  referenceEditor.paintStrokes = 0;
  referenceEditor.paintUndo = [];
  stopReferencePreviewPolling();
  const modal = document.getElementById('referenceEditModal');
  if (modal) modal.classList.add('hidden');
}

function stopReferencePreviewPolling() {
  if (referenceEditor.previewPollTimer) {
    clearTimeout(referenceEditor.previewPollTimer);
    referenceEditor.previewPollTimer = null;
  }
}

function loadReferenceEditorImage(src) {
  referenceEditor.imageSrc = src;
  const img = new Image();
  img.onload = () => {
    const imageCanvas = document.getElementById('referenceImageCanvas');
    const maskCanvas = document.getElementById('referenceMaskCanvas');
    const maxSide = 1400;
    const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
    const w = Math.max(1, Math.round(img.naturalWidth * scale));
    const h = Math.max(1, Math.round(img.naturalHeight * scale));
    for (const canvas of [imageCanvas, maskCanvas]) {
      canvas.width = w;
      canvas.height = h;
      canvas.style.aspectRatio = `${w}/${h}`;
    }
    imageCanvas.getContext('2d').drawImage(img, 0, 0, w, h);
    // Recolour strokes are painted onto a full-resolution copy too, so saving
    // never downscales the reference to the display canvas size.
    const full = document.createElement('canvas');
    full.width = img.naturalWidth;
    full.height = img.naturalHeight;
    full.getContext('2d').drawImage(img, 0, 0);
    referenceEditor.fullCanvas = full;
    referenceEditor.imageScale = w / img.naturalWidth;
    referenceEditor.paintStrokes = 0;
    referenceEditor.paintUndo = [];
    referenceEditor.lastPaintPoint = null;
    referenceEditor.recolourStroke = null;
    referenceEditor.recolourSourceRgb = null;
    referenceEditor.recolourSourceRgbFull = null;
    clearReferenceMask();
  };
  img.src = src;
}

function wireReferenceEditorCanvas() {
  const wrap = document.querySelector('.reference-canvas-wrap');
  wrap.addEventListener('pointerdown', event => {
    if (event.button !== 0) return;
    if (referencePaintToolNeedsColour(referenceEditor.tool) && referenceEditor.sampledColor) {
      pushReferencePaintUndo();
      if (referenceEditor.tool === 'recolour') beginReferenceRecolourStroke();
    }
    referenceEditor.recolourSourceRgb = null;
    referenceEditor.recolourSourceRgbFull = null;
    referenceEditor.lastPaintPoint = null;
    referenceEditor.drawing = true;
    handleReferenceCanvasPoint(event);
  });
  wrap.addEventListener('pointermove', event => {
    if (!referenceEditor.drawing) return;
    if ((event.buttons & 1) === 0) return;
    if (!referenceEditor.tool.startsWith('brush') && !referencePaintToolNeedsColour(referenceEditor.tool)) return;
    handleReferenceCanvasPoint(event);
  });
  window.addEventListener('pointerup', () => {
    referenceEditor.drawing = false;
    referenceEditor.lastPaintPoint = null;
    referenceEditor.recolourSourceRgb = null;
    referenceEditor.recolourSourceRgbFull = null;
    referenceEditor.recolourStroke = null;
  });
}

function setReferenceTool(tool) {
  referenceEditor.tool = tool;
  document.querySelectorAll('.reference-tool-button[data-tool]').forEach(button => {
    button.classList.toggle('active', button.dataset.tool === tool);
  });
  const labels = {
    'sam-add': 'SAM2 add to mask',
    'sam-subtract': 'SAM2 subtract from mask',
    'brush-add': 'Brush add to mask',
    'brush-subtract': 'Brush subtract from mask',
    wand: 'Magic wand selection',
    dropper: 'Sample colour',
    rehue: 'ReHue brush',
    recolour: 'ReColor brush',
  };
  if (referencePaintToolNeedsColour(tool) && !referenceEditor.sampledColor) {
    const status = document.getElementById('referenceEditStatus');
    if (status) status.textContent = `${labels[tool] || 'Colour brush'}: choose a colour first with the picker, dropper, or a recent image.`;
    return;
  }
  const status = document.getElementById('referenceEditStatus');
  if (status) status.textContent = `Tool: ${labels[tool] || tool}`;
}

function referenceCanvasPoint(event) {
  const canvas = document.getElementById('referenceMaskCanvas');
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(canvas.width, (event.clientX - rect.left) * canvas.width / rect.width)),
    y: Math.max(0, Math.min(canvas.height, (event.clientY - rect.top) * canvas.height / rect.height)),
  };
}

function handleReferenceCanvasPoint(event) {
  const point = referenceCanvasPoint(event);
  if (referenceEditor.tool === 'dropper') return sampleActiveReferenceColor(point.x, point.y);
  if (referenceEditor.tool === 'wand') return wandReferenceMask(point.x, point.y, 34);
  if (referenceEditor.tool === 'sam-add' || referenceEditor.tool === 'sam-subtract') return requestReferenceSamMask(point);
  if (referenceEditor.tool === 'rehue') return paintReferenceRehue(point.x, point.y);
  if (referenceEditor.tool === 'recolour') return paintReferenceRecolour(point.x, point.y);
  drawReferenceBrush(point.x, point.y, referenceEditor.tool === 'brush-subtract');
}

function referencePaintToolNeedsColour(tool) {
  return tool === 'rehue' || tool === 'recolour';
}

function drawReferenceBrush(x, y, subtract) {
  const ctx = document.getElementById('referenceMaskCanvas').getContext('2d');
  ctx.save();
  ctx.globalCompositeOperation = subtract ? 'destination-out' : 'source-over';
  ctx.fillStyle = 'rgba(45,143,125,.58)';
  ctx.beginPath();
  ctx.arc(x, y, referenceEditor.brushSize / 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function clearReferenceMask() {
  const canvas = document.getElementById('referenceMaskCanvas');
  if (!canvas) return;
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
}

function invertReferenceMask() {
  const canvas = document.getElementById('referenceMaskCanvas');
  const ctx = canvas.getContext('2d');
  const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
  for (let i = 0; i < data.data.length; i += 4) {
    const on = data.data[i + 3] > 0;
    data.data[i] = 45;
    data.data[i + 1] = 143;
    data.data[i + 2] = 125;
    data.data[i + 3] = on ? 0 : 148;
  }
  ctx.putImageData(data, 0, 0);
}

function sampleActiveReferenceColor(x, y) {
  const canvas = document.getElementById('referenceImageCanvas');
  const data = canvas.getContext('2d').getImageData(Math.floor(x), Math.floor(y), 1, 1).data;
  setReferenceSample(rgbToHex(data[0], data[1], data[2]), true, 'sampled');
}

function sampleReferenceImageColor(event, img) {
  const rect = img.getBoundingClientRect();
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth || img.width;
  canvas.height = img.naturalHeight || img.height;
  const ctx = canvas.getContext('2d');
  try {
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const x = Math.floor((event.clientX - rect.left) * canvas.width / rect.width);
    const y = Math.floor((event.clientY - rect.top) * canvas.height / rect.height);
    const data = ctx.getImageData(x, y, 1, 1).data;
    setReferenceSample(rgbToHex(data[0], data[1], data[2]), true, 'sampled');
  } catch {
    document.getElementById('referenceEditStatus').textContent = 'Could not sample that image.';
  }
}

function clearReferenceSample() {
  referenceEditor.sampledColor = '';
  referenceEditor.sampledColorSource = '';
  const sample = document.getElementById('referenceEditSample');
  const swatch = document.getElementById('referenceSampleSwatch');
  const picker = document.getElementById('referenceColorPicker');
  if (sample) sample.textContent = 'Current color: none';
  if (swatch) swatch.style.background = '#0b0e10';
  if (picker) picker.value = '#808080';
}

function setReferenceSample(hex, appendInstruction = true, source = 'chosen') {
  const rgb = hexToRgb(hex);
  if (!rgb) return;
  const normalized = rgbToHex(rgb[0], rgb[1], rgb[2]);
  referenceEditor.sampledColor = normalized;
  referenceEditor.sampledColorSource = source;
  document.getElementById('referenceEditSample').textContent = `Current color: ${normalized} (${source})`;
  document.getElementById('referenceSampleSwatch').style.background = normalized;
  const picker = document.getElementById('referenceColorPicker');
  if (picker && picker.value.toLowerCase() !== normalized) picker.value = normalized;
  const instruction = document.getElementById('referenceEditInstruction');
  if (appendInstruction && instruction && !instruction.value.toLowerCase().includes(normalized)) {
    instruction.value = `${instruction.value.trim()} use ${normalized}`.trim();
  }
}

function chooseReferenceColor(hex, commit = true) {
  setReferenceSample(hex, commit, 'chosen');
}

function rgbToHex(r, g, b) {
  return '#' + [r, g, b].map(v => Math.max(0, Math.min(255, v)).toString(16).padStart(2, '0')).join('');
}

function hexToRgb(hex) {
  const match = /^#?([0-9a-f]{6})$/i.exec(hex || '');
  if (!match) return null;
  const value = parseInt(match[1], 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

function colourLuminance(r, g, b) {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

// Shift a colour to a target luminance while keeping its hue, desaturating
// towards the luminance grey when a channel would clip (SetLum from the
// standard "Color" blend mode).
function setColourLuminance(rgb, lum) {
  const shift = lum - colourLuminance(rgb[0], rgb[1], rgb[2]);
  let out = [rgb[0] + shift, rgb[1] + shift, rgb[2] + shift];
  const lo = Math.min(...out);
  const hi = Math.max(...out);
  if (lo < 0) out = out.map(v => lum + (v - lum) * lum / (lum - lo));
  if (hi > 255) out = out.map(v => lum + (v - lum) * (255 - lum) / (hi - lum));
  return out.map(v => Math.round(Math.max(0, Math.min(255, v))));
}

let referenceRecolourSpec = { hex: '', spec: null };
let referenceRehueLut = { hex: '', lut: null };

function recolourSpecFor(hex) {
  if (referenceRecolourSpec.hex === hex && referenceRecolourSpec.spec) return referenceRecolourSpec.spec;
  const rgb = hexToRgb(hex);
  if (!rgb) return null;
  const spec = { rgb, luminance: colourLuminance(rgb[0], rgb[1], rgb[2]) };
  referenceRecolourSpec = { hex, spec };
  return spec;
}

function rehueLutFor(hex) {
  if (referenceRehueLut.hex === hex && referenceRehueLut.lut) return referenceRehueLut.lut;
  const rgb = hexToRgb(hex);
  if (!rgb) return null;
  const lut = new Array(256);
  for (let lum = 0; lum < 256; lum++) lut[lum] = setColourLuminance(rgb, lum);
  referenceRehueLut = { hex, lut };
  return lut;
}

function beginReferenceRecolourStroke() {
  const snapshot = referenceEditor.paintUndo[referenceEditor.paintUndo.length - 1] || {};
  referenceEditor.recolourStroke = {
    states: new WeakMap(),
    displayOriginal: snapshot.display || null,
    fullOriginal: snapshot.full || null,
  };
}

function imageDataPixel(imageData, x, y) {
  if (!imageData) return null;
  const px = Math.max(0, Math.min(imageData.width - 1, Math.floor(x)));
  const py = Math.max(0, Math.min(imageData.height - 1, Math.floor(y)));
  const i = (py * imageData.width + px) * 4;
  return [imageData.data[i], imageData.data[i + 1], imageData.data[i + 2]];
}

function recolourCanvasState(ctx, originalImageData) {
  if (!referenceEditor.recolourStroke) beginReferenceRecolourStroke();
  const stroke = referenceEditor.recolourStroke;
  let state = stroke.states.get(ctx.canvas);
  const width = ctx.canvas.width;
  const height = ctx.canvas.height;
  if (!state || state.width !== width || state.height !== height) {
    state = {
      width,
      height,
      original: originalImageData || ctx.getImageData(0, 0, width, height),
      alpha: new Float32Array(width * height),
    };
    stroke.states.set(ctx.canvas, state);
  }
  return state;
}

function paintReferenceRehue(x, y) {
  const status = document.getElementById('referenceEditStatus');
  if (!referenceEditor.sampledColor) {
    if (status) status.textContent = 'ReHue brush: choose a colour first with the picker, dropper, or a recent image.';
    return;
  }
  const lut = rehueLutFor(referenceEditor.sampledColor);
  if (!lut) return;
  const radius = referenceEditor.brushSize / 2;
  const last = referenceEditor.lastPaintPoint;
  const points = [];
  if (last) {
    const dist = Math.hypot(x - last.x, y - last.y);
    const step = Math.max(1, radius * 0.45);
    for (let d = step; d < dist; d += step) {
      points.push({ x: last.x + (x - last.x) * d / dist, y: last.y + (y - last.y) * d / dist });
    }
  }
  points.push({ x, y });
  const display = document.getElementById('referenceImageCanvas').getContext('2d');
  const full = referenceEditor.fullCanvas;
  const scale = referenceEditor.imageScale || 1;
  for (const point of points) {
    applyRehueStamp(display, point.x, point.y, radius, lut);
    if (full && scale !== 1) applyRehueStamp(full.getContext('2d'), point.x / scale, point.y / scale, radius / scale, lut);
  }
  referenceEditor.lastPaintPoint = { x, y };
  if (status) status.textContent = `ReHue painting with ${referenceEditor.sampledColor}. Save paint keeps it, Undo removes the last stroke.`;
}

// Original hue-only behaviour: replace hue/saturation with the chosen colour
// while preserving each pixel's luminance.
function applyRehueStamp(ctx, cx, cy, radius, lut) {
  const x0 = Math.max(0, Math.floor(cx - radius - 1));
  const y0 = Math.max(0, Math.floor(cy - radius - 1));
  const x1 = Math.min(ctx.canvas.width, Math.ceil(cx + radius + 1));
  const y1 = Math.min(ctx.canvas.height, Math.ceil(cy + radius + 1));
  if (x1 <= x0 || y1 <= y0) return;
  const w = x1 - x0;
  const img = ctx.getImageData(x0, y0, w, y1 - y0);
  const data = img.data;
  for (let py = y0; py < y1; py++) {
    for (let px = x0; px < x1; px++) {
      const dx = px + 0.5 - cx;
      const dy = py + 0.5 - cy;
      const coverage = Math.max(0, Math.min(1, radius + 0.5 - Math.sqrt(dx * dx + dy * dy)));
      if (coverage <= 0) continue;
      const i = ((py - y0) * w + (px - x0)) * 4;
      const tinted = lut[Math.round(colourLuminance(data[i], data[i + 1], data[i + 2]))];
      data[i] += (tinted[0] - data[i]) * coverage;
      data[i + 1] += (tinted[1] - data[i + 1]) * coverage;
      data[i + 2] += (tinted[2] - data[i + 2]) * coverage;
    }
  }
  ctx.putImageData(img, x0, y0);
}

function paintReferenceRecolour(x, y) {
  const status = document.getElementById('referenceEditStatus');
  if (!referenceEditor.sampledColor) {
    if (status) status.textContent = 'ReColor brush: choose a colour first with the picker, dropper, or a recent image.';
    return;
  }
  const spec = recolourSpecFor(referenceEditor.sampledColor);
  if (!spec) return;
  const radius = referenceEditor.brushSize / 2;
  const display = document.getElementById('referenceImageCanvas').getContext('2d');
  if (!referenceEditor.recolourStroke) beginReferenceRecolourStroke();
  const stroke = referenceEditor.recolourStroke || {};
  if (!referenceEditor.recolourSourceRgb) {
    const sx = Math.max(0, Math.min(display.canvas.width - 1, Math.floor(x)));
    const sy = Math.max(0, Math.min(display.canvas.height - 1, Math.floor(y)));
    const sampled = imageDataPixel(stroke.displayOriginal, sx, sy) || Array.from(display.getImageData(sx, sy, 1, 1).data).slice(0, 3);
    referenceEditor.recolourSourceRgb = sampled;
  }
  const sourceRgb = referenceEditor.recolourSourceRgb;
  const last = referenceEditor.lastPaintPoint;
  const points = [];
  if (last) {
    const dist = Math.hypot(x - last.x, y - last.y);
    const step = Math.max(1, radius * 0.45);
    for (let d = step; d < dist; d += step) {
      points.push({ x: last.x + (x - last.x) * d / dist, y: last.y + (y - last.y) * d / dist });
    }
  }
  points.push({ x, y });
  const full = referenceEditor.fullCanvas;
  const scale = referenceEditor.imageScale || 1;
  if (full && scale !== 1 && !referenceEditor.recolourSourceRgbFull) {
    const sampled = imageDataPixel(stroke.fullOriginal, x / scale, y / scale);
    referenceEditor.recolourSourceRgbFull = sampled || sourceRgb;
  }
  const sourceRgbFull = referenceEditor.recolourSourceRgbFull || sourceRgb;
  for (const point of points) {
    applyRecolourStamp(display, point.x, point.y, radius, spec, sourceRgb, stroke.displayOriginal);
    if (full && scale !== 1) applyRecolourStamp(full.getContext('2d'), point.x / scale, point.y / scale, radius / scale, spec, sourceRgbFull, stroke.fullOriginal);
  }
  referenceEditor.lastPaintPoint = { x, y };
  if (status) status.textContent = `ReColor painting with ${referenceEditor.sampledColor}. Save paint keeps it, Undo removes the last stroke.`;
}

// Sampling Once mode: the first colour clicked in a stroke is the source
// colour being replaced. Each affected pixel keeps its difference from that
// source. Pixels are recomputed from the stroke's original image and only the
// strongest coverage seen in the stroke is kept, so overlapping dabs cannot
// compound and grind away detail.
function applyRecolourStamp(ctx, cx, cy, radius, spec, sourceRgb, originalImageData = null) {
  const x0 = Math.max(0, Math.floor(cx - radius - 1));
  const y0 = Math.max(0, Math.floor(cy - radius - 1));
  const x1 = Math.min(ctx.canvas.width, Math.ceil(cx + radius + 1));
  const y1 = Math.min(ctx.canvas.height, Math.ceil(cy + radius + 1));
  if (x1 <= x0 || y1 <= y0) return;
  const w = x1 - x0;
  const img = ctx.getImageData(x0, y0, w, y1 - y0);
  const data = img.data;
  const state = recolourCanvasState(ctx, originalImageData);
  const original = state.original.data;
  const canvasWidth = ctx.canvas.width;
  const tolerance = 72;
  const feather = 36;
  const contrast = 0.92;
  for (let py = y0; py < y1; py++) {
    for (let px = x0; px < x1; px++) {
      const dx = px + 0.5 - cx;
      const dy = py + 0.5 - cy;
      const coverage = Math.max(0, Math.min(1, radius + 0.5 - Math.sqrt(dx * dx + dy * dy)));
      if (coverage <= 0) continue;
      const i = ((py - y0) * w + (px - x0)) * 4;
      const canvasIndex = py * canvasWidth + px;
      const previousAlpha = state.alpha[canvasIndex];
      const oi = canvasIndex * 4;
      const dr = original[oi] - sourceRgb[0];
      const dg = original[oi + 1] - sourceRgb[1];
      const db = original[oi + 2] - sourceRgb[2];
      const distance = Math.sqrt(dr * dr + dg * dg + db * db);
      const similarity = distance <= tolerance ? 1 : Math.max(0, 1 - (distance - tolerance) / feather);
      const alpha = coverage * similarity;
      if (alpha <= previousAlpha + 0.001) continue;
      state.alpha[canvasIndex] = alpha;
      const tinted = [
        Math.max(0, Math.min(255, spec.rgb[0] + dr * contrast)),
        Math.max(0, Math.min(255, spec.rgb[1] + dg * contrast)),
        Math.max(0, Math.min(255, spec.rgb[2] + db * contrast)),
      ];
      data[i] = original[oi] + (tinted[0] - original[oi]) * alpha;
      data[i + 1] = original[oi + 1] + (tinted[1] - original[oi + 1]) * alpha;
      data[i + 2] = original[oi + 2] + (tinted[2] - original[oi + 2]) * alpha;
    }
  }
  ctx.putImageData(img, x0, y0);
}

function pushReferencePaintUndo() {
  const imageCanvas = document.getElementById('referenceImageCanvas');
  const full = referenceEditor.fullCanvas;
  if (!imageCanvas || !full) return;
  referenceEditor.paintUndo.push({
    display: imageCanvas.getContext('2d').getImageData(0, 0, imageCanvas.width, imageCanvas.height),
    full: full.getContext('2d').getImageData(0, 0, full.width, full.height),
  });
  if (referenceEditor.paintUndo.length > 8) referenceEditor.paintUndo.shift();
  referenceEditor.paintStrokes += 1;
}

function undoReferencePaint() {
  const status = document.getElementById('referenceEditStatus');
  const snapshot = referenceEditor.paintUndo.pop();
  if (!snapshot) {
    if (status) status.textContent = 'No recolour strokes to undo.';
    return;
  }
  document.getElementById('referenceImageCanvas').getContext('2d').putImageData(snapshot.display, 0, 0);
  if (referenceEditor.fullCanvas) referenceEditor.fullCanvas.getContext('2d').putImageData(snapshot.full, 0, 0);
  referenceEditor.paintStrokes = Math.max(0, referenceEditor.paintStrokes - 1);
  if (status) status.textContent = 'Recolour stroke undone.';
}

function discardReferencePaint() {
  if (!referenceEditor.paintStrokes) {
    const status = document.getElementById('referenceEditStatus');
    if (status) status.textContent = 'No recolour strokes to discard.';
    return;
  }
  loadReferenceEditorImage(referenceEditor.imageSrc);
  const status = document.getElementById('referenceEditStatus');
  if (status) status.textContent = 'Recolour strokes discarded.';
}

async function saveReferencePaint() {
  const status = document.getElementById('referenceEditStatus');
  if (!referenceEditor.paintStrokes || !referenceEditor.fullCanvas) {
    if (status) status.textContent = 'No recolour strokes to save yet.';
    return;
  }
  if (status) status.textContent = 'Saving painted image...';
  const image = (referenceEditor.imageScale === 1 ? document.getElementById('referenceImageCanvas') : referenceEditor.fullCanvas).toDataURL('image/png');
  const result = referenceEditor.mode === 'guide'
    ? await postJson('/api/guide-paint-save', {
        chunk_index: referenceEditor.chunkIndex,
        guide_index: referenceEditor.guideIndex,
        image,
      })
    : await postJson('/api/reference-paint-save', {
        manifest: referenceEditor.manifest,
        index: referenceEditor.index,
        reference_index: referenceEditor.referenceIndex,
        image,
      });
  if (!result.ok) {
    if (status) status.textContent = result.error || 'Could not save painted image';
    return;
  }
  referenceEditor.paintStrokes = 0;
  referenceEditor.paintUndo = [];
  if (referenceEditor.mode === 'guide') {
    if (referenceEditor.guide) {
      referenceEditor.guide.image = result.image || referenceEditor.guide.image;
      referenceEditor.guide.image_exists = true;
    }
    referenceEditor.guideSourcePath = result.image || referenceEditor.guideSourcePath;
  } else if (referenceEditor.item) {
    referenceEditor.item.color_reference = result.color_reference || referenceEditor.item.color_reference;
  }
  state = result.state || state;
  if (status) status.textContent = 'Recolour saved. Revert restores the previous image.';
  draw(false);
  lastRenderSignature = renderSignature();
}

function wandReferenceMask(x, y, tolerance = 34) {
  const image = document.getElementById('referenceImageCanvas');
  const mask = document.getElementById('referenceMaskCanvas');
  const imageCtx = image.getContext('2d');
  const maskCtx = mask.getContext('2d');
  const pixels = imageCtx.getImageData(0, 0, image.width, image.height);
  const out = maskCtx.getImageData(0, 0, mask.width, mask.height);
  const sx = Math.floor(x), sy = Math.floor(y);
  const idx = (sy * image.width + sx) * 4;
  const target = [pixels.data[idx], pixels.data[idx + 1], pixels.data[idx + 2]];
  const seen = new Uint8Array(image.width * image.height);
  const stack = [[sx, sy]];
  while (stack.length) {
    const [cx, cy] = stack.pop();
    if (cx < 0 || cy < 0 || cx >= image.width || cy >= image.height) continue;
    const pos = cy * image.width + cx;
    if (seen[pos]) continue;
    seen[pos] = 1;
    const p = pos * 4;
    const d = Math.abs(pixels.data[p] - target[0]) + Math.abs(pixels.data[p + 1] - target[1]) + Math.abs(pixels.data[p + 2] - target[2]);
    if (d > tolerance * 3) continue;
    out.data[p] = 45; out.data[p + 1] = 143; out.data[p + 2] = 125; out.data[p + 3] = 148;
    stack.push([cx + 1, cy], [cx - 1, cy], [cx, cy + 1], [cx, cy - 1]);
  }
  maskCtx.putImageData(out, 0, 0);
}

async function requestReferenceSamMask(point) {
  referenceEditor.samPoints.push({ x: point.x, y: point.y, label: referenceEditor.tool === 'sam-subtract' ? 'subtract' : 'add' });
  const canvas = document.getElementById('referenceMaskCanvas');
  const payload = {
    points: referenceEditor.samPoints,
    width: canvas.width,
    height: canvas.height,
  };
  const result = referenceEditor.mode === 'guide'
    ? await postJson('/api/guide-frame-mask-sam', {
        ...payload,
        chunk_index: referenceEditor.chunkIndex,
        guide_index: referenceEditor.guideIndex,
        fallback_path: referenceEditor.guideSourcePath,
      })
    : await postJson('/api/reference-mask-sam', {
        ...payload,
        manifest: referenceEditor.manifest,
        index: referenceEditor.index,
        reference_index: referenceEditor.referenceIndex,
      });
  if (!result.ok) return alert(result.error || 'Smart mask failed');
  const img = new Image();
  img.onload = () => {
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.globalAlpha = 0.58;
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    ctx.globalAlpha = 1;
  };
  img.src = result.mask;
  document.getElementById('referenceEditStatus').textContent = `Smart select: ${result.provider || 'local region'}`;
}

function referenceMaskHasPixels() {
  const canvas = document.getElementById('referenceMaskCanvas');
  const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] > 0) return true;
  }
  return false;
}

function referenceMaskDataUrl() {
  if (!referenceMaskHasPixels()) return '';
  const src = document.getElementById('referenceMaskCanvas');
  const out = document.createElement('canvas');
  out.width = src.width;
  out.height = src.height;
  const srcData = src.getContext('2d').getImageData(0, 0, src.width, src.height);
  const outCtx = out.getContext('2d');
  const data = outCtx.createImageData(out.width, out.height);
  for (let i = 0; i < srcData.data.length; i += 4) {
    const value = srcData.data[i + 3] > 0 ? 255 : 0;
    data.data[i] = value;
    data.data[i + 1] = value;
    data.data[i + 2] = value;
    data.data[i + 3] = 255;
  }
  outCtx.putImageData(data, 0, 0);
  return out.toDataURL('image/png');
}

// Guide frames can be edited with local Qwen 2511 (default), Qwen-Image-2.1 (non-commercial
// licence, warned about below the picker) or OpenAI's image model; reference stills always use
// Qwen. The guide choice is remembered in the outpaint settings.
const GUIDE_EDIT_ENGINE_LABELS = { qwen: 'Qwen', qwen21: 'Qwen-Image-2.1', openai: 'OpenAI' };

function setReferenceEditEngine(engine) {
  const guideMode = referenceEditor.mode === 'guide';
  referenceEditor.engine = guideMode && GUIDE_EDIT_ENGINE_LABELS[engine] ? engine : 'qwen';
  const select = document.getElementById('referenceEditEngine');
  if (select) select.value = referenceEditor.engine;
  document.getElementById('referenceEditEngineRow')?.classList.toggle('hidden', !guideMode);
  document.getElementById('referenceEditEngineWarning')?.classList.toggle('hidden', referenceEditor.engine !== 'qwen21');
  const apply = document.getElementById('referenceEditApply');
  if (apply) apply.textContent = `Apply with ${referenceEditEngineLabel()}`;
}

function referenceEditEngineLabel() {
  return GUIDE_EDIT_ENGINE_LABELS[referenceEditor.engine] || 'Qwen';
}

async function submitReferenceEditPreview() {
  const status = document.getElementById('referenceEditStatus');
  const engineLabel = referenceEditEngineLabel();
  if (referenceEditor.paintStrokes) {
    status.textContent = `Save or discard your recolour strokes first. ${engineLabel} edits the saved image, not unsaved paint.`;
    return;
  }
  if (referenceEditor.engine === 'openai' && !((settings('references').openai_api_key || '').trim())) {
    status.textContent = 'Add your OpenAI API key in Settings before editing guides with OpenAI.';
    return;
  }
  status.textContent = `Starting ${engineLabel} edit preview...`;
  stopReferencePreviewPolling();
  const mask = referenceMaskDataUrl();
  const payload = {
    instruction: document.getElementById('referenceEditInstruction')?.value || '',
    sampled_color: referenceEditor.sampledColor,
    mask,
  };
  const result = referenceEditor.mode === 'guide'
    ? await postJson('/api/guide-frame-edit-preview', {
        ...payload,
        chunk_index: referenceEditor.chunkIndex,
        guide_index: referenceEditor.guideIndex,
        engine: referenceEditor.engine,
      })
    : await postJson('/api/reference-edit-preview', {
        ...payload,
        manifest: referenceEditor.manifest,
        index: referenceEditor.index,
        reference_index: referenceEditor.referenceIndex,
      });
  if (!result.ok) {
    status.textContent = result.error || result.message || 'Could not start reference edit';
    // No painted mask and no black bars to find: say so plainly rather than in the status line.
    if (result.error_type === 'NoEditRegionError') alert(result.error);
    return;
  }
  referenceEditor.preview = result.preview || '';
  status.textContent = result.message || 'Reference edit started.';
  if (referenceEditor.preview) {
    startReferencePreviewPolling(referenceEditor.preview);
  }
  setTimeout(() => refresh(true), 1000);
}

function startReferencePreviewPolling(path) {
  const preview = document.getElementById('referenceEditPreview');
  const status = document.getElementById('referenceEditStatus');
  if (preview) preview.innerHTML = `<p class="shot-empty">${referenceEditEngineLabel()} preview is rendering...</p>`;
  if (status) status.textContent = `${referenceEditEngineLabel()} preview is rendering...`;
  referenceEditor.previewPollStartedAt = Date.now();
  pollReferencePreview(path);
}

async function pollReferencePreview(path) {
  stopReferencePreviewPolling();
  if (!path || path !== referenceEditor.preview) return;
  const status = document.getElementById('referenceEditStatus');
  const preview = document.getElementById('referenceEditPreview');
  let result = null;
  try {
    result = await api('/api/media-status?path=' + encodeURIComponent(path));
  } catch {
    result = { ok: false };
  }
  if (path !== referenceEditor.preview) return;
  if (result && result.ok && result.exists) {
    if (preview) preview.innerHTML = `<img src="${media(path)}&t=${Date.now()}" alt="">`;
    if (status) status.textContent = `${referenceEditEngineLabel()} preview ready.`;
    refresh(true);
    return;
  }
  const elapsed = Date.now() - referenceEditor.previewPollStartedAt;
  if (result && result.ok && !result.running && elapsed > 5000) {
    if (preview) preview.innerHTML = `<p class="shot-empty">${referenceEditEngineLabel()} finished, but ARP could not find the preview image. Check the ARP command-prompt console for details.</p>`;
    if (status) status.textContent = `Preview image was not found after ${referenceEditEngineLabel()} finished.`;
    refresh(true);
    return;
  }
  if (elapsed > 20 * 60 * 1000) {
    if (preview) preview.innerHTML = `<p class="shot-empty">Still waiting for the preview image. Check ${referenceEditor.engine === 'openai' ? 'the OpenAI request' : 'ComfyUI'} and the ARP command-prompt console.</p>`;
    if (status) status.textContent = `Still waiting for ${referenceEditEngineLabel()} preview.`;
    return;
  }
  if (status) status.textContent = result && result.running ? `${referenceEditEngineLabel()} preview is rendering: ${result.running_stage || 'running'}...` : `Waiting for ${referenceEditEngineLabel()} preview image...`;
  referenceEditor.previewPollTimer = setTimeout(() => pollReferencePreview(path), 1500);
}

async function acceptReferenceEditPreview() {
  if (!referenceEditor.preview) return alert('Generate a preview first.');
  if (referenceEditor.paintStrokes && !confirm(`Accepting the ${referenceEditEngineLabel()} preview discards your unsaved recolour strokes. Continue?`)) return;
  referenceEditor.paintStrokes = 0;
  const result = referenceEditor.mode === 'guide'
    ? await postJson('/api/guide-frame-edit-accept', {
        chunk_index: referenceEditor.chunkIndex,
        guide_index: referenceEditor.guideIndex,
        preview: referenceEditor.preview,
      })
    : await postJson('/api/reference-edit-accept', {
        manifest: referenceEditor.manifest,
        index: referenceEditor.index,
        reference_index: referenceEditor.referenceIndex,
        preview: referenceEditor.preview,
      });
  if (!result.ok) return alert(result.error || 'Could not accept edit');
  state = result.state || await api(stateUrl());
  closeReferenceEditor();
  draw(false);
  lastRenderSignature = renderSignature();
}

async function revertReferenceEdit() {
  if (referenceEditor.paintStrokes && !confirm('Reverting discards your unsaved recolour strokes. Continue?')) return;
  referenceEditor.paintStrokes = 0;
  const result = referenceEditor.mode === 'guide'
    ? await postJson('/api/guide-frame-edit-revert', {
        chunk_index: referenceEditor.chunkIndex,
        guide_index: referenceEditor.guideIndex,
      })
    : await postJson('/api/reference-edit-revert', {
        manifest: referenceEditor.manifest,
        index: referenceEditor.index,
        reference_index: referenceEditor.referenceIndex,
      });
  if (!result.ok) return alert(result.error || 'Could not revert edit');
  state = result.state || await api(stateUrl());
  closeReferenceEditor();
  draw(false);
  lastRenderSignature = renderSignature();
}

function outpaintChunkCustomSeconds(index) {
  const checkbox = document.getElementById(`chunkCustom_${index}`);
  const slider = document.getElementById(`chunkFrames_${index}`);
  if (!(checkbox && checkbox.checked && slider)) return '';
  const fps = Math.max(1, Number(slider.dataset.fps || 24));
  return (Math.max(1, Number(slider.value) || 1) / fps).toFixed(6);
}

function releaseChunkMedia(index) {
  const card = document.querySelectorAll('.chunk-card')[index];
  if (!card) return;

  card.querySelectorAll('video').forEach(video => {
    try {
      video.pause();
      video.removeAttribute('src');
      video.load();
    } catch {}
  });
}

async function regenerateOutpaintChunk(index) {
  releaseChunkMedia(index);
  await saveStage('outpaint');

  const result = await postJson('/api/outpaint-chunk-regenerate', outpaintChunkForm(index));
  if (!result.ok) return alert(result.error || result.message || 'Could not regenerate chunk');

  state = result.state;
  draw(false);
  setTimeout(() => refresh(true), 500);
}

async function saveShotEnabled(manifest, index, enabled) {
  const snap = captureScrollState();
  const result = await postJson('/api/shot-enabled', { manifest, index, enabled });
  if (!result.ok) return alert(result.error || 'Could not save shot setting');

  await redrawWithState(null, snap);
}

function markShotActionBusy(button, label) {
  if (!button) return;
  button.disabled = true;
  button.dataset.originalText = button.textContent;
  button.textContent = label;
}

function restoreShotActionButton(button) {
  if (!button) return;
  button.disabled = false;
  if (button.dataset.originalText) button.textContent = button.dataset.originalText;
}

async function mergeShot(manifest, index, button = null) {
  if (!confirm('Merge this shot with the next one and use the same reference?')) return;
  await editShotStructure('/api/shot-merge', manifest, index, button, 'Merging...', 'Could not merge shots');
}

async function splitShot(manifest, index, button = null) {
  if (!confirm('Split this shot at its midpoint? Existing generated references for the two halves will be cleared.')) return;
  await editShotStructure('/api/shot-split', manifest, index, button, 'Splitting...', 'Could not split shot');
}

let shotStructureEditPending = false;
let shotBoundarySaveChain = Promise.resolve();

async function editShotStructure(path, manifest, index, button, label, errorMessage) {
  if (shotStructureEditPending) return;
  shotStructureEditPending = true;
  const snap = captureScrollState();
  markShotActionBusy(button, label);
  try {
    // Row indices change after a split or merge. Finish older boundary edits first.
    await shotBoundarySaveChain;
    const result = await postJson(path, { manifest, index });
    if (!result.ok) return alert(result.error || errorMessage);
    await redrawWithState(result.state, snap, true);
  } catch (error) {
    alert(error.message || errorMessage);
  } finally {
    shotStructureEditPending = false;
    restoreShotActionButton(button);
  }
}

function setShotBoundary(manifest, index, edge, frame) {
  if (shotStructureEditPending) return;
  shotBoundarySavesInFlight += 1;
  shotBoundarySaveChain = shotBoundarySaveChain
    .then(() => saveShotBoundary(manifest, index, edge, frame))
    .catch(error => alert(error.message || 'Could not update shot boundary'))
    .finally(() => { shotBoundarySavesInFlight -= 1; });
  return shotBoundarySaveChain;
}

async function saveShotBoundary(manifest, index, edge, frame) {
  const rows = (state.shot_views && state.shot_views.shots) || [];
  const row = rows[index] || {};
  const fps = Math.max(1, Number(row.fps || 24));
  const numericFrame = Math.max(0, Math.round(Number(frame) || 0));
  const result = await postJson('/api/shot-boundary', { manifest, index, edge, frame: numericFrame, time: numericFrame / fps });
  if (!result.ok) return alert(result.error || 'Could not update shot boundary');

  if (!Array.isArray(result.rows)) {
    state = await api(stateUrl());
    pruneSelected();
    draw(false);
    lastRenderSignature = renderSignature();
    return;
  }
  mergeShotRows('shots', result.rows);
  if (typeof result.log === 'string') state.log = result.log;
  if (Number.isFinite(Number(result.log_count))) state.log_count = Number(result.log_count);
  result.rows.forEach(updated => {
    if (!patchShotBoundaryCard(manifest, updated)) refreshShotRows('shots', [Number(updated.index)]);
  });
  lastShotsStructure = shotsStructureSignature();
  updateRunLogs();
  lastRenderSignature = renderSignature();
}

function mergeShotRows(mode, rows) {
  if (!state.shot_views) state.shot_views = {};
  const existing = state.shot_views[mode] || [];
  const byIndex = new Map(existing.map(row => [Number(row.index), row]));
  rows.forEach(row => byIndex.set(Number(row.index), row));
  state.shot_views[mode] = [...byIndex.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([, row]) => row);
}

async function saveShotFade(manifest, index, enabled, crossfade_seconds) {
  const snap = captureScrollState();
  const result = await postJson('/api/shot-fade', { manifest, index, enabled, crossfade_seconds });
  if (!result.ok) return alert(result.error || 'Could not update fade transition');

  await redrawWithState(result.state, snap, true);
}

async function saveShotUpscaleStrength(manifest, index, strength) {
  const snap = captureScrollState();
  const result = await postJson('/api/shot-upscale-strength', { manifest, index, strength });
  if (!result.ok) return alert(result.error || 'Could not update shot upscale strength');
  await redrawWithState(result.state, snap, true);
}

async function saveShotLtxStrength(manifest, index, key, value) {
  const snap = captureScrollState();
  const result = await postJson('/api/shot-ltx-strength', { manifest, index, key, value });
  if (!result.ok) return alert(result.error || 'Could not update the shot\'s LTX strength');
  await redrawWithState(result.state, snap, true);
}

async function saveShotColourMethod(manifest, index, method) {
  const snap = captureScrollState();
  const result = await postJson('/api/shot-colour-method', { manifest, index, method });
  if (!result.ok) return alert(result.error || "Could not update the shot's colour method");
  await redrawWithState(result.state, snap, true);
}

async function saveReferenceLtxStrength(manifest, index, reference_index, value) {
  const snap = captureScrollState();
  const result = await postJson('/api/reference-ltx-strength', { manifest, index, reference_index, value });
  if (!result.ok) return alert(result.error || 'Could not update the reference frame\'s strength');
  await redrawWithState(result.state, snap, true);
}

async function saveShotCqLumaOnly(manifest, index, checked) {
  // Matching the project's CQ colour default stores nothing, so the shot keeps following it.
  const projectDefault = settings('upscale').cq_colour === 'source';
  const snap = captureScrollState();
  const result = await postJson('/api/shot-cq-luma-only', { manifest, index, luma_only: checked === projectDefault ? '' : String(checked) });
  if (!result.ok) return alert(result.error || 'Could not update the shot CQ colour choice');
  await redrawWithState(result.state, snap, true);
}

async function saveShotCqSkip(manifest, index, checked) {
  const snap = captureScrollState();
  const result = await postJson('/api/shot-cq-skip', { manifest, index, skip: String(checked) });
  if (!result.ok) return alert(result.error || 'Could not update the shot\'s CQ choice');
  await redrawWithState(result.state, snap, true);
}

async function saveShotCqGuides(manifest, index, shots) {
  const snap = captureScrollState();
  const result = await postJson('/api/shot-cq-guides', { manifest, index, shots });
  if (!result.ok) {
    alert(result.error || 'Could not update the guide shots');
    return redrawWithState(null, snap, true);
  }
  await redrawWithState(result.state, snap, true);
}

async function saveShotCqAnchor(manifest, index, chunk) {
  const snap = captureScrollState();
  const result = await postJson('/api/shot-cq-anchor', { manifest, index, chunk });
  if (!result.ok) {
    alert(result.error || 'Could not update the chunk this shot takes its look from');
    return redrawWithState(null, snap, true);
  }
  await redrawWithState(result.state, snap, true);
}

function nudgeShotBoundary(manifest, index, edge, frames) {
  if (shotStructureEditPending) return;
  // Nudge from the slider's live value, not the last server response, so several quick
  // clicks accumulate instead of all resolving to the same frame.
  const input = document.getElementById(`shotBoundaryRange_${edge}_${index}`);
  if (!input) return;
  const next = Math.max(Number(input.min), Math.min(Number(input.max), Number(input.value) + (Number(frames) || 0)));
  if (next === Number(input.value)) return;
  input.value = String(next);
  updateShotBoundaryPreview(manifest, index, next, `shotBoundaryImg_${edge}_${index}`, `shotBoundaryLabel_${edge}_${index}`, input.dataset);
  setShotBoundary(manifest, index, edge, next);
}

const previewTimers = {};
const previewQueued = {};
const previewInFlight = {};

function queueShotPreview(imgId, buildQuery, delay = 250) {
  clearTimeout(previewTimers[imgId]);
  previewQueued[imgId] = buildQuery;
  previewTimers[imgId] = setTimeout(() => runQueuedShotPreview(imgId), delay);
}

async function runQueuedShotPreview(imgId) {
  if (previewInFlight[imgId]) return;
  const buildQuery = previewQueued[imgId];
  previewQueued[imgId] = null;
  if (!buildQuery) return;

  previewInFlight[imgId] = true;
  try {
    const result = await api('/api/shot-preview' + buildQuery());
    const el = document.getElementById(imgId);
    const img = el && el.tagName !== 'IMG' ? el.querySelector('img') : el;
    if (result.ok && result.path && img) img.src = media(result.path);
  } finally {
    previewInFlight[imgId] = false;
    if (previewQueued[imgId]) {
      clearTimeout(previewTimers[imgId]);
      previewTimers[imgId] = setTimeout(() => runQueuedShotPreview(imgId), 80);
    }
  }
}

function updateShotPreview(manifest, index, time, imgId, labelId, frame = null) {
  document.getElementById(labelId).textContent = formatSeconds(time);
  queueShotPreview(imgId, () => (
    '?manifest=' + encodeURIComponent(manifest)
      + '&index=' + index
      + '&time=' + encodeURIComponent(time)
      + (frame !== null && frame !== undefined && Number.isFinite(Number(frame)) ? '&frame=' + encodeURIComponent(Math.max(0, Math.round(Number(frame)))) : '')
  ), 250);
}

function requestShotThumb(manifest, elementId, frame) {
  const index = Number(String(elementId).split('_').pop());
  const row = ((state.shot_views && state.shot_views.shots) || [])[index] || {};
  const fps = Math.max(1, Number(row.fps || 24));
  const target = Math.max(0, Math.round(Number(frame) || 0));
  queueShotPreview(elementId, () => (
    '?manifest=' + encodeURIComponent(manifest)
      + '&index=' + index
      + '&time=' + encodeURIComponent(target / fps)
      + '&frame=' + encodeURIComponent(target)
  ), 60);
}

function updateShotBoundaryPreview(manifest, index, frame, imgId, labelId, dataset) {
  const label = document.getElementById(labelId);
  const edge = dataset && dataset.edge === 'end' ? 'End' : 'Start';
  const fps = Math.max(1, Number((dataset && dataset.fps) || 24));
  const boundaryFrame = Math.max(0, Math.round(Number(frame || 0)));
  const displayFrame = edge === 'End' ? Math.max(0, boundaryFrame - 1) : boundaryFrame;
  if (label) label.textContent = `${edge} frame ${displayFrame}`;

  if (readyShotSheets(manifest)) {
    paintShotThumb(manifest, imgId, displayFrame, '', true);
    return;
  }
  queueShotPreview(imgId, () => {
    const previewFrame = Math.max(0, boundaryFrame + Number((dataset && dataset.previewOffsetFrames) || 0));
    const previewTime = previewFrame / fps;
    return '?manifest=' + encodeURIComponent(manifest)
      + '&index=' + index
      + '&time=' + encodeURIComponent(previewTime)
      + '&frame=' + encodeURIComponent(previewFrame);
  }, 80);
}

async function regenerateReference(manifest, index, referenceIndex = 0) {
  const provider = settings('references').method || 'qwen';
  if (provider === 'openai' && !((settings('references').openai_api_key || '').trim())) {
    alert('Add your OpenAI API key in Settings before generating with OpenAI.');
    active = 'settings';
    drawTabs();
    draw();
    return;
  }
  const snap = captureScrollState();
  const result = await postJson('/api/reference-regenerate', { manifest, index, reference_index: referenceIndex });
  if (!result.ok) return alert(result.error || 'Could not regenerate reference');

  await refreshReferenceRowFromState(result.state, index);
  restoreScrollState(snap);
  setTimeout(refresh, 1000);
}

async function deleteReference(manifest, index, referenceIndex = 0) {
  if (!confirm('Delete this color reference? It will be regenerated next time you run Reference Generation.')) return;

  const snap = captureScrollState();
  const result = await postJson('/api/reference-delete', { manifest, index, reference_index: referenceIndex });
  if (!result.ok) return alert(result.error || 'Could not delete reference');

  await refreshReferenceRowFromState(result.state, index);
  restoreScrollState(snap);
}

async function chooseCustomReference(manifest, index, referenceIndex = 0) {
  const snap = captureScrollState();
  const result = await postJson('/api/reference-custom', { manifest, index, reference_index: referenceIndex });
  if (!result.ok) return alert(result.error || 'Could not install custom reference');
  if (!result.selected) return;

  await refreshReferenceRowFromState(result.state, index);
  restoreScrollState(snap);
}

async function exportMedia(path) {
  const result = await postJson('/api/export-media', { path });
  if (!result.ok) return alert(result.error || 'Could not save media file');
  if (result.saved) alert('Saved:\n' + result.saved);
}

const DEFAULT_ANCHOR_PROMPT = 'Replace the black bars.';
// The guide editor's default: it both fills auto-masked black bars and repairs painted areas.
const GUIDE_EDIT_PROMPT = 'Repair the area under the mask. Fill black regions and fix discontinuities.';

// ── Guide frame list actions ─────────────────────────────────────────────────

async function autoSaveGuideFrame(chunkIndex, guideIndex) {
  const slider = document.getElementById(`gfSlider_${chunkIndex}_${guideIndex}`);
  const strEl = document.getElementById(`gfStrength_${chunkIndex}_${guideIndex}`);
  if (!slider) return;
  const frame_idx = Number(slider.value);
  const strength = strEl ? Number(strEl.value) : 0.7;
  await postJson('/api/guide-frame-save', { chunk_index: chunkIndex, guide_index: guideIndex, frame_idx, strength });
}

async function guideFrameRedraw(result, snap) {
  if (!result.ok) return;
  if (result.state) {
    state = result.state;
    draw(false);
    lastRenderSignature = renderSignature();
    lastOutpaintVisualSignature = outpaintVisualSignature();
    restoreScrollState(snap);
  }
}

async function addGuideFrame(chunkIndex) {
  const snap = captureScrollState();
  const result = await postJson('/api/guide-frame-add', { chunk_index: chunkIndex });
  if (!result.ok) return alert(result.error || 'Could not add guide frame');
  await guideFrameRedraw(result, snap);
}

async function removeGuideFrame(chunkIndex, guideIndex) {
  const snap = captureScrollState();
  const result = await postJson('/api/guide-frame-remove', { chunk_index: chunkIndex, guide_index: guideIndex });
  if (!result.ok) return alert(result.error || 'Could not remove guide frame');
  await guideFrameRedraw(result, snap);
}

async function saveGuideFrameSettings(chunkIndex, guideIndex) {
  const snap = captureScrollState();
  const slider = document.getElementById(`gfSlider_${chunkIndex}_${guideIndex}`);
  const strEl = document.getElementById(`gfStrength_${chunkIndex}_${guideIndex}`);
  const frame_idx = slider ? Number(slider.value) : 0;
  const strength = strEl ? Number(strEl.value) : 0.7;
  const result = await postJson('/api/guide-frame-save', { chunk_index: chunkIndex, guide_index: guideIndex, frame_idx, strength });
  if (!result.ok) return alert(result.error || 'Could not save guide frame');
  await guideFrameRedraw(result, snap);
}

async function uploadGuideFrameImage(chunkIndex, guideIndex) {
  await autoSaveGuideFrame(chunkIndex, guideIndex);
  const snap = captureScrollState();
  const result = await postJson('/api/guide-frame-upload', { chunk_index: chunkIndex, guide_index: guideIndex });
  if (!result.ok) return alert(result.error || 'Could not upload guide frame image');
  if (!result.selected) return;
  await guideFrameRedraw(result, snap);
}

async function clearGuideFrameImage(chunkIndex, guideIndex) {
  const snap = captureScrollState();
  const result = await postJson('/api/guide-frame-clear', { chunk_index: chunkIndex, guide_index: guideIndex });
  if (!result.ok) return alert(result.error || 'Could not clear guide frame image');
  await guideFrameRedraw(result, snap);
}

function openGuideFrameGenerateModal(chunkIndex, guideIndex, frameIdx) {
  let modal = document.getElementById('guideFrameGenerateModal');
  if (!modal) {
    modal = document.createElement('div');
    modal.id = 'guideFrameGenerateModal';
    modal.className = 'image-modal hidden';
    modal.innerHTML = `
      <div class="image-modal-backdrop" onclick="closeGuideFrameGenerateModal()"></div>
      <div class="prompt-modal-panel">
        <div class="image-modal-heading">
          <strong>Generate Guide Frame Image</strong>
          <button type="button" onclick="closeGuideFrameGenerateModal()">Close</button>
        </div>
        <p class="shot-empty">Qwen will colorize the source frame at the selected position.</p>
        <label>Qwen edit prompt</label>
        <textarea id="guideFrameGeneratePrompt"></textarea>
        <div class="actions">
          <button class="primary" type="button" onclick="submitGuideFrameGenerate()">Generate</button>
          <button type="button" onclick="closeGuideFrameGenerateModal()">Cancel</button>
        </div>
      </div>
    `;
    document.body.appendChild(modal);
  }
  modal.dataset.chunkIndex = String(chunkIndex);
  modal.dataset.guideIndex = String(guideIndex);
  modal.dataset.frameIdx = String(frameIdx);
  // Pick up current slider value in case the user changed it without saving
  const slider = document.getElementById(`gfSlider_${chunkIndex}_${guideIndex}`);
  if (slider) modal.dataset.frameIdx = slider.value;
  document.getElementById('guideFrameGeneratePrompt').value = DEFAULT_ANCHOR_PROMPT;
  modal.classList.remove('hidden');
}

function closeGuideFrameGenerateModal() {
  const modal = document.getElementById('guideFrameGenerateModal');
  if (modal) modal.classList.add('hidden');
}

async function submitGuideFrameGenerate() {
  const modal = document.getElementById('guideFrameGenerateModal');
  if (!modal) return;
  const chunkIndex = Number(modal.dataset.chunkIndex || 0);
  const guideIndex = Number(modal.dataset.guideIndex || 0);
  const frameIdx = Number(modal.dataset.frameIdx || 0);
  const prompt = document.getElementById('guideFrameGeneratePrompt')?.value || DEFAULT_ANCHOR_PROMPT;
  closeGuideFrameGenerateModal();

  // Save current frame_idx and strength before generating.
  await postJson('/api/guide-frame-save', { chunk_index: chunkIndex, guide_index: guideIndex, frame_idx: frameIdx, strength: Number(document.getElementById(`gfStrength_${chunkIndex}_${guideIndex}`)?.value || 0.7) });

  const result = await postJson('/api/guide-frame-generate', { chunk_index: chunkIndex, guide_index: guideIndex, frame_idx: frameIdx, prompt });
  if (!result.ok) return alert(result.error || result.message || 'Could not generate guide frame image');
  if (result.state) {
    state = result.state;
    draw(false);
    lastRenderSignature = renderSignature();
    lastOutpaintVisualSignature = outpaintVisualSignature();
  }
}

async function saveStage(key, redraw = false) {
  const snap = captureScrollState();
  await postJson('/api/settings', { stage: key, values: formValues() });

  state = await api(stateUrl());
  pruneSelected();

  if (redraw) {
    draw(false);
    restoreScrollState(snap);
  }

  showCommand(key);
}

function formValues() {
  const values = {};
  document.querySelectorAll('[data-field]').forEach(el => {
    values[el.dataset.field] = el.type === 'checkbox' ? String(el.checked) : el.value;
  });
  return values;
}

async function saveGlobal() {
  await postJson('/api/settings', {
    stage: 'global',
    values: { source: document.getElementById('globalSource').value },
  });

  selected = {};
  state = await api(stateUrl());
  pruneSelected();
  if (!availableTabs().includes(active)) active = 'global';
  drawTabs();
  draw();
  lastRenderSignature = renderSignature();
}

async function saveGlobalPipelineOptions() {
  const snap = captureScrollState();
  await postJson('/api/settings', {
    stage: 'global',
    values: {
      cleanup: String(document.getElementById('globalCleanup').checked),
      stabilize: String(document.getElementById('globalStabilize').checked),
      expand_outpaint: String(document.getElementById('globalExpandOutpaint').checked),
      colorize: String(document.getElementById('globalColorize').checked),
      upscale: String(document.getElementById('globalUpscale').checked),
      add_soundtrack: String(document.getElementById('globalSoundtrack').checked),
    },
  });

  state = await api(stateUrl());
  pruneSelected();
  if (!availableTabs().includes(active)) active = 'global';
  drawTabs();
  draw(false);
  restoreScrollState(snap);
}

// Only the edge that moved is sent. A range input rounds its value to its step, so sending the
// other slider too would overwrite that edge's saved time with the rounded one.
async function saveGlobalSection(edge) {
  const values = edge === 'start'
    ? { section_start: document.getElementById('sectionStart')?.value || '0' }
    : { section_end: document.getElementById('sectionEnd')?.value || '' };
  await postJson('/api/settings', { stage: 'global', values });
  state = await api(stateUrl());
  pruneSelected();
  updateOverviewDynamicStatus();
  lastRenderSignature = renderSignature();
}

async function autoCropOutpaint() {
  const slider = document.getElementById('aspectPreviewTime');
  const time = slider ? slider.value : '0';
  const result = await api('/api/outpaint-auto-crop?time=' + encodeURIComponent(time));
  if (!result.ok) return alert(result.error || 'Auto Trim failed');

  state = result.state || state;
  ['edge_left', 'edge_right', 'edge_top', 'edge_bottom'].forEach(key => {
    const el = document.querySelector(`[data-field="${key}"]`);
    const value = result[key] ?? settings('outpaint')[key] ?? '0';
    if (el) {
      el.value = value;
      const label = document.getElementById(`${key}Value`);
      if (label) label.textContent = value;
    }
  });

  const img = document.getElementById('aspectPreviewImg');
  if (result.preview && img) img.src = media(result.preview) + '&t=' + Date.now();
  syncOutpaintMaskPreview();
  showCommand('outpaint');
  lastRenderSignature = renderSignature();
  lastOutpaintVisualSignature = outpaintVisualSignature();
}

async function nudgeSectionBoundary(edge, frames) {
  const id = edge === 'start' ? 'sectionStart' : 'sectionEnd';
  const labelId = edge === 'start' ? 'sectionStartLabel' : 'sectionEndLabel';
  const slider = document.getElementById(id);
  if (!slider) return;
  const fps = Math.max(1, Number(slider.dataset.fps || 24));
  const step = 1 / fps;
  const min = Number(slider.min || 0);
  const max = Number(slider.max || 0);
  const current = Number(slider.value || 0);
  slider.value = Math.min(max, Math.max(min, current + frames * step)).toFixed(6);
  const label = document.getElementById(labelId);
  if (label) label.textContent = formatSeconds(slider.value);
  await saveGlobalSection(edge);
}

async function markSourceSection(edge) {
  const video = document.getElementById('sourceSectionVideo');
  const target = document.getElementById(edge === 'start' ? 'sectionStart' : 'sectionEnd');
  if (!video || !target) return;

  target.value = Math.max(0, video.currentTime || 0).toFixed(3);
  const label = document.getElementById(edge === 'start' ? 'sectionStartLabel' : 'sectionEndLabel');
  if (label) label.textContent = formatSeconds(target.value);

  await saveGlobalSection(edge);
}

async function browseGlobalSource() {
  const el = document.getElementById('globalSource');
  const fps = document.getElementById('globalSequenceFps')?.value || '24';
  const result = await postJson('/api/browse-global-source', { current: el.value, fps });
  if (!result.ok) return alert(result.error || 'Browse failed');

  if (!result.path) return await refresh(true);

  selected = {};
  state = result.state;
  pruneSelected();
  draw();
  lastRenderSignature = renderSignature();
}

function updateReferenceAnchorPreview(manifest, index, referenceIndex, frame, imgId, labelId, fps) {
  const exactFrame = Math.max(0, Math.round(Number(frame || 0)));
  const rate = Math.max(1, Number(fps || 24));
  const seconds = exactFrame / rate;
  const label = document.getElementById(labelId);
  if (label) label.textContent = `Frame ${exactFrame} · ${formatSeconds(seconds)}`;
  queueShotPreview(imgId, () => (
    '?manifest=' + encodeURIComponent(manifest)
      + '&index=' + index
      + '&time=' + encodeURIComponent(seconds)
      + '&frame=' + encodeURIComponent(exactFrame)
  ), 180);
}

async function useReferenceAnchorFrame(manifest, index, referenceIndex, frame, fps) {
  const exactFrame = Math.max(0, Math.round(Number(frame || 0)));
  const rate = Math.max(1, Number(fps || 24));
  const snap = captureScrollState();
  const result = await postJson('/api/shot-scrub', {
    manifest,
    index,
    reference_index: referenceIndex,
    frame: exactFrame,
    time: exactFrame / rate,
  });
  if (!result.ok) return alert(result.error || 'Could not update reference frame');
  await refreshReferenceRowFromState(result.state, index);
  restoreScrollState(snap);
}

async function addReferenceAtCurrentFrame(manifest, index, time, frame = null) {
  const snap = captureScrollState();
  const payload = { manifest, index, time };
  if (frame !== null && frame !== undefined && Number.isFinite(Number(frame))) payload.frame = Math.max(0, Math.round(Number(frame)));
  const result = await postJson('/api/reference-add', payload);
  if (!result.ok) return alert(result.error || 'Could not add reference keyframe');
  await refreshReferenceRowFromState(result.state, index);
  restoreScrollState(snap);
}

async function removeAdditionalReference(manifest, index, referenceIndex) {
  if (!confirm('Remove this additional reference keyframe from the shot? Generated image files will be left in the project cache.')) return;
  const snap = captureScrollState();
  const result = await postJson('/api/reference-remove', { manifest, index, reference_index: referenceIndex });
  if (!result.ok) return alert(result.error || 'Could not remove reference keyframe');
  await refreshReferenceRowFromState(result.state, index);
  restoreScrollState(snap);
}

async function saveSourceSequenceFps() {
  const fps = document.getElementById('globalSequenceFps')?.value || '24';
  const result = await postJson('/api/source-sequence-fps', { fps });
  if (!result.ok) return alert(result.error || 'Could not change the image-sequence frame rate');

  selected = {};
  state = result.state;
  pruneSelected();
  draw();
  lastRenderSignature = renderSignature();
}

async function clearOverview() {
  if (!confirm('Clear the selected source and reset project UI settings to defaults? Generated files are left on disk.')) return;

  selected = {};
  const result = await postJson('/api/overview-clear', {});
  if (!result.ok) return alert(result.error || 'Could not clear overview');

  state = result.state;
  pruneSelected();
  active = 'global';
  drawTabs();
  draw();
  lastRenderSignature = renderSignature();
}

async function saveProject() {
  const result = await postJson('/api/project-save', { save_as: false });
  if (!result.ok) return alert(result.error || 'Could not save project');
  if (result.path) alert('Saved ARP project:\n' + result.path);
  if (result.state) {
    state = result.state;
    lastRenderSignature = renderSignature();
  }
}

async function saveProjectAs() {
  const result = await postJson('/api/project-save', { save_as: true });
  if (!result.ok) return alert(result.error || 'Could not save project');
  if (result.path) alert('Saved ARP project:\n' + result.path);
  if (result.state) {
    state = result.state;
    lastRenderSignature = renderSignature();
  }
}

async function loadProject() {
  const result = await postJson('/api/project-load', {});
  if (!result.ok) return alert(result.error || 'Could not load project');
  if (!result.path) return;

  selected = {};
  state = result.state;
  pruneSelected();
  active = 'global';
  drawTabs();
  draw();
  lastRenderSignature = renderSignature();
}

async function browseField(stageKey, fieldKey, kind) {
  const el = document.querySelector(`[data-field="${fieldKey}"]`);
  const result = await postJson('/api/browse', { kind, current: el.value });
  if (!result.ok) return alert(result.error || 'Browse failed');

  if (result.path) {
    el.value = result.path;
    await saveStage(stageKey);
  }
}

async function showCommand(key) {
  const result = await api('/api/command?stage=' + encodeURIComponent(key));
  const el = document.getElementById('cmd');
  if (el) el.textContent = result.command.join(' ');
}

async function confirmOverwrite(key) {
  if (settings(key).force !== 'true') return true;

  const result = await api('/api/existing-outputs?stage=' + encodeURIComponent(key));
  if (!result.paths || !result.paths.length) return true;

  return confirm('Regenerate is enabled and these output paths already exist:\n\n' + result.paths.join('\n') + '\n\nOverwrite them?');
}

async function runStage(key) {
  if (key === 'recomp') releaseFinalOutputVideos();
  if (key === 'upscale') releaseFinalOutputVideos();
  await saveStage(key);
  if (key === 'references' && (settings('references').method || 'qwen') === 'openai' && !((settings('references').openai_api_key || '').trim())) {
    alert('Add your OpenAI API key in Settings before running OpenAI Reference Generation.');
    active = 'settings';
    drawTabs();
    draw();
    return;
  }
  if (key === 'colour' && (settings('colour').method || 'deepexemplar') === 'openai' && !((settings('references').openai_api_key || '').trim())) {
    alert('Add your OpenAI API key in Settings before running OpenAI Cloud Colorization.');
    active = 'settings';
    drawTabs();
    draw();
    return;
  }
  if (!(await confirmOverwrite(key))) return;

  const result = await postJson('/api/run', { stage: key });
  if (!result.ok) alert(result.message);
  setTimeout(() => refresh(true), 500);
}

async function generateUpscalePreview() {
  await saveStage('upscale');
  const result = await postJson('/api/upscale-preview', {});
  if (!result.ok) alert(result.message);
  setTimeout(() => pollUpscalePreview(), 500);
}

async function pollUpscalePreview() {
  state = await api(stateUrl());
  updateRunLogs();
  if (state.running) {
    setTimeout(() => pollUpscalePreview(), 1500);
    return;
  }
  refresh(true);
}

function releaseFinalOutputVideos() {
  const output = ((state.expected_outputs && state.expected_outputs.output) || [])[0]
    || settings('recomp').output
    || '';
  if (!output) return;

  const encoded = encodeURIComponent(output);
  document.querySelectorAll('video').forEach(video => {
    const src = video.getAttribute('src') || '';
    if (!src.includes(encoded) && !src.includes(output)) return;
    try {
      video.pause();
      video.removeAttribute('src');
      video.load();
    } catch {}
  });
}

async function runAll() {
  // An existing shot list may still fit after an outpaint tweak; let the user keep it, and
  // with it the reference images, so Colorization reuses both on the new outpainted clip.
  let keepShots = false;
  if (state.stages.some(st => st.key === 'shots')) {
    const existing = await api('/api/existing-shot-list');
    if (existing.path) {
      const choice = await choiceDialog({
        title: 'Skip Shot Detection?',
        message: 'This project already has a shot list.\n\n'
          + 'Yes: keep the current shot list and reference images untouched, and go straight on to Colorization with the new outpainted clip.\n\n'
          + 'No: re-detect shots if the outpainted clip changed, and redo Reference Generation for any shots that change.',
        choices: [
          { label: 'Yes', value: 'yes' },
          { label: 'No', value: 'no', className: 'primary', default: true },
          { label: 'Cancel', value: null },
        ],
      });
      if (!choice) return;
      keepShots = choice === 'yes';
    }
  }

  for (const st of state.stages) {
    if (st.key === 'output') continue;
    if (keepShots && (st.key === 'shots' || st.key === 'references')) continue;
    if (!(await confirmOverwrite(st.key))) return;
  }

  const result = await postJson('/api/run', { all: true, keep_shots: keepShots });
  if (!result.ok) alert(result.message);
  setTimeout(() => refresh(true), 500);
}

async function stopRun() {
  await postJson('/api/stop', {});
  refresh(true);
}

async function quitArp() {
  const global = (state && state.settings && state.settings.global) || {};
  const hasProject = !!String(global.source || '').trim();

  if (hasProject) {
    const choice = await choiceDialog({
      title: 'Save before exit?',
      message: 'Save the current project before quitting ARP?',
      choices: [
        { label: 'Yes', value: 'yes', className: 'primary' },
        { label: 'No', value: 'no' },
        { label: 'Cancel', value: null },
      ],
    });

    if (choice === null) return;
    if (choice === 'yes') {
      // Yes = save first (may open a Save dialog for an unsaved project); No = quit without saving.
      const result = await postJson('/api/project-save', { save_as: false });
      if (!result.ok) return alert(result.error || 'Could not save project. ARP is still running.');
      if (!result.path) return; // Save dialog was cancelled - leave ARP running.
      if (result.state) state = result.state;
    }
  } else if (!confirm('Quit ARP and close this page?')) {
    return; // Nothing to save - confirm so a stray click does not stop the server.
  }

  quitting = true; // Stop the polling loop so it does not spam errors as the server goes away.
  try {
    await postJson('/api/quit', {});
  } catch {
    // The server closes its socket while shutting down; a dropped request here is expected.
  }
  showQuitScreen();
  // Browsers only let scripts close windows they opened, so window.close() is often ignored;
  // the quit screen tells the user they can close the tab themselves.
  setTimeout(() => { try { window.close(); } catch {} }, 150);
}

function showQuitScreen() {
  document.title = 'ARP has shut down';
  document.body.innerHTML = `
    <div class="quit-screen">
      <img src="/media?path=assets/branding/arp-app-icon-192.png" alt="">
      <h1>ARP has shut down</h1>
      <p>You can close this browser tab now.</p>
    </div>
  `;
}

async function deleteCacheFile(path) {
  if (!confirm('Delete this cached file?\n\n' + path + '\n\nThis cannot be undone.')) return;

  const result = await postJson('/api/cache-delete', { path });
  if (!result.ok) return alert(result.error || 'Could not delete cached file');

  state = result.state;
  drawCache();
  lastRenderSignature = renderSignature();
}

async function clearCacheCategory(category, title) {
  const message = 'Clear every cached file in "' + title + '"?\n\n'
    + 'This removes generated intermediate files in that category and cannot be undone.';
  if (!confirm(message)) return;

  const result = await postJson('/api/cache-delete', { category });
  if (!result.ok) return alert(result.error || 'Could not clear cache category');

  state = result.state;
  drawCache();
  lastRenderSignature = renderSignature();
}

async function clearAllCache() {
  const message = 'Clear ALL ARP cached/intermediate files?\n\n'
    + 'This deletes generated previews, Clean Up chunks, outpaint chunks, prepared videos, references, colorized intermediates, and manifests. '
    + 'Source videos, installed tools, and downloaded models are left alone.\n\n'
    + 'This cannot be undone.';
  if (!confirm(message)) return;

  const result = await postJson('/api/cache-delete', { all: true });
  if (!result.ok) return alert(result.error || 'Could not clear cache');

  state = result.state;
  drawCache();
  lastRenderSignature = renderSignature();
}
